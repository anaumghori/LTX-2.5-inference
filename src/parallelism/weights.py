import gc
from pathlib import Path
import torch
from transformers import AutoConfig, AutoModel, AutoTokenizer

from src.config import PRECISION_BF16, PRECISION_FP8, PRECISION_NVFP4_SVDQUANT
from src.device_memory import BYTES_PER_GB, device_memory, footprint_bytes, place_on_device, release_device_memory
from src.logging_utils import get_logger
from src.model.audio_vae import AudioVAE
from src.model.conditioning import DurationHead, TextConnectors
from src.model.fp8 import apply_fp8
from src.model.lora import apply_lora, fuse_bf16_attention
from src.model.nvfp4 import apply_nvfp4
from src.model.nvfp4_autotune import supported_nvfp4_token_counts
from src.model.nvfp4_calibration import calibration_metadata
from src.model.transformer import VideoTransformer
from src.model.upsampler import LatentUpsampler
from src.model.video_vae import VideoVAE
from src.model.vocoder import Vocoder
from src.model.weights import load_safetensors_streaming, load_stage2_adapters, resolve_subfolder
from src.parallelism.data_replica import DataReplica
from src.parallelism.offload import PinnedModuleStager, SharedModuleSlabs
from src.parallelism.pipeline_back import BackHalf
from src.parallelism.pipeline_front import FrontHalf
from src.parallelism.topology import DEFAULT_LANE_COUNT, request_allowance_bytes

logger = get_logger(__name__)


def _convert_transformer_precision(transformer, device, engine_config, model_config):
    """Convert selected transformer block linears into the configured precision in place."""
    precision = engine_config.resolved_precision
    stage2_strength = engine_config.generation.stage2_lora_strength
    if precision == PRECISION_BF16:
        fused = fuse_bf16_attention(transformer, fuse_qkv=engine_config.fuse_qkv)
        fused_note = f" (fused {fused} QKV/KV groups)" if fused else ""
        logger.info(f"Transformer linears run in bf16{fused_note}")
        return
    if precision == PRECISION_FP8:
        layers = engine_config.fp8_layers
        if device.type != "cuda":
            raise RuntimeError(
                "The transformer runs in fp8, which needs a CUDA device: the converted layers "
                "multiply with torch._scaled_mm and the load probes that kernel at every shape it "
                f"converts. This load resolved to {device}."
            )
        loaded = device_memory(device)
        torch.cuda.reset_peak_memory_stats(device)
        report = apply_fp8(
            transformer,
            layers,
            stage2_lora_strength=stage2_strength,
            fuse_qkv=engine_config.fuse_qkv,
        )
        conversion_peak = torch.cuda.max_memory_allocated(device) / BYTES_PER_GB
        retained = release_device_memory(device)
        fused_note = f", {report['fused_groups']} fused QKV/KV groups" if report["fused_groups"] > 0 else ""
        premerged_note = (
            f" ({report['premerged_lora']} with pre-merged stage-2 LoRA)"
            if report["premerged_lora"] > 0
            else ""
        )
        logger.info(
            f"FP8 is on for blocks {report['blocks']}: converted {report['converted']} modules"
            f"{fused_note}{premerged_note} ({report['weight_gb_before']} GB -> {report['weight_gb_after']} GB "
            f"of weights), left {report['kept']} in bf16. This module loaded at "
            f"{loaded['peak_allocated_gb']:.2f} GB and the conversion peaked at "
            f"{conversion_peak:.2f} GB, leaving {retained['allocated_gb']:.2f} GB in use and "
            f"{retained['free_gb']:.2f} GB free on {device}"
        )
        return
    if device.type != "cuda":
        raise RuntimeError(
            "The transformer runs in NVFP4 SVDQuant, which needs a Blackwell CUDA device. "
            f"This load resolved to {device}."
        )
    loaded = device_memory(device)
    torch.cuda.reset_peak_memory_stats(device)
    boundary_blocks = set(engine_config.nvfp4_fp8_boundary_blocks)
    owned_blocks = list(transformer.block_range)
    has_nvfp4_blocks = any(idx not in boundary_blocks for idx in owned_blocks)
    report = None
    if has_nvfp4_blocks:
        required_token_counts = supported_nvfp4_token_counts(model_config, engine_config)
        expected_calib_meta = calibration_metadata(model_config, engine_config)
        report = apply_nvfp4(
            transformer,
            engine_config.nvfp4_layers,
            stage2_lora_strength=stage2_strength,
            rank=engine_config.nvfp4_svd_rank,
            fuse_qkv=engine_config.fuse_qkv,
            backend=engine_config.nvfp4_backend,
            autotune_cache_path=engine_config.nvfp4_autotune_cache,
            calibration_path=engine_config.nvfp4_calibration,
            required_token_counts=required_token_counts,
            expected_calibration_metadata=expected_calib_meta,
            exclude_blocks=boundary_blocks,
        )
    fallback_layers = engine_config.nvfp4_fp8_fallback_layers
    all_video_layers = engine_config.nvfp4_layers + fallback_layers
    fp8_block_layers = {}
    for block_idx in owned_blocks:
        if block_idx in boundary_blocks:
            fp8_block_layers[block_idx] = all_video_layers
        elif fallback_layers:
            fp8_block_layers[block_idx] = fallback_layers
    fp8_report = (
        apply_fp8(
            transformer,
            (),
            stage2_lora_strength=stage2_strength,
            block_layers=fp8_block_layers,
            fuse_qkv=engine_config.fuse_qkv,
        )
        if any(fp8_block_layers.values())
        else None
    )
    conversion_peak = torch.cuda.max_memory_allocated(device) / BYTES_PER_GB
    retained = release_device_memory(device)
    if report is None:
        logger.info(
            f"NVFP4 SVDQuant: all owned blocks {owned_blocks[0]}..{owned_blocks[-1]} are FP8 boundary blocks; "
            f"converted {fp8_report['converted']} FP8 modules "
            f"({fp8_report['weight_gb_before']} GB -> {fp8_report['weight_gb_after']} GB of weights), "
            f"left {fp8_report['kept']} in bf16, leaving {retained['free_gb']:.2f} GB free on {device}"
        )
        return
    fused_note = (
        f" (fused {report['fused_qkv']} QKV and {report['fused_kv']} KV groups into "
        f"{report['installed_modules']} modules)"
        if report["fused_qkv"] or report["fused_kv"]
        else ""
    )
    premerged_note = (
        f", {report['premerged_lora']} with pre-merged stage-2 LoRA"
        if report["premerged_lora"] > 0
        else ""
    )
    cache_note = (
        f", verified {report['autotune_verified_pairs']} autotuned shape-token pairs "
        f"across {report['autotune_token_counts']} token counts"
    )
    if fp8_report is not None:
        total_before = round(report["weight_gb_before"] + fp8_report["weight_gb_before"], 4)
        total_after = round(report["weight_gb_after"] + fp8_report["weight_gb_after"], 4)
        kept_bf16 = fp8_report["kept"]
        fp8_note = (
            f", plus {fp8_report['converted']} FP8 modules "
            f"(boundary blocks {report['excluded_blocks']} and fallback projections)"
        )
    else:
        total_before = report["weight_gb_before"]
        total_after = report["weight_gb_after"]
        kept_bf16 = report["kept"]
        fp8_note = ""
    logger.info(
        f"NVFP4 SVDQuant ({report['backend']}, rank={report['rank']}) is on for blocks "
        f"{report['blocks']} (excluded {report['excluded_blocks']}): converted "
        f"{report['converted_logical']} calibrated layers{fused_note}{premerged_note}"
        f"{cache_note}{fp8_note} ({total_before} GB -> {total_after} GB of weights), "
        f"left {kept_bf16} in bf16. Loaded at {loaded['peak_allocated_gb']:.2f} GB, "
        f"conversion peaked at {conversion_peak:.2f} GB, leaving "
        f"{retained['allocated_gb']:.2f} GB in use and {retained['free_gb']:.2f} GB free on {device}"
    )


def _load_transformer(model_config, checkpoint_dir, engine_config, *, block_range, with_input, with_output, device, dtype, name):
    transformer_dir = resolve_subfolder(checkpoint_dir, "transformer_full")
    transformer = place_on_device(
        VideoTransformer(
            model_config.transformer,
            block_range=block_range,
            with_input=with_input,
            with_output=with_output,
            compile_blocks=False,
        ),
        device,
        dtype,
        name,
    )
    load_safetensors_streaming(
        transformer,
        transformer_dir,
        name,
        keys=set(transformer.state_dict().keys()),
    )
    transformer.eval()
    return transformer


def _load_and_prepare_transformer(
    model_config,
    checkpoint_dir,
    engine_config,
    *,
    block_range,
    with_input,
    with_output,
    device,
    dtype,
    name,
    lora_entries,
):
    transformer = _load_transformer(
        model_config,
        checkpoint_dir,
        engine_config,
        block_range=block_range,
        with_input=with_input,
        with_output=with_output,
        device=device,
        dtype=dtype,
        name=name,
    )
    apply_lora(transformer, lora_entries)
    _convert_transformer_precision(transformer, device, engine_config, model_config)
    # Compile only after LoRA wrapping and quantization/QKV fusion have finalized the module tree.
    transformer.set_compile(engine_config.compile_blocks)
    return transformer


def _load_tokenizer(checkpoint_dir):
    tokenizer_dir = resolve_subfolder(checkpoint_dir, "tokenizer")
    tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_dir))
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    return tokenizer


def _load_text_encoder(checkpoint_dir, dtype):
    text_encoder_dir = resolve_subfolder(checkpoint_dir, "text_encoder")
    text_encoder = AutoModel.from_pretrained(str(text_encoder_dir), dtype=dtype)
    if hasattr(text_encoder.config, "use_cache"):
        text_encoder.config.use_cache = False
    text_encoder.eval()
    return text_encoder


def _load_connectors(model_config, checkpoint_dir, device, dtype):
    connectors_dir = resolve_subfolder(checkpoint_dir, "connectors")
    connectors = place_on_device(TextConnectors(model_config.connectors), device, dtype, "the connectors")
    load_safetensors_streaming(connectors, connectors_dir, "connectors")
    connectors.eval()
    return connectors


def _load_duration_head(model_config, checkpoint_dir, device, dtype):
    duration_head_dir = resolve_subfolder(checkpoint_dir, "duration_head")
    duration_head = place_on_device(
        DurationHead(model_config.duration_head), device, dtype, "the duration head"
    )
    load_safetensors_streaming(duration_head, duration_head_dir, "duration_head")
    duration_head.eval()
    return duration_head


def _build_text_encoder_shell(checkpoint_dir):
    text_encoder_dir = resolve_subfolder(checkpoint_dir, "text_encoder")
    config = AutoConfig.from_pretrained(str(text_encoder_dir))
    with torch.device("meta"):
        text_encoder = AutoModel.from_config(config)
    if hasattr(text_encoder.config, "use_cache"):
        text_encoder.config.use_cache = False
    text_encoder.eval()
    return text_encoder


def load_shared_text_encoder_slabs(checkpoint_dir, dtype):
    text_encoder = _load_text_encoder(Path(checkpoint_dir), dtype)
    slabs = SharedModuleSlabs.from_module(text_encoder, "text_encoder")
    del text_encoder
    gc.collect()
    logger.info(
        f"Prepared shared text_encoder slabs: {slabs.total_bytes / BYTES_PER_GB:.2f} GB "
        f"across {len(slabs.manifest['slabs'])} slab(s)"
    )
    return slabs


def _load_video_vae(model_config, checkpoint_dir, device, dtype, *, with_encoder=True):
    vae_dir = resolve_subfolder(checkpoint_dir, "vae")
    vae = place_on_device(
        VideoVAE(model_config.vae, with_encoder=with_encoder), device, dtype, "the video VAE"
    )
    skip_prefixes = () if with_encoder else ("encoder.",)
    load_safetensors_streaming(vae, vae_dir, "vae", skip_prefixes=skip_prefixes)
    if torch.device(device).type == "cuda":
        vae.decoder.to(memory_format=torch.channels_last_3d)
    vae.eval()
    return vae


def _load_audio_vae(model_config, checkpoint_dir, device, dtype):
    audio_vae_dir = resolve_subfolder(checkpoint_dir, "audio_vae")
    audio_vae = place_on_device(AudioVAE(model_config.audio_vae), device, dtype, "the audio VAE")
    load_safetensors_streaming(audio_vae, audio_vae_dir, "audio_vae", skip_prefixes=("encoder.",))
    audio_vae.eval()
    return audio_vae


def _load_vocoder(model_config, checkpoint_dir, device, dtype):
    vocoder_dir = resolve_subfolder(checkpoint_dir, "vocoder")
    vocoder = place_on_device(Vocoder(model_config.vocoder), device, dtype, "the vocoder")
    load_safetensors_streaming(vocoder, vocoder_dir, "vocoder")
    vocoder.eval()
    return vocoder


def _load_upsampler(model_config, checkpoint_dir, device, dtype):
    upsampler_dir = resolve_subfolder(checkpoint_dir, "latent_upsampler")
    upsampler = place_on_device(
        LatentUpsampler(model_config.upsampler), device, dtype, "the latent upsampler"
    )
    load_safetensors_streaming(upsampler, upsampler_dir, "upsampler")
    upsampler.eval()
    return upsampler


def _should_keep_text_encoder_on_gpu(
    text_encoder,
    model_config,
    engine_config,
    device,
    dtype,
    *,
    allowance_multiplier=1,
    keep_text_encoder_on_gpu=None,
):
    """Decide from live free VRAM whether a GPU keeps the text encoder resident or stages it per request."""
    if keep_text_encoder_on_gpu is not None:
        return bool(keep_text_encoder_on_gpu)
    if not torch.cuda.is_available() or torch.device(device).type != "cuda":
        return True
    release_device_memory(device)
    free, _ = torch.cuda.mem_get_info(device)
    allocated = torch.cuda.memory_allocated(device)
    reserved = torch.cuda.memory_reserved(device)
    available = free + (reserved - allocated)
    te_bytes = footprint_bytes(text_encoder, dtype)
    lane_allowance = request_allowance_bytes(model_config, engine_config) * allowance_multiplier
    resident = available >= te_bytes + lane_allowance
    logger.debug(
        f"Text encoder residency check on {device}: available={available / BYTES_PER_GB:.2f} GB, "
        f"te={te_bytes / BYTES_PER_GB:.2f} GB, allowance={lane_allowance / BYTES_PER_GB:.2f} GB "
        f"(x{allowance_multiplier}) -> resident={resident}"
    )
    return resident


def _prepare_text_encoder(
    checkpoint_dir,
    model_config,
    engine_config,
    device,
    dtype,
    *,
    allowance_multiplier=1,
    shared_text_encoder=None,
    keep_text_encoder_on_gpu=None,
):
    if shared_text_encoder is not None:
        if keep_text_encoder_on_gpu is True:
            raise ValueError("keep_text_encoder_on_gpu cannot be combined with shared_text_encoder slabs.")
        manifest, dup_fds = shared_text_encoder
        text_encoder = _build_text_encoder_shell(checkpoint_dir)
        text_encoder_stager = PinnedModuleStager.from_shared_slabs(
            text_encoder, manifest, dup_fds, device, "text_encoder"
        )
        release_device_memory(device)
        return text_encoder, text_encoder_stager
    text_encoder = _load_text_encoder(checkpoint_dir, dtype)
    if _should_keep_text_encoder_on_gpu(
        text_encoder,
        model_config,
        engine_config,
        device,
        dtype,
        allowance_multiplier=allowance_multiplier,
        keep_text_encoder_on_gpu=keep_text_encoder_on_gpu,
    ):
        text_encoder = place_on_device(text_encoder, device, dtype, "the text encoder")
        after_te = release_device_memory(device)
        logger.info(
            f"Text encoder stays resident on {device}: "
            f"{after_te.get('allocated_gb', 0.0):.2f} GB allocated, "
            f"{after_te.get('free_gb', 0.0):.2f} GB free"
        )
        return text_encoder, None
    text_encoder_stager = PinnedModuleStager(text_encoder, device, "text_encoder")
    release_device_memory(device)
    return text_encoder, text_encoder_stager


def load_front_half(model_config, checkpoint_dir, engine_config, split, device, dtype):
    """Build and load the first GPU's share of the pipeline-parallel model."""
    checkpoint_dir = Path(checkpoint_dir)
    logger.info(f"Loading the front half on {device} with dtype {dtype} ({split.describe()})")
    lora_entries, connector_lora_entries = load_stage2_adapters(checkpoint_dir)
    transformer = _load_and_prepare_transformer(
        model_config,
        checkpoint_dir,
        engine_config,
        block_range=split.front_range,
        with_input=True,
        with_output=False,
        device=device,
        dtype=dtype,
        name="front transformer",
        lora_entries=lora_entries,
    )
    connectors = _load_connectors(model_config, checkpoint_dir, device, dtype)
    apply_lora(connectors, connector_lora_entries)
    duration_head = _load_duration_head(model_config, checkpoint_dir, device, dtype)
    vae = _load_video_vae(model_config, checkpoint_dir, device, dtype, with_encoder=False)
    audio_vae = _load_audio_vae(model_config, checkpoint_dir, device, dtype)
    vocoder = _load_vocoder(model_config, checkpoint_dir, device, dtype)
    tokenizer = _load_tokenizer(checkpoint_dir)
    text_encoder, text_encoder_stager = _prepare_text_encoder(
        checkpoint_dir,
        model_config,
        engine_config,
        device,
        dtype,
        allowance_multiplier=(engine_config.lane_count or DEFAULT_LANE_COUNT),
        keep_text_encoder_on_gpu=engine_config.keep_text_encoder_on_gpu,
    )
    return FrontHalf(
        model_config=model_config,
        engine_config=engine_config,
        transformer=transformer,
        tokenizer=tokenizer,
        text_encoder=text_encoder,
        connectors=connectors,
        duration_head=duration_head,
        device=device,
        dtype=dtype,
        split=split,
        vae=vae,
        audio_vae=audio_vae,
        vocoder=vocoder,
        text_encoder_stager=text_encoder_stager,
    )


def load_back_half(model_config, checkpoint_dir, engine_config, split, device, dtype):
    """Build and load the second GPU's share of the pipeline-parallel model."""
    checkpoint_dir = Path(checkpoint_dir)
    logger.info(f"Loading the back half on {device} with dtype {dtype} ({split.describe()})")
    lora_entries, _ = load_stage2_adapters(checkpoint_dir)
    transformer = _load_and_prepare_transformer(
        model_config,
        checkpoint_dir,
        engine_config,
        block_range=split.back_range,
        with_input=False,
        with_output=True,
        device=device,
        dtype=dtype,
        name="back transformer",
        lora_entries=lora_entries,
    )
    vae = _load_video_vae(model_config, checkpoint_dir, device, dtype)
    audio_vae = _load_audio_vae(model_config, checkpoint_dir, device, dtype)
    vocoder = _load_vocoder(model_config, checkpoint_dir, device, dtype)
    upsampler = _load_upsampler(model_config, checkpoint_dir, device, dtype)
    return BackHalf(
        model_config=model_config,
        engine_config=engine_config,
        transformer=transformer,
        vae=vae,
        audio_vae=audio_vae,
        vocoder=vocoder,
        upsampler=upsampler,
        device=device,
        dtype=dtype,
        split=split,
    )


def load_data_replica(
    model_config,
    checkpoint_dir,
    engine_config,
    plan,
    device,
    dtype,
    shared_text_encoder=None,
    keep_text_encoder_on_gpu=None,
):
    """Build and load a full single-GPU replica with GPU-resident or host-staged text encoder."""
    checkpoint_dir = Path(checkpoint_dir)
    logger.info(f"Loading data-parallel replica on {device} with dtype {dtype} ({plan.describe()})")
    lora_entries, connector_lora_entries = load_stage2_adapters(checkpoint_dir)
    transformer = _load_and_prepare_transformer(
        model_config,
        checkpoint_dir,
        engine_config,
        block_range=range(0, plan.block_count),
        with_input=True,
        with_output=True,
        device=device,
        dtype=dtype,
        name="replica transformer",
        lora_entries=lora_entries,
    )
    connectors = _load_connectors(model_config, checkpoint_dir, device, dtype)
    apply_lora(connectors, connector_lora_entries)
    duration_head = _load_duration_head(model_config, checkpoint_dir, device, dtype)
    vae = _load_video_vae(model_config, checkpoint_dir, device, dtype)
    audio_vae = _load_audio_vae(model_config, checkpoint_dir, device, dtype)
    vocoder = _load_vocoder(model_config, checkpoint_dir, device, dtype)
    upsampler = _load_upsampler(model_config, checkpoint_dir, device, dtype)
    tokenizer = _load_tokenizer(checkpoint_dir)
    if keep_text_encoder_on_gpu is None and shared_text_encoder is None:
        keep_text_encoder_on_gpu = engine_config.keep_text_encoder_on_gpu
    text_encoder, text_encoder_stager = _prepare_text_encoder(
        checkpoint_dir,
        model_config,
        engine_config,
        device,
        dtype,
        allowance_multiplier=1,
        shared_text_encoder=shared_text_encoder,
        keep_text_encoder_on_gpu=keep_text_encoder_on_gpu,
    )
    return DataReplica(
        model_config=model_config,
        engine_config=engine_config,
        transformer=transformer,
        tokenizer=tokenizer,
        text_encoder=text_encoder,
        text_encoder_stager=text_encoder_stager,
        connectors=connectors,
        duration_head=duration_head,
        vae=vae,
        audio_vae=audio_vae,
        vocoder=vocoder,
        upsampler=upsampler,
        device=device,
        dtype=dtype,
        plan=plan,
    )
