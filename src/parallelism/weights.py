import gc
from pathlib import Path
import torch
from transformers import AutoConfig, AutoModel, AutoTokenizer

from src.device_memory import BYTES_PER_GB, device_memory, place_on_device, release_device_memory
from src.logging_utils import get_logger
from src.model.audio_vae import AudioVAE
from src.model.conditioning import DurationHead, TextConnectors
from src.model.fp8 import apply_fp8
from src.model.lora import apply_lora
from src.model.transformer import VideoTransformer
from src.model.upsampler import LatentUpsampler
from src.model.video_vae import VideoVAE
from src.model.vocoder import Vocoder
from src.model.weights import load_safetensors_streaming, load_stage2_adapters, resolve_subfolder
from src.parallelism.data_replica import DataReplica
from src.parallelism.offload import PinnedModuleStager, SharedModuleSlabs
from src.parallelism.pipeline_back import BackHalf
from src.parallelism.pipeline_front import FrontHalf

logger = get_logger(__name__)


def _convert_to_fp8(transformer, device, layers, stage2_lora_strength=None):
    """Swap selected bf16 linears for fp8 ones in place before anything runs."""
    if not layers:
        logger.info("Transformer linears run in bf16 (fp8 is off)")
        return
    if device.type != "cuda":
        raise RuntimeError(
            "the transformer runs in fp8, which needs a CUDA device: the converted layers "
            "multiply with torch._scaled_mm and the load probes that kernel at every shape it "
            f"converts. This load resolved to {device}."
        )
    loaded = device_memory(device)
    torch.cuda.reset_peak_memory_stats(device)
    report = apply_fp8(transformer, layers, stage2_lora_strength=stage2_lora_strength)
    conversion_peak = torch.cuda.max_memory_allocated(device) / BYTES_PER_GB
    retained = release_device_memory(device)
    premerged_note = (
        f" ({report['premerged_lora']} with pre-merged stage-2 LoRA)"
        if report["premerged_lora"] > 0
        else ""
    )
    logger.info(
        f"FP8 is on for blocks {report['blocks']}: converted {report['converted']} layers"
        f"{premerged_note} ({report['weight_gb_before']} GB -> {report['weight_gb_after']} GB "
        f"of weights), left {report['kept']} in bf16. This module loaded at "
        f"{loaded['peak_allocated_gb']:.2f} GB and the conversion peaked at "
        f"{conversion_peak:.2f} GB, leaving {retained['allocated_gb']:.2f} GB in use and "
        f"{retained['free_gb']:.2f} GB free on {device}"
    )


def _load_transformer(model_config, checkpoint_dir, engine_config, *, block_range, with_input, with_output, device, dtype, name):
    transformer_dir = resolve_subfolder(checkpoint_dir, ["transformer_full"])
    transformer = place_on_device(
        VideoTransformer(
            model_config.transformer,
            block_range=block_range,
            with_input=with_input,
            with_output=with_output,
            compile_blocks=engine_config.compile_blocks,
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


def _load_tokenizer(checkpoint_dir):
    tokenizer_dir = resolve_subfolder(checkpoint_dir, ["tokenizer"])
    tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_dir))
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    return tokenizer


def _load_text_encoder(checkpoint_dir, dtype):
    text_encoder_dir = resolve_subfolder(checkpoint_dir, ["text_encoder"])
    text_encoder = AutoModel.from_pretrained(str(text_encoder_dir), dtype=dtype)
    if getattr(text_encoder, "config", None) is not None and hasattr(text_encoder.config, "use_cache"):
        text_encoder.config.use_cache = False
    text_encoder.eval()
    return text_encoder


def _load_connectors(model_config, checkpoint_dir, device, dtype):
    connectors_dir = resolve_subfolder(checkpoint_dir, ["connectors"])
    connectors = place_on_device(TextConnectors(model_config.connectors), device, dtype, "the connectors")
    load_safetensors_streaming(connectors, connectors_dir, "connectors")
    connectors.eval()
    return connectors


def _load_duration_head(model_config, checkpoint_dir, device, dtype):
    duration_head = place_on_device(
        DurationHead(model_config.duration_head), device, dtype, "the duration head"
    )
    load_safetensors_streaming(duration_head, checkpoint_dir / "duration_head", "duration_head")
    duration_head.eval()
    return duration_head


def _build_text_encoder_shell(checkpoint_dir):
    text_encoder_dir = resolve_subfolder(checkpoint_dir, ["text_encoder"])
    config = AutoConfig.from_pretrained(str(text_encoder_dir))
    with torch.device("meta"):
        text_encoder = AutoModel.from_config(config)
    if getattr(text_encoder, "config", None) is not None and hasattr(text_encoder.config, "use_cache"):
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


def _load_video_vae(model_config, checkpoint_dir, device, dtype):
    vae_dir = resolve_subfolder(checkpoint_dir, ["vae"])
    vae = place_on_device(VideoVAE(model_config.vae, with_encoder=True), device, dtype, "the video VAE")
    load_safetensors_streaming(vae, vae_dir, "vae")
    if torch.device(device).type == "cuda":
        vae.decoder.to(memory_format=torch.channels_last_3d)
    vae.eval()
    return vae


def _load_audio_vae(model_config, checkpoint_dir, device, dtype):
    audio_vae_dir = resolve_subfolder(checkpoint_dir, ["audio_vae"])
    audio_vae = place_on_device(AudioVAE(model_config.audio_vae), device, dtype, "the audio VAE")
    load_safetensors_streaming(audio_vae, audio_vae_dir, "audio_vae", skip_prefixes=("encoder.",))
    audio_vae.eval()
    return audio_vae


def _load_vocoder(model_config, checkpoint_dir, device, dtype):
    vocoder_dir = resolve_subfolder(checkpoint_dir, ["vocoder"])
    vocoder = place_on_device(Vocoder(model_config.vocoder), device, dtype, "the vocoder")
    load_safetensors_streaming(vocoder, vocoder_dir, "vocoder")
    vocoder.eval()
    return vocoder


def _load_upsampler(model_config, checkpoint_dir, device, dtype):
    upsampler_dir = checkpoint_dir / "latent_upsampler"
    upsampler = place_on_device(
        LatentUpsampler(model_config.upsampler), device, dtype, "the latent upsampler"
    )
    load_safetensors_streaming(upsampler, upsampler_dir, "upsampler")
    upsampler.eval()
    return upsampler


def load_front_half(model_config, checkpoint_dir, engine_config, split, device, dtype):
    """Build and load the first GPU's share of the pipeline-parallel model."""
    checkpoint_dir = Path(checkpoint_dir)
    logger.info(f"Loading the front half on {device} with dtype {dtype} ({split.describe()})")
    transformer = _load_transformer(
        model_config,
        checkpoint_dir,
        engine_config,
        block_range=range(0, split.split_index),
        with_input=True,
        with_output=False,
        device=device,
        dtype=dtype,
        name="front transformer",
    )
    tokenizer = _load_tokenizer(checkpoint_dir)
    text_encoder = place_on_device(
        _load_text_encoder(checkpoint_dir, dtype), device, dtype, "the text encoder"
    )
    connectors = _load_connectors(model_config, checkpoint_dir, device, dtype)
    duration_head = _load_duration_head(model_config, checkpoint_dir, device, dtype)
    lora_entries, connector_lora_entries = load_stage2_adapters(checkpoint_dir)
    apply_lora(transformer, lora_entries)
    apply_lora(connectors, connector_lora_entries)
    _convert_to_fp8(
        transformer,
        device,
        engine_config.fp8_layers,
        stage2_lora_strength=engine_config.generation.stage2_lora_strength,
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
        lora_installed=True,
    )


def load_back_half(model_config, checkpoint_dir, engine_config, split, device, dtype):
    """Build and load the second GPU's share of the pipeline-parallel model."""
    checkpoint_dir = Path(checkpoint_dir)
    logger.info(f"Loading the back half on {device} with dtype {dtype} ({split.describe()})")
    transformer = _load_transformer(
        model_config,
        checkpoint_dir,
        engine_config,
        block_range=range(split.split_index, split.block_count),
        with_input=False,
        with_output=True,
        device=device,
        dtype=dtype,
        name="back transformer",
    )
    vae = _load_video_vae(model_config, checkpoint_dir, device, dtype)
    audio_vae = _load_audio_vae(model_config, checkpoint_dir, device, dtype)
    vocoder = _load_vocoder(model_config, checkpoint_dir, device, dtype)
    upsampler = _load_upsampler(model_config, checkpoint_dir, device, dtype)
    lora_entries, _ = load_stage2_adapters(checkpoint_dir)
    apply_lora(transformer, lora_entries)
    _convert_to_fp8(
        transformer,
        device,
        engine_config.fp8_layers,
        stage2_lora_strength=engine_config.generation.stage2_lora_strength,
    )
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
        lora_installed=True,
    )


def load_data_replica(model_config, checkpoint_dir, engine_config, plan, device, dtype, shared_text_encoder=None):
    """Build and load a full single-GPU replica with pinned or shared CPU staging for the text encoder."""
    checkpoint_dir = Path(checkpoint_dir)
    logger.info(f"Loading data-parallel replica on {device} with dtype {dtype} ({plan.describe()})")
    transformer = _load_transformer(
        model_config,
        checkpoint_dir,
        engine_config,
        block_range=range(0, plan.block_count),
        with_input=True,
        with_output=True,
        device=device,
        dtype=dtype,
        name="replica transformer",
    )
    connectors = _load_connectors(model_config, checkpoint_dir, device, dtype)
    duration_head = _load_duration_head(model_config, checkpoint_dir, device, dtype)
    vae = _load_video_vae(model_config, checkpoint_dir, device, dtype)
    audio_vae = _load_audio_vae(model_config, checkpoint_dir, device, dtype)
    vocoder = _load_vocoder(model_config, checkpoint_dir, device, dtype)
    upsampler = _load_upsampler(model_config, checkpoint_dir, device, dtype)
    lora_entries, connector_lora_entries = load_stage2_adapters(checkpoint_dir)
    apply_lora(transformer, lora_entries)
    apply_lora(connectors, connector_lora_entries)
    _convert_to_fp8(
        transformer,
        device,
        engine_config.fp8_layers,
        stage2_lora_strength=engine_config.generation.stage2_lora_strength,
    )
    tokenizer = _load_tokenizer(checkpoint_dir)
    if shared_text_encoder is not None:
        manifest, dup_fds = shared_text_encoder
        text_encoder = _build_text_encoder_shell(checkpoint_dir)
        text_encoder_stager = PinnedModuleStager.from_shared_slabs(
            text_encoder, manifest, dup_fds, device, "text_encoder"
        )
    else:
        text_encoder = _load_text_encoder(checkpoint_dir, dtype)
        text_encoder_stager = PinnedModuleStager(text_encoder, device, "text_encoder")
    release_device_memory(device)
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
        lora_installed=True,
    )
