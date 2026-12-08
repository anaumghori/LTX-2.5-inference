import json
import math
import os
from pathlib import Path
import tempfile
import time
import torch

from src.config import SCRIPTS_DIR
from src.logging_utils import get_logger
from src.model.common import duration_frame_bounds
from src.model.nvfp4 import (
    _import_flashinfer,
    _plan_nvfp4_conversion,
    _required_k_alignment,
    _svdquant_nvfp4_linear_op,
    _swizzled_sf_size,
    _zero_svdquant_buffers,
    resolve_nvfp4_backend,
)
from src.model.pipeline import LatentGeometry
from src.model.transformer import VideoTransformer
from src.parallelism.plan import uses_text_guidance

logger = get_logger(__name__)

DEFAULT_NVFP4_AUTOTUNE_ANCHORS = str(SCRIPTS_DIR / "nvfp4_autotune_anchors_sm120.json")
NVFP4_AUTOTUNE_ANCHOR_COUNT = 14
SM120_RUNNERS = ("Sm120FusedLinearRunner", "Sm120CutlassLinearRunner")


def save_json_atomic(path, payload):
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_file = tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=target.parent,
        prefix=f".{target.name}.",
        suffix=".tmp",
        delete=False,
    )
    tmp_path = Path(tmp_file.name)
    try:
        json.dump(payload, tmp_file, indent=2)
        tmp_file.flush()
        tmp_file.close()
        os.replace(tmp_path, target)
    except BaseException:
        if not tmp_file.closed:
            tmp_file.close()
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def device_supports_pdl(device):
    _import_flashinfer()
    from flashinfer.utils import device_support_pdl

    torch.cuda.set_device(device)
    return bool(device_support_pdl(device))


def supported_nvfp4_token_counts(model_config, engine_config):
    """Every packed video token count M executed across Stage 1 and Stage 2 over [min_seconds, max_seconds]."""
    geometry = LatentGeometry.from_configs(model_config, engine_config)
    min_frames, max_frames = duration_frame_bounds(
        geometry.frame_rate,
        geometry.min_seconds,
        geometry.max_seconds,
        geometry.vae_temporal_compression,
    )
    step = geometry.vae_temporal_compression
    first_grid_frame = min_frames + ((1 - min_frames) % step)
    last_grid_frame = max_frames - ((max_frames - 1) % step)
    stage1_batch = 2 if uses_text_guidance(engine_config.generation) else 1
    counts = set()
    for num_frames in range(first_grid_frame, last_grid_frame + 1, step):
        grid = geometry.video_grid_for(
            num_frames, engine_config.generation.height, engine_config.generation.width
        )
        counts.add(grid.tokens)
        counts.add(stage1_batch * grid.tokens)
        counts.add(grid.refined().tokens)
    return tuple(sorted(counts))


def select_nvfp4_anchor_token_counts(token_counts, num_anchors=NVFP4_AUTOTUNE_ANCHOR_COUNT):
    ordered = tuple(sorted({int(count) for count in token_counts}))
    if not ordered or any(count <= 0 for count in ordered):
        raise ValueError(f"Expected positive token counts, got {token_counts!r}.")
    num_anchors = int(num_anchors)
    if num_anchors < 2:
        raise ValueError(f"num_anchors must be at least 2, got {num_anchors}.")
    if len(ordered) <= num_anchors:
        return ordered

    chosen = {ordered[0], ordered[-1]}
    remaining = set(ordered) - chosen
    log_lo = math.log(ordered[0])
    log_hi = math.log(ordered[-1])
    for idx in range(1, num_anchors - 1):
        target_log = log_lo + (log_hi - log_lo) * (idx / (num_anchors - 1))
        pick = min(remaining, key=lambda val: (abs(math.log(val) - target_log), val))
        chosen.add(pick)
        remaining.remove(pick)
    return tuple(sorted(chosen))


def expected_nvfp4_linear_shapes(model_config, engine_config, *, device=None):
    """Derive the sorted unique (in_features, out_features, has_bias) NVFP4 layer shapes from config."""
    layers = engine_config.nvfp4_layers
    if not layers:
        raise ValueError(
            f"Expected precision='nvfp4_svdquant' to derive NVFP4 shapes, got {engine_config.resolved_precision!r}."
        )
    rank = int(engine_config.nvfp4_svd_rank)
    backend = (
        resolve_nvfp4_backend(device, engine_config.nvfp4_backend, rank=rank)
        if device is not None
        else (engine_config.nvfp4_backend or "cutlass-sm120")
    )
    k_align = _required_k_alignment(backend, rank)
    with torch.device("meta"):
        shell = VideoTransformer(
            model_config.transformer,
            block_range=range(0, 1),
            with_input=False,
            with_output=False,
            compile_blocks=False,
        )
    fused_plans, single_plans, _ = _plan_nvfp4_conversion(
        shell,
        layers,
        selected_blocks=[0],
        fuse_qkv=engine_config.fuse_qkv,
        k_align=k_align,
    )
    shapes = {
        (group.in_features, group.out_features, group.has_bias) for group in fused_plans
    } | {
        (entry.in_features, entry.out_features, entry.has_bias) for entry in single_plans
    }
    return tuple(sorted(shapes))


def collect_flashinfer_environment_metadata(device):
    _import_flashinfer()
    from flashinfer.autotuner.autotuner import _collect_metadata

    torch.cuda.set_device(device)
    return dict(_collect_metadata())


def sm120_linear_file_key(
    m,
    in_features,
    out_features,
    has_bias,
    *,
    rank,
    runner_name,
    enable_pdl,
):
    """Construct the exact FlashInfer AutoTuner JSON key for an SM 12.0 SVDQuant linear invocation."""
    _import_flashinfer()
    from flashinfer.gemm.svdquant_sm120_cutlass import _sm120_linear_op_name

    op_name = _sm120_linear_op_name(m, in_features, rank, enable_pdl=enable_pdl)
    profile = (
        (int(m), int(in_features)),
        (int(out_features), int(in_features) // 2),
        (_swizzled_sf_size(int(out_features), int(in_features) // 16),),
        (1,),
        (int(in_features),),
        (int(in_features), int(rank)),
        (int(out_features), int(rank)),
        (1,),
        (int(out_features),) if has_bias else (0,),
        (int(m), int(in_features) // 2),
        (_swizzled_sf_size(int(m), int(in_features) // 16),),
        (int(m), int(rank)),
        (int(m), int(out_features)),
        (-1,),
    )
    return str((op_name, runner_name, profile, ()))


def validate_sm120_tactic_for_shape(
    m,
    in_features,
    out_features,
    *,
    rank,
    runner_name,
    tactic,
    device,
):
    if not isinstance(tactic, int) or isinstance(tactic, bool) or tactic < 0:
        return False
    _import_flashinfer()
    from flashinfer.gemm.svdquant_sm120_cutlass import get_nvfp4_svdquant_sm120_module
    from flashinfer.gemm.svdquant_sm120_routes import sm120_producer_variants, sm120_unpack_tactic

    torch.cuda.set_device(device)
    module = get_nvfp4_svdquant_sm120_module(rank)
    if runner_name == "Sm120FusedLinearRunner":
        k3_row, producer_variant = sm120_unpack_tactic(tactic)
        variants = sm120_producer_variants(m, in_features, rank)
        if not 0 <= producer_variant < len(variants):
            return False
        return bool(
            module.nvfp4_svdquant_gemm_can_implement(m, out_features, in_features, rank, k3_row)
        )
    if runner_name == "Sm120CutlassLinearRunner":
        return bool(
            module.nvfp4_svdquant_gemm_can_implement(m, out_features, in_features, rank, tactic)
        )
    return False


def tune_nvfp4_shape_point(m, in_features, out_features, has_bias, *, rank, backend, device):
    flashinfer = _import_flashinfer()
    from flashinfer.autotuner import AutoTuner

    torch.cuda.set_device(device)
    tuner = AutoTuner.get()
    tuner.clear_cache()

    started = time.perf_counter()
    (
        weight_fp4,
        weight_sf,
        alpha,
        pre_quant_scale,
        l2t_smoothed,
        l1_scaled,
        global_scale,
        bias,
    ) = _zero_svdquant_buffers(in_features, out_features, has_bias, rank=rank, device=device)
    x = torch.zeros((int(m), int(in_features)), dtype=torch.bfloat16, device=device)
    try:
        with flashinfer.autotune(tune_mode=True), torch.no_grad():
            _svdquant_nvfp4_linear_op(
                x,
                weight_fp4,
                weight_sf,
                alpha,
                pre_quant_scale,
                l2t_smoothed,
                l1_scaled,
                global_scale,
                bias,
                backend,
            )
        torch.cuda.synchronize(device)
        with tempfile.TemporaryDirectory(prefix="nvfp4-tune-point-") as tmp_dir:
            tmp_path = Path(tmp_dir) / "point.json"
            tuner.save_configs(str(tmp_path))
            payload = json.loads(tmp_path.read_text(encoding="utf-8"))
    finally:
        tuner.clear_cache()
        del (
            x,
            bias,
            global_scale,
            l1_scaled,
            l2t_smoothed,
            pre_quant_scale,
            alpha,
            weight_sf,
            weight_fp4,
        )

    elapsed = time.perf_counter() - started
    metadata = payload.pop("_metadata", None)
    payload.pop("_generation", None)
    payload.pop("_records", None)
    if not isinstance(metadata, dict) or not payload:
        raise RuntimeError(
            f"FlashInfer autotuner produced unexpected output for M={m} K={in_features} "
            f"N={out_features} bias={has_bias} on {device}."
        )
    return metadata, payload, elapsed


def find_sm120_anchor_record(payload, m, in_features, out_features, has_bias, *, rank, enable_pdl):
    for runner_name in SM120_RUNNERS:
        key = sm120_linear_file_key(
            m,
            in_features,
            out_features,
            has_bias,
            rank=rank,
            runner_name=runner_name,
            enable_pdl=enable_pdl,
        )
        if key in payload:
            return key, payload[key]
    return None, None


def check_flashinfer_metadata(saved_meta, current_meta, source_label):
    if not isinstance(saved_meta, dict):
        raise ValueError(f"Autotune file {source_label} is missing a valid '_metadata' object.")
    mismatches = [
        f"{key}: saved={saved_meta.get(key)!r} vs current={current_meta.get(key)!r}"
        for key in current_meta
        if saved_meta.get(key) != current_meta[key]
    ]
    if mismatches:
        raise RuntimeError(
            f"NVFP4 autotune file {source_label} does not match this runtime environment ("
            + "; ".join(mismatches)
            + "). Delete it and re-run `uv run python -m scripts.tune_nvfp4` on this machine."
        )


def expand_nvfp4_autotune_anchors(
    anchor_payload,
    *,
    anchor_token_counts,
    all_token_counts,
    shapes,
    rank,
    device,
):
    _import_flashinfer()
    from flashinfer.gemm.svdquant_sm120_routes import (
        sm120_decode_producer_variant,
        sm120_pack_tactic,
        sm120_producer_variants,
        sm120_unpack_tactic,
    )

    current_meta = collect_flashinfer_environment_metadata(device)
    check_flashinfer_metadata(anchor_payload.get("_metadata"), current_meta, "anchor cache")
    enable_pdl = device_supports_pdl(device)
    anchors = tuple(sorted({int(m) for m in anchor_token_counts}))
    all_ms = tuple(sorted({int(m) for m in all_token_counts}))

    anchor_records = {}
    missing_anchors = []
    for anchor_m in anchors:
        for in_features, out_features, has_bias in shapes:
            _, record = find_sm120_anchor_record(
                anchor_payload,
                anchor_m,
                in_features,
                out_features,
                has_bias,
                rank=rank,
                enable_pdl=enable_pdl,
            )
            if record is None:
                missing_anchors.append((anchor_m, in_features, out_features, has_bias))
            else:
                anchor_records[(anchor_m, in_features, out_features, has_bias)] = record
    if missing_anchors:
        raise RuntimeError(
            f"Cannot expand NVFP4 anchors: missing {len(missing_anchors)} anchor points "
            f"(first: {missing_anchors[:5]})."
        )

    expanded_entries = {}
    for m in all_ms:
        nearest_anchor = min(
            anchors,
            key=lambda a: (abs(math.log(m) - math.log(a)), abs(m - a), a),
        )
        for in_features, out_features, has_bias in shapes:
            record = anchor_records[(nearest_anchor, in_features, out_features, has_bias)]
            runner_name = record[0]
            tactic = int(record[1])
            if runner_name == "Sm120FusedLinearRunner":
                k3_row, prod_var = sm120_unpack_tactic(tactic)
                target_variant = sm120_decode_producer_variant(
                    nearest_anchor, in_features, prod_var, rank
                )
                target_variants = sm120_producer_variants(m, in_features, rank)
                if target_variant not in target_variants:
                    raise RuntimeError(
                        f"Anchor producer variant {target_variant} from M={nearest_anchor} is not "
                        f"supported at M={m}, K={in_features}, N={out_features}."
                    )
                tactic = sm120_pack_tactic(k3_row, target_variants.index(target_variant))
            if not validate_sm120_tactic_for_shape(
                m,
                in_features,
                out_features,
                rank=rank,
                runner_name=runner_name,
                tactic=tactic,
                device=device,
            ):
                raise RuntimeError(
                    f"Expanded tactic {tactic} ({runner_name}) from anchor M={nearest_anchor} "
                    f"failed validation for M={m}, K={in_features}, N={out_features}."
                )
            policy = (
                list(record[2])
                if len(record) > 2
                else ["cuda_graph_profile_replays", None, "l2_cache_policy", "cold"]
            )
            selection = dict(record[3]) if len(record) > 3 and isinstance(record[3], dict) else {}
            selection["source_anchor_m"] = int(nearest_anchor)
            target_key = sm120_linear_file_key(
                m,
                in_features,
                out_features,
                has_bias,
                rank=rank,
                runner_name=runner_name,
                enable_pdl=enable_pdl,
            )
            expanded_entries[target_key] = [runner_name, int(tactic), policy, selection]

    logger.debug(
        f"Expanded {len(expanded_entries)} autotune entries across {len(all_ms)} token counts "
        f"from {len(anchors)} anchors"
    )
    return {
        "_metadata": dict(anchor_payload["_metadata"]),
        **expanded_entries,
    }


def load_and_validate_nvfp4_autotune_cache(
    cache_path,
    *,
    required_shapes,
    required_token_counts,
    rank,
    backend,
    device,
):
    if not cache_path:
        raise ValueError(
            "NVFP4 autotune cache path is empty. Run `uv run python -m scripts.tune_nvfp4` "
            "to generate the cache."
        )
    cache_file = Path(cache_path)
    if not cache_file.is_file():
        raise FileNotFoundError(
            f"NVFP4 autotune cache does not exist: {cache_file}. "
            "Run `uv run python -m scripts.tune_nvfp4` to generate it."
        )

    raw_payload = json.loads(cache_file.read_text(encoding="utf-8"))
    current_meta = collect_flashinfer_environment_metadata(device)
    check_flashinfer_metadata(raw_payload.get("_metadata"), current_meta, str(cache_file))

    _import_flashinfer()
    from flashinfer.autotuner import AutoTuner

    tuner = AutoTuner.get()
    tuner.clear_cache()
    if not tuner.load_configs(str(cache_file)):
        raise RuntimeError(
            f"FlashInfer AutoTuner rejected NVFP4 autotune cache '{cache_file}'. "
            "Delete it and re-run `uv run python -m scripts.tune_nvfp4` on this machine."
        )

    file_configs = tuner._file_configs
    counts = tuple(sorted({int(m) for m in required_token_counts}))
    shapes = tuple(sorted(required_shapes))

    if backend == "cutlass-sm120":
        if not counts or not shapes:
            raise ValueError(
                "load_and_validate_nvfp4_autotune_cache requires non-empty shapes and token counts."
            )
        enable_pdl = device_supports_pdl(device)
        missing = []
        invalid = []
        for m in counts:
            for in_features, out_features, has_bias in shapes:
                _, matched = find_sm120_anchor_record(
                    file_configs,
                    m,
                    in_features,
                    out_features,
                    has_bias,
                    rank=rank,
                    enable_pdl=enable_pdl,
                )
                if matched is None:
                    missing.append((m, in_features, out_features, has_bias))
                    continue
                runner_name, tactic = matched
                if not validate_sm120_tactic_for_shape(
                    m,
                    in_features,
                    out_features,
                    rank=rank,
                    runner_name=runner_name,
                    tactic=tactic,
                    device=device,
                ):
                    invalid.append((m, in_features, out_features, has_bias, runner_name, tactic))
        if missing or invalid:
            details = []
            if missing:
                details.append(f"missing {len(missing)} entries (first: {missing[:5]})")
            if invalid:
                details.append(f"invalid {len(invalid)} tactics (first: {invalid[:5]})")
            raise RuntimeError(
                f"NVFP4 autotune cache '{cache_file}' failed coverage validation for "
                f"{len(shapes)} shapes x {len(counts)} token counts: "
                + "; ".join(details)
                + ". Re-run `uv run python -m scripts.tune_nvfp4` to regenerate it."
            )

    logger.debug(
        f"Validated NVFP4 autotune cache {cache_file} ({len(file_configs)} entries, "
        f"{len(shapes)} shapes x {len(counts)} token counts)"
    )
    return {
        "cache_path": str(cache_file),
        "loaded_entries": len(file_configs),
        "verified_pairs": len(counts) * len(shapes),
        "unique_token_counts": len(counts),
        "unique_shapes": len(shapes),
    }
