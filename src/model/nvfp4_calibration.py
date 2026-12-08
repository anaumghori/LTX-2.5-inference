import math
import os
from pathlib import Path
import tempfile
from safetensors import safe_open
from safetensors.torch import save_file
import torch

from src.config import NVFP4_LAYERS
from src.logging_utils import get_logger
from src.model.fp8 import Fp8Linear
from src.model.lora import iter_linears, merge_lora_weight
from src.model.nvfp4 import (
    NVFP4_AMAX_FLOOR,
    NVFP4_CALIBRATION_HEADROOM,
    NVFP4_DIM_QUANTUM,
    NVFP4_MAX_VALUE,
    NVFP4_SMOOTH_ALPHA,
    NVFP4_SMOOTH_ALPHA_MAX,
    NVFP4_SMOOTH_ALPHA_MIN,
    SVDQUANT_RANK_GRANULARITY,
    SvdQuantNvfp4Linear,
    _plan_nvfp4_conversion,
    _refine_svd_residual,
    _simulate_nvfp4_quant_dequant,
    compute_smooth_pre_quant_scale,
)
from src.model.transformer import FUSED_ATTENTION_GROUPS, classify_block_linear

logger = get_logger(__name__)

NVFP4_CALIBRATION_FORMAT_VERSION = "3"
NVFP4_CLIP_RATIO_MIN = 0.25
NVFP4_CLIP_RATIO_MAX = 1.1
NVFP4_CALIB_REGULAR_ROWS = 64
NVFP4_CALIB_OUTLIER_ROWS = 16
NVFP4_CALIB_STRIDE_PER_CALL = 4
NVFP4_CALIB_OUTLIER_PER_CALL = 2
NVFP4_CALIB_SMOOTH_ALPHAS = (0.15, 0.25, 0.35, 0.45, 0.50, 0.55, 0.65, 0.75, 0.85)
NVFP4_CALIB_SVD_NITER = 2
NVFP4_CALIB_SVD_REFINE_ITERS = 1
NVFP4_CALIB_CLIP_CANDIDATES = (1.1, 1.0, 0.85, 0.70, 0.55, 0.40)

CALIBRATION_METADATA_KEYS = (
    "format_version",
    "repo_id",
    "repo_revision",
    "stage2_lora_strength",
    "layers",
    "exclude_blocks",
    "num_blocks",
)


def _calibration_stream_key(path):
    block_idx, relative = classify_block_linear(path)
    if block_idx is None:
        return path
    for attn_attr, fused_attr, source_attrs in FUSED_ATTENTION_GROUPS:
        if relative in {f"{attn_attr}.{attr}" for attr in source_attrs}:
            return f"transformer_blocks.{block_idx}.{attn_attr}.{fused_attr}"
    return path


class Nvfp4CalibrationCollector:
    """Record per-stage activation amax statistics and sample rows for NVFP4 calibration."""

    def __init__(self, transformer, layers, *, exclude_blocks=()):
        self._handles = []
        self._layers = tuple(layers)
        self._selected_blocks = set(transformer.block_range) - set(exclude_blocks)
        self._stage = "stage1"
        self._channel_amax = {"stage1": {}, "stage2": {}}
        self._tensor_amax = {"stage1": {}, "stage2": {}}
        self._clip_ratio = {"stage1": {}, "stage2": {}}
        self._smooth_alpha = {"stage1": {}, "stage2": {}}
        self._reg_samples = {"stage1": {}, "stage2": {}}
        self._out_samples = {"stage1": {}, "stage2": {}}
        self._out_scores = {"stage1": {}, "stage2": {}}
        self._module_devices = {}
        layer_set = set(layers)
        seen_streams = set()
        for path, _ in iter_linears(transformer, include_types=(SvdQuantNvfp4Linear, Fp8Linear)):
            block_idx, relative = classify_block_linear(path)
            if block_idx not in self._selected_blocks or relative not in layer_set:
                continue
            module = transformer.get_submodule(path)
            self._module_devices[path] = next(module.parameters()).device
            stream_key = _calibration_stream_key(path)
            collect_samples = stream_key not in seen_streams
            seen_streams.add(stream_key)
            self._handles.append(
                module.register_forward_pre_hook(
                    self._make_hook(path, stream_key, collect_samples)
                )
            )
        if not self._handles:
            raise RuntimeError(
                "Nvfp4CalibrationCollector matched no transformer linear layers; "
                "ensure it is attached before NVFP4 conversion."
            )

    def set_stage(self, stage):
        if stage not in ("stage1", "stage2"):
            raise ValueError(f"Calibration stage must be 'stage1' or 'stage2', got {stage!r}.")
        self._stage = stage

    def _record_samples(self, stage, stream_key, flat):
        rows = flat.shape[0]
        reg_count = min(NVFP4_CALIB_STRIDE_PER_CALL, rows)
        reg_idx = torch.linspace(0, rows - 1, steps=reg_count, device=flat.device).long()
        reg_cpu = flat.index_select(0, reg_idx).to(device="cpu", dtype=torch.bfloat16)

        prev_reg = self._reg_samples[stage].get(stream_key)
        merged_reg = reg_cpu if prev_reg is None else torch.cat((prev_reg, reg_cpu), dim=0)
        if merged_reg.shape[0] > 2 * NVFP4_CALIB_REGULAR_ROWS:
            keep_idx = torch.linspace(
                0, merged_reg.shape[0] - 1, steps=NVFP4_CALIB_REGULAR_ROWS
            ).long()
            merged_reg = merged_reg.index_select(0, keep_idx).contiguous()
        self._reg_samples[stage][stream_key] = merged_reg

        row_amax = flat.abs().amax(dim=1).float()
        out_count = min(NVFP4_CALIB_OUTLIER_PER_CALL, rows)
        top_vals, top_idx = torch.topk(row_amax, k=out_count)
        out_cpu = flat.index_select(0, top_idx).to(device="cpu", dtype=torch.bfloat16)
        scores_cpu = top_vals.to(device="cpu", dtype=torch.float32)

        prev_out = self._out_samples[stage].get(stream_key)
        if prev_out is None:
            self._out_samples[stage][stream_key] = out_cpu
            self._out_scores[stage][stream_key] = scores_cpu
            return
        merged_out = torch.cat((prev_out, out_cpu), dim=0)
        merged_scores = torch.cat((self._out_scores[stage][stream_key], scores_cpu), dim=0)
        if merged_scores.numel() > NVFP4_CALIB_OUTLIER_ROWS:
            best_scores, best_idx = torch.topk(merged_scores, k=NVFP4_CALIB_OUTLIER_ROWS)
            merged_out = merged_out.index_select(0, best_idx).contiguous()
            merged_scores = best_scores.contiguous()
        self._out_samples[stage][stream_key] = merged_out
        self._out_scores[stage][stream_key] = merged_scores

    def _make_hook(self, path, stream_key, collect_samples):
        def _hook(_module, args):
            if not args or not isinstance(args[0], torch.Tensor) or args[0].numel() == 0:
                return
            stage = self._stage
            flat = args[0].detach().reshape(-1, args[0].shape[-1])
            col_amax = flat.abs().amax(dim=0).float()
            tensor_amax = col_amax.amax()
            prev_col = self._channel_amax[stage].get(path)
            if prev_col is None:
                self._channel_amax[stage][path] = col_amax
                self._tensor_amax[stage][path] = tensor_amax
            else:
                self._channel_amax[stage][path] = torch.maximum(prev_col, col_amax)
                self._tensor_amax[stage][path] = torch.maximum(
                    self._tensor_amax[stage][path], tensor_amax
                )
            if collect_samples:
                self._record_samples(stage, stream_key, flat)

        return _hook

    def close(self):
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def seed(self, calibration):
        if not self._handles:
            raise RuntimeError("Cannot seed Nvfp4CalibrationCollector after it has been closed.")
        for path, device in self._module_devices.items():
            if path not in calibration:
                continue
            entry = calibration[path]
            for stage in ("stage1", "stage2"):
                if stage not in entry:
                    continue
                col_amax, scalar_amax, clip_ratio, smooth_alpha = entry[stage]
                self._channel_amax[stage][path] = col_amax.to(
                    device=device, dtype=torch.float32
                ).clone()
                self._tensor_amax[stage][path] = torch.tensor(
                    float(scalar_amax), device=device, dtype=torch.float32
                )
                self._clip_ratio[stage][path] = float(clip_ratio)
                self._smooth_alpha[stage][path] = float(smooth_alpha)

    def save_samples(self, path):
        """Persist CPU activation sample reservoirs for resumable MSE clip-ratio search."""
        payload = {}
        for stage in ("stage1", "stage2"):
            for stream_key, reg in sorted(self._reg_samples[stage].items()):
                payload[f"{stream_key}.{stage}.reg"] = reg.contiguous()
            for stream_key, out in sorted(self._out_samples[stage].items()):
                payload[f"{stream_key}.{stage}.out"] = out.contiguous()
                payload[f"{stream_key}.{stage}.out_scores"] = (
                    self._out_scores[stage][stream_key].contiguous()
                )
        if not payload:
            raise RuntimeError("No activation sample rows were recorded by Nvfp4CalibrationCollector.")
        save_nvfp4_calibration(path, payload)

    def load_samples(self, path):
        """Restore CPU activation sample reservoirs from a partial calibration run."""
        source = Path(path)
        if not source.is_file():
            raise FileNotFoundError(f"Calibration sample reservoir file does not exist: {source}.")
        with safe_open(str(source), framework="pt", device="cpu") as handle:
            for key in handle.keys():
                matched = False
                for stage in ("stage1", "stage2"):
                    for suffix, store in (
                        (f".{stage}.reg", self._reg_samples[stage]),
                        (f".{stage}.out", self._out_samples[stage]),
                        (f".{stage}.out_scores", self._out_scores[stage]),
                    ):
                        if key.endswith(suffix):
                            stream_key = key[: -len(suffix)]
                            store[stream_key] = handle.get_tensor(key)
                            matched = True
                            break
                    if matched:
                        break
                if not matched:
                    raise ValueError(f"Unexpected sample reservoir key {key!r} in {source}.")

    def _best_smooth_alpha_and_clip_ratio(self, source_paths, weight_fp32, stage, *, rank):
        device = weight_fp32.device
        channel_amax = self._channel_amax[stage][source_paths[0]].clone()
        for other_path in source_paths[1:]:
            channel_amax = torch.maximum(channel_amax, self._channel_amax[stage][other_path])
        channel_amax_f32 = channel_amax.to(device=device, dtype=torch.float32)

        sample_chunks = []
        for stream_key in sorted({_calibration_stream_key(p) for p in source_paths}):
            reg = self._reg_samples[stage].get(stream_key)
            out = self._out_samples[stage].get(stream_key)
            if reg is not None:
                sample_chunks.append(reg)
            if out is not None:
                sample_chunks.append(out)
        if not sample_chunks:
            raise RuntimeError(
                f"No activation sample rows recorded for {source_paths[0]} ({stage}); "
                "cannot run MSE smooth-alpha and clip-ratio search."
            )
        sample_rows = torch.cat(sample_chunks, dim=0).to(device=device, dtype=torch.bfloat16)
        y_ref = sample_rows.float() @ weight_fp32.t()

        best_alpha = NVFP4_SMOOTH_ALPHA
        best_ratio = NVFP4_CALIBRATION_HEADROOM
        best_error = None
        for cand_alpha in NVFP4_CALIB_SMOOTH_ALPHAS:
            pre_quant_scale = compute_smooth_pre_quant_scale(
                weight_fp32, channel_amax, smooth_alpha=cand_alpha
            )
            eff_inv = pre_quant_scale.float()
            w_smooth = weight_fp32 / eff_inv.unsqueeze(0)

            l1, l2, q_residual = _refine_svd_residual(
                w_smooth,
                rank,
                niter=NVFP4_CALIB_SVD_NITER,
                refine_iters=NVFP4_CALIB_SVD_REFINE_ITERS,
                return_quantized_residual=True,
            )
            del w_smooth

            x_smooth = (sample_rows * pre_quant_scale).float()
            lora_out = (x_smooth @ l2.t()) @ l1.t()
            target_res = y_ref - lora_out
            del l1, l2, lora_out

            full_smoothed_amax = float((channel_amax_f32 * eff_inv).amax().item())
            candidates = list(NVFP4_CALIB_CLIP_CANDIDATES)
            row_amax = x_smooth.abs().amax(dim=1)
            if full_smoothed_amax > NVFP4_AMAX_FLOOR and row_amax.numel() > 0:
                for q in (0.99, 0.95):
                    candidates.append(float(torch.quantile(row_amax, q).item()) / full_smoothed_amax)
            unique_ratios = sorted(
                {
                    round(min(max(float(c), NVFP4_CLIP_RATIO_MIN), NVFP4_CLIP_RATIO_MAX), 4)
                    for c in candidates
                },
                reverse=True,
            )

            q_residual_t = q_residual.t()
            for ratio in unique_ratios:
                cand_gs = NVFP4_MAX_VALUE / max(full_smoothed_amax * ratio, NVFP4_AMAX_FLOOR)
                x_q = _simulate_nvfp4_quant_dequant(x_smooth, global_scale=cand_gs, use_4over6=False)
                err = float((x_q @ q_residual_t - target_res).pow(2).sum().item())
                del x_q
                if best_error is None or err < best_error:
                    best_error = err
                    best_alpha = float(cand_alpha)
                    best_ratio = float(ratio)

            del pre_quant_scale, eff_inv, q_residual, q_residual_t, x_smooth, target_res, row_amax

        del sample_rows, y_ref, channel_amax, channel_amax_f32
        return float(best_alpha), float(best_ratio)

    def finalize_optimal_parameters(self, transformer, *, stage2_lora_strength, rank=SVDQUANT_RANK_GRANULARITY, fuse_qkv=True):
        """Search per-layer joint MSE-optimal SmoothQuant alphas and clip ratios for Stage 1 and Stage 2."""
        rank = int(rank)
        if rank < SVDQUANT_RANK_GRANULARITY or rank % SVDQUANT_RANK_GRANULARITY:
            raise ValueError(
                f"nvfp4_svd_rank must be a positive multiple of {SVDQUANT_RANK_GRANULARITY}, got {rank}."
            )
        for stage in ("stage1", "stage2"):
            if not self._channel_amax[stage]:
                raise RuntimeError(
                    f"No {stage} activations were recorded by Nvfp4CalibrationCollector."
                )
        fused_plans, single_plans, _ = _plan_nvfp4_conversion(
            transformer,
            self._layers,
            selected_blocks=sorted(self._selected_blocks),
            fuse_qkv=fuse_qkv,
            k_align=NVFP4_DIM_QUANTUM,
        )
        with torch.no_grad():
            for group in fused_plans:
                block = transformer.transformer_blocks[group.block_index]
                attn = getattr(block, group.attn_attr)
                modules = [getattr(attn, attr) for attr in group.source_attrs]
                bases = [
                    mod.base if wrapped else mod for mod, wrapped in zip(modules, group.wrapped_flags)
                ]
                source_paths = tuple(
                    f"transformer_blocks.{group.block_index}.{group.attn_attr}.{attr}"
                    for attr in group.source_attrs
                )
                for stage in ("stage1", "stage2"):
                    if stage == "stage1" or not any(group.wrapped_flags):
                        weight_fp32 = torch.cat([base.weight.detach().float() for base in bases], dim=0)
                    else:
                        weight_fp32 = torch.cat(
                            [
                                merge_lora_weight(mod, wrapped, stage2_lora_strength).float()
                                for mod, wrapped in zip(modules, group.wrapped_flags)
                            ],
                            dim=0,
                        )
                    smooth_alpha, ratio = self._best_smooth_alpha_and_clip_ratio(
                        source_paths, weight_fp32, stage, rank=rank
                    )
                    del weight_fp32
                    for path in source_paths:
                        self._smooth_alpha[stage][path] = smooth_alpha
                        self._clip_ratio[stage][path] = ratio

            for entry in single_plans:
                module = transformer.get_submodule(entry.path)
                base = module.base if entry.wrapped else module
                for stage in ("stage1", "stage2"):
                    if stage == "stage1" or not entry.wrapped:
                        weight_fp32 = base.weight.detach().float()
                    else:
                        weight_fp32 = merge_lora_weight(module, True, stage2_lora_strength).float()
                    smooth_alpha, ratio = self._best_smooth_alpha_and_clip_ratio(
                        (entry.path,), weight_fp32, stage, rank=rank
                    )
                    del weight_fp32
                    self._smooth_alpha[stage][entry.path] = smooth_alpha
                    self._clip_ratio[stage][entry.path] = ratio

    def tensors(self):
        if not self._channel_amax["stage1"] or not self._channel_amax["stage2"]:
            raise RuntimeError(
                "Both stage1 and stage2 activations must be recorded before exporting calibration tensors."
            )
        payload = {}
        for stage in ("stage1", "stage2"):
            for path, col_amax in sorted(self._channel_amax[stage].items()):
                payload[f"{path}.{stage}.channel_amax"] = col_amax.detach().to(
                    device="cpu", dtype=torch.float32
                )
                payload[f"{path}.{stage}.amax"] = (
                    self._tensor_amax[stage][path].detach().reshape(1).to(
                        device="cpu", dtype=torch.float32
                    )
                )
                ratio = float(self._clip_ratio[stage].get(path, NVFP4_CALIBRATION_HEADROOM))
                payload[f"{path}.{stage}.clip_ratio"] = torch.tensor([ratio], dtype=torch.float32)
                smooth_alpha = float(self._smooth_alpha[stage].get(path, NVFP4_SMOOTH_ALPHA))
                payload[f"{path}.{stage}.smooth_alpha"] = torch.tensor(
                    [smooth_alpha], dtype=torch.float32
                )
        return payload

    def save(self, path, *, metadata=None):
        save_nvfp4_calibration(path, self.tensors(), metadata=metadata)


def calibration_metadata(
    model_config,
    engine_config,
    *,
    status="complete",
    completed_prompts=None,
    total_prompts=None,
):
    layers = engine_config.nvfp4_layers or NVFP4_LAYERS
    metadata = {
        "format_version": NVFP4_CALIBRATION_FORMAT_VERSION,
        "repo_id": str(engine_config.repo_id),
        "repo_revision": str(engine_config.repo_revision),
        "stage2_lora_strength": str(float(engine_config.generation.stage2_lora_strength)),
        "layers": ",".join(layers),
        "exclude_blocks": ",".join(str(b) for b in sorted(engine_config.nvfp4_fp8_boundary_blocks)),
        "num_blocks": str(int(model_config.transformer.num_layers)),
        "status": str(status),
    }
    if completed_prompts is not None:
        metadata["completed_prompts"] = str(int(completed_prompts))
    if total_prompts is not None:
        metadata["total_prompts"] = str(int(total_prompts))
    return metadata


def check_calibration_metadata(file_metadata, expected_metadata, source, *, keys=CALIBRATION_METADATA_KEYS):
    mismatches = [
        f"{key}: saved={file_metadata.get(key)!r} vs expected={expected_metadata.get(key)!r}"
        for key in keys
        if file_metadata.get(key) != expected_metadata.get(key)
    ]
    if mismatches:
        raise RuntimeError(
            f"NVFP4 calibration file {source} is incompatible with the current model/configuration ("
            + "; ".join(mismatches)
            + "). Delete it and re-run `uv run python -m scripts.calibrate_nvfp4`."
        )


def save_nvfp4_calibration(path, tensors, *, metadata=None):
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_file = tempfile.NamedTemporaryFile(
        dir=target.parent, prefix=f".{target.name}.", suffix=".tmp", delete=False
    )
    tmp_path = Path(tmp_file.name)
    tmp_file.close()
    try:
        clean_metadata = None if metadata is None else {str(k): str(v) for k, v in metadata.items()}
        save_file(tensors, str(tmp_path), metadata=clean_metadata)
        os.replace(tmp_path, target)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def load_nvfp4_calibration(
    path,
    *,
    expected_metadata=None,
    required_paths=None,
    return_metadata=False,
):
    """Load and validate per-stage NVFP4 activation amax, clip-ratio, and SmoothQuant alpha stats."""
    if not path:
        raise ValueError(
            "NVFP4 calibration path is empty. Run `uv run python -m scripts.calibrate_nvfp4` "
            "to generate the calibration artifact."
        )
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(
            f"NVFP4 calibration file does not exist: {source}. "
            "Run `uv run python -m scripts.calibrate_nvfp4` to generate it."
        )
    with safe_open(str(source), framework="pt", device="cpu") as handle:
        file_metadata = dict(handle.metadata() or {})
        raw = {key: handle.get_tensor(key) for key in handle.keys()}

    calibration = {}
    valid_suffixes = (
        ".stage1.channel_amax",
        ".stage1.amax",
        ".stage1.clip_ratio",
        ".stage1.smooth_alpha",
        ".stage2.channel_amax",
        ".stage2.amax",
        ".stage2.clip_ratio",
        ".stage2.smooth_alpha",
    )
    for key, value in raw.items():
        if not key.endswith(valid_suffixes):
            raise ValueError(
                f"Unexpected or legacy calibration tensor key {key!r} in {source}. "
                "Delete it and re-run `uv run python -m scripts.calibrate_nvfp4`."
            )
        for stage in ("stage1", "stage2"):
            channel_suffix = f".{stage}.channel_amax"
            if not key.endswith(channel_suffix):
                continue
            mod_path = key[: -len(channel_suffix)]
            amax_key = f"{mod_path}.{stage}.amax"
            clip_key = f"{mod_path}.{stage}.clip_ratio"
            alpha_key = f"{mod_path}.{stage}.smooth_alpha"
            if amax_key not in raw or clip_key not in raw or alpha_key not in raw:
                raise ValueError(
                    f"Calibration file {source} is missing {amax_key!r}, {clip_key!r}, or {alpha_key!r}."
                )
            amax_tensor = raw[amax_key]
            clip_tensor = raw[clip_key]
            alpha_tensor = raw[alpha_key]
            if (
                value.ndim != 1
                or amax_tensor.numel() != 1
                or clip_tensor.numel() != 1
                or alpha_tensor.numel() != 1
            ):
                raise ValueError(
                    f"Malformed calibration shapes for {mod_path!r} ({stage}) in {source}: "
                    f"channel_amax={tuple(value.shape)}, amax={tuple(amax_tensor.shape)}, "
                    f"clip_ratio={tuple(clip_tensor.shape)}, smooth_alpha={tuple(alpha_tensor.shape)}."
                )
            channel_amax = value.float()
            scalar_amax = float(amax_tensor.item())
            clip_ratio = float(clip_tensor.item())
            smooth_alpha = float(alpha_tensor.item())
            if not torch.isfinite(channel_amax).all() or (channel_amax < 0).any():
                raise ValueError(f"Invalid channel_amax values for {mod_path!r} ({stage}) in {source}.")
            if not math.isfinite(scalar_amax) or scalar_amax < 0.0:
                raise ValueError(f"Invalid amax value {scalar_amax!r} for {mod_path!r} ({stage}) in {source}.")
            if not math.isfinite(clip_ratio) or clip_ratio <= 0.0:
                raise ValueError(
                    f"Invalid clip_ratio value {clip_ratio!r} for {mod_path!r} ({stage}) in {source}."
                )
            if not math.isfinite(smooth_alpha) or not (
                NVFP4_SMOOTH_ALPHA_MIN <= smooth_alpha <= NVFP4_SMOOTH_ALPHA_MAX
            ):
                raise ValueError(
                    f"Invalid smooth_alpha value {smooth_alpha!r} for {mod_path!r} ({stage}) in {source}."
                )
            calibration.setdefault(mod_path, {})[stage] = (
                channel_amax,
                scalar_amax,
                clip_ratio,
                smooth_alpha,
            )
    if not calibration:
        raise ValueError(f"Calibration file {source} contained no NVFP4 layer statistics.")
    incomplete_paths = [
        mod_path
        for mod_path, stages in calibration.items()
        if "stage1" not in stages or "stage2" not in stages
    ]
    if incomplete_paths:
        raise ValueError(
            f"Calibration file {source} is missing stage1 or stage2 entries for {incomplete_paths[:5]}."
        )

    if expected_metadata is not None:
        status = file_metadata.get("status")
        if status == "partial":
            completed = file_metadata.get("completed_prompts", "?")
            total = file_metadata.get("total_prompts", "?")
            raise RuntimeError(
                f"NVFP4 calibration file {source} is incomplete (status='partial', "
                f"{completed}/{total} prompts). Resume calibration with "
                "`uv run python -m scripts.calibrate_nvfp4`."
            )
        if status != "complete":
            raise RuntimeError(
                f"NVFP4 calibration file {source} has invalid status {status!r} (expected 'complete'). "
                "Delete it and re-run `uv run python -m scripts.calibrate_nvfp4`."
            )
        check_calibration_metadata(file_metadata, expected_metadata, source)

    if required_paths is not None:
        missing = sorted(set(required_paths) - set(calibration))
        if missing:
            raise RuntimeError(
                f"NVFP4 calibration file {source} is missing {len(missing)} required layer entries "
                f"(first: {missing[:5]}). Delete it and re-run "
                "`uv run python -m scripts.calibrate_nvfp4`."
            )

    logger.debug(f"Loaded NVFP4 calibration from {source} ({len(calibration)} layers)")
    if return_metadata:
        return calibration, file_metadata
    return calibration


def lookup_calibration(calibration, paths, in_features, *, stage="stage1"):
    hits = [calibration[path][stage] for path in paths]
    channel_amax = hits[0][0]
    clip_ratio = hits[0][2]
    smooth_alpha = sum(hit[3] for hit in hits) / len(hits)
    for other_channel, _, other_ratio, _ in hits[1:]:
        channel_amax = torch.maximum(channel_amax, other_channel)
        clip_ratio = max(clip_ratio, other_ratio)
    if channel_amax.shape != (in_features,):
        raise ValueError(
            f"Calibration channel_amax for {paths[0]} has length {channel_amax.shape[0]}, "
            f"expected {in_features}."
        )
    return channel_amax, clip_ratio, smooth_alpha
