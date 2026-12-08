import dataclasses
import functools
import math
from typing import Optional
import torch
import torch.nn as nn

from src.device_memory import require_device_capacity
from src.logging_utils import get_logger
from src.model.fp8 import Fp8Linear
from src.model.lora import (
    concat_linear_params,
    current_lora_strength,
    iter_linears,
    merge_lora_weight,
    replace_module,
    validate_stage2_strength,
)
from src.model.transformer import FUSED_ATTENTION_GROUPS, classify_block_linear

logger = get_logger(__name__)

NVFP4_DIM_QUANTUM = 32
SVDQUANT_RANK_GRANULARITY = 32
SM120_CUTLASS_RANKS = (32, 64)
# CUTLASS SM 12.0 block-scaled MMA tile K requires 128-element alignment at rank 32 and 256 at rank 64.
SM120_CUTLASS_K_ALIGN = {32: 128, 64: 256}
# Maximum representable NVFP4 product scale: FP8 E4M3 block scale max (448) * FP4 E2M1 max (6).
NVFP4_MAX_VALUE = 448.0 * 6.0
NVFP4_AMAX_FLOOR = 1e-12
NVFP4_DEFAULT_ACT_GLOBAL_SCALE = 1.0
NVFP4_SMOOTH_ALPHA = 0.5
NVFP4_SMOOTH_ALPHA_MIN = 0.0
NVFP4_SMOOTH_ALPHA_MAX = 1.0
NVFP4_SMOOTH_AMAX_FLOOR = 1e-5
NVFP4_SMOOTH_RELATIVE_FLOOR = 0.1
NVFP4_SMOOTH_SCALE_MIN = 0.25
NVFP4_SMOOTH_SCALE_MAX = 16.0
NVFP4_CALIBRATION_HEADROOM = 1.1
NVFP4_SVD_REFINE_ITERS = 5
NVFP4_SVD_OVERSAMPLE = 16
NVFP4_SVD_NITER = 4
NVFP4_FP16_PACK_MAX = 65000.0
NVFP4_PROBE_ROWS = 128
NVFP4_VERIFY_SHAPE = (128, 256, 256)
NVFP4_VERIFY_MIN_SQNR_DB = 15.0
NVFP4_VALID_BACKENDS = ("cutlass-sm120", "cutlass", "cute-dsl", "cute-dsl-unfused", "auto")


@functools.cache
def _import_flashinfer():
    try:
        import flashinfer
        import flashinfer.gemm
    except ImportError as error:
        raise RuntimeError(
            "NVFP4 SVDQuant requires FlashInfer and NVIDIA CuTe DSL (`flashinfer-python` and "
            "`nvidia-cutlass-dsl` from pyproject.toml), which failed to import. Install the project "
            "dependencies or select `precision='fp8'` or `precision='bf16'`."
        ) from error
    if not hasattr(flashinfer, "nvfp4_quantize") or not hasattr(flashinfer.gemm, "svdquant_linear"):
        raise RuntimeError(
            "The installed FlashInfer package is missing `nvfp4_quantize` or "
            "`flashinfer.gemm.svdquant_linear`; upgrade to flashinfer-python>=0.7.6."
        )
    return flashinfer


def _swizzled_sf_size(rows, sf_cols):
    padded_rows = ((rows + 127) // 128) * 128
    padded_cols = ((sf_cols + 3) // 4) * 4
    return padded_rows * padded_cols


def _required_k_alignment(backend, rank):
    if backend == "cutlass-sm120":
        return SM120_CUTLASS_K_ALIGN[rank]
    return NVFP4_DIM_QUANTUM


def resolve_nvfp4_backend(device, requested_backend=None, *, rank=SVDQUANT_RANK_GRANULARITY):
    """Validate CUDA compute capability and pick the fastest supported SVDQuant kernel backend."""
    device = torch.device(device)
    if device.type != "cuda":
        raise RuntimeError(
            f"NVFP4 SVDQuant requires a CUDA Blackwell GPU, but conversion resolved to {device}."
        )
    cap = torch.cuda.get_device_capability(device)
    gpu_name = torch.cuda.get_device_name(device)
    if requested_backend is None:
        if cap == (12, 0):
            resolved = "cutlass-sm120" if rank in SM120_CUTLASS_RANKS else "cute-dsl"
        elif cap in ((10, 0), (10, 3)):
            resolved = "cutlass"
        elif cap == (12, 1):
            resolved = "cute-dsl"
        else:
            raise RuntimeError(
                f"NVFP4 SVDQuant requires a Blackwell GPU (SM 10.0, 10.3, 12.0, or 12.1), but {device} "
                f"is {gpu_name} (SM {cap[0]}.{cap[1]}). Select `precision='fp8'` or `precision='bf16'` instead."
            )
    else:
        if requested_backend not in NVFP4_VALID_BACKENDS:
            raise ValueError(
                f"nvfp4_backend must be None or one of {NVFP4_VALID_BACKENDS}, got {requested_backend!r}."
            )
        if requested_backend == "cutlass-sm120" and cap != (12, 0):
            raise RuntimeError(
                f"nvfp4_backend='cutlass-sm120' requires SM 12.0, got {gpu_name} (SM {cap[0]}.{cap[1]})."
            )
        if requested_backend == "cutlass" and cap not in ((10, 0), (10, 3), (10, 7)):
            raise RuntimeError(
                f"nvfp4_backend='cutlass' requires SM 10.0/10.3/10.7, got {gpu_name} (SM {cap[0]}.{cap[1]})."
            )
        if requested_backend in ("cute-dsl", "cute-dsl-unfused") and cap not in ((12, 0), (12, 1)):
            raise RuntimeError(
                f"nvfp4_backend={requested_backend!r} requires SM 12.0 or 12.1, "
                f"got {gpu_name} (SM {cap[0]}.{cap[1]})."
            )
        if requested_backend == "auto" and cap not in ((10, 0), (10, 3), (10, 7), (12, 0), (12, 1)):
            raise RuntimeError(
                f"NVFP4 SVDQuant requires Blackwell SM 10.x or 12.x, got {gpu_name} (SM {cap[0]}.{cap[1]})."
            )
        resolved = requested_backend
    logger.debug(
        f"Resolved NVFP4 backend {resolved!r} on {device} ({gpu_name}, SM {cap[0]}.{cap[1]}, rank={rank})"
    )
    return resolved


@torch.library.custom_op("ltx_engine::svdquant_nvfp4_linear", mutates_args=(), device_types="cuda")
def _svdquant_nvfp4_linear_op(
    x: torch.Tensor,
    weight_fp4: torch.Tensor,
    weight_sf: torch.Tensor,
    alpha: torch.Tensor,
    pre_quant_scale: torch.Tensor,
    l2t_smoothed: torch.Tensor,
    l1_scaled: torch.Tensor,
    global_scale: torch.Tensor,
    bias: Optional[torch.Tensor],
    backend: str,
) -> torch.Tensor:
    flashinfer = _import_flashinfer()
    return flashinfer.gemm.svdquant_linear(
        x,
        weight_fp4,
        weight_sf,
        alpha,
        pre_quant_scale,
        l2t_smoothed,
        l1_scaled,
        global_scale,
        bias=bias,
        backend=backend,
    )


@_svdquant_nvfp4_linear_op.register_fake
def _(
    x: torch.Tensor,
    weight_fp4: torch.Tensor,
    weight_sf: torch.Tensor,
    alpha: torch.Tensor,
    pre_quant_scale: torch.Tensor,
    l2t_smoothed: torch.Tensor,
    l1_scaled: torch.Tensor,
    global_scale: torch.Tensor,
    bias: Optional[torch.Tensor],
    backend: str,
) -> torch.Tensor:
    return x.new_empty((x.shape[0], weight_fp4.shape[0]), dtype=torch.bfloat16)


@dataclasses.dataclass(frozen=True)
class _SvdQuantBuffers:
    weight_fp4: torch.Tensor
    weight_sf: torch.Tensor
    alpha: torch.Tensor
    pre_quant_scale: torch.Tensor
    l2t_smoothed: torch.Tensor
    l1_scaled: torch.Tensor
    global_scale: torch.Tensor


def _randomized_truncated_svd(weight, rank, *, oversample=NVFP4_SVD_OVERSAMPLE, niter=NVFP4_SVD_NITER):
    w = weight.detach()
    if w.dtype is not torch.float32:
        w = w.float()
    out_features, in_features = w.shape
    min_dim = min(out_features, in_features)
    if rank >= min_dim:
        u, s, vh = torch.linalg.svd(w, full_matrices=False)
        u = u[:, :rank]
        s = s[:rank]
        vh = vh[:rank, :]
    else:
        sketch_rank = min(rank + oversample, min_dim)
        # Fixed local generator keeps both data-parallel replicas bit-identical without touching global RNG.
        generator = torch.Generator(device=w.device).manual_seed(0)
        omega = torch.randn(
            (in_features, sketch_rank),
            generator=generator,
            device=w.device,
            dtype=torch.float32,
        )
        y = w @ omega
        q, _ = torch.linalg.qr(y, mode="reduced")
        for _ in range(niter):
            z, _ = torch.linalg.qr(w.t() @ q, mode="reduced")
            q, _ = torch.linalg.qr(w @ z, mode="reduced")
        b = q.t() @ w
        u_tilde, s, vh = torch.linalg.svd(b, full_matrices=False)
        u = q @ u_tilde[:, :rank]
        s = s[:rank]
        vh = vh[:rank, :]
    sqrt_s = torch.sqrt(s.clamp(min=0.0))
    l1 = u * sqrt_s.unsqueeze(0)
    l2 = sqrt_s.unsqueeze(1) * vh
    return l1, l2


def _quantize_fp4_e2m1(values):
    """Round FP32 values to the nearest FP4 E2M1 grid level using IEEE ties-to-even."""
    a = values.abs()
    q = torch.zeros_like(a)
    q = torch.where(a > 0.25, 0.5, q)
    q = torch.where(a >= 0.75, 1.0, q)
    q = torch.where(a > 1.25, 1.5, q)
    q = torch.where(a >= 1.75, 2.0, q)
    q = torch.where(a > 2.5, 3.0, q)
    q = torch.where(a >= 3.5, 4.0, q)
    q = torch.where(a > 5.0, 6.0, q)
    return torch.copysign(q, values)


def _simulate_nvfp4_quant_dequant(tensor_fp32, *, global_scale=None, use_4over6=True, chunk_rows=1024):
    if tensor_fp32.ndim != 2 or tensor_fp32.shape[1] % 16 != 0:
        raise ValueError(
            f"NVFP4 simulation expects a 2-D tensor with K % 16 == 0, got {tuple(tensor_fp32.shape)}."
        )
    rows, cols = tensor_fp32.shape
    if global_scale is None:
        amax = tensor_fp32.abs().amax().float().clamp(min=NVFP4_AMAX_FLOOR)
        gs = float((NVFP4_MAX_VALUE / amax).item())
    else:
        gs = float(global_scale)
    out = torch.empty_like(tensor_fp32, dtype=torch.float32)
    for start in range(0, rows, chunk_rows):
        stop = min(start + chunk_rows, rows)
        chunk = tensor_fp32[start:stop].float()
        blocks = chunk.reshape(-1, 16)
        block_amax = blocks.abs().amax(dim=1, keepdim=True)
        sf6 = (block_amax * (gs / 6.0)).clamp(max=448.0).to(torch.float8_e4m3fn).float()
        inv6 = torch.where(sf6 > 0.0, gs / sf6, torch.zeros_like(sf6))
        deq6 = _quantize_fp4_e2m1(blocks * inv6) * (sf6 / gs)
        if not use_4over6:
            out[start:stop] = deq6.reshape(stop - start, cols)
            continue
        sf4 = (block_amax * (gs / 4.0)).clamp(max=448.0).to(torch.float8_e4m3fn).float()
        inv4 = torch.where(sf4 > 0.0, gs / sf4, torch.zeros_like(sf4))
        deq4 = _quantize_fp4_e2m1(blocks * inv4) * (sf4 / gs)
        err6 = (blocks - deq6).pow(2).sum(dim=1, keepdim=True)
        err4 = (blocks - deq4).pow(2).sum(dim=1, keepdim=True)
        out[start:stop] = torch.where(err4 < err6, deq4, deq6).reshape(stop - start, cols)
    return out


def _refine_svd_residual(w_smooth, rank, *, niter, refine_iters, return_quantized_residual=False):
    """Iteratively align low-rank SVD factors with 4/6 NVFP4 quantization error."""
    l1, l2 = _randomized_truncated_svd(w_smooth, rank, niter=niter)
    residual_fp32 = torch.addmm(w_smooth, l1, l2, alpha=-1.0, beta=1.0)
    for _ in range(refine_iters):
        q_residual = _simulate_nvfp4_quant_dequant(residual_fp32, use_4over6=True)
        del residual_fp32
        target = w_smooth - q_residual
        del q_residual
        l1, l2 = _randomized_truncated_svd(target, rank, niter=niter)
        del target
        residual_fp32 = torch.addmm(w_smooth, l1, l2, alpha=-1.0, beta=1.0)
    if return_quantized_residual:
        q_residual = _simulate_nvfp4_quant_dequant(residual_fp32, use_4over6=True)
        del residual_fp32
        return l1, l2, q_residual
    del residual_fp32
    return l1, l2


def compute_smooth_pre_quant_scale(weight_fp32, act_channel_amax, *, smooth_alpha=NVFP4_SMOOTH_ALPHA):
    in_features = weight_fp32.shape[1]
    if act_channel_amax.ndim != 1 or act_channel_amax.shape[0] != in_features:
        raise ValueError(
            f"act_channel_amax must have shape ({in_features},), got {tuple(act_channel_amax.shape)}."
        )
    act_col_amax = act_channel_amax.detach().to(device=weight_fp32.device, dtype=torch.float32)
    if not torch.isfinite(act_col_amax).all() or (act_col_amax < 0).any():
        raise ValueError("act_channel_amax must contain finite non-negative values.")
    # Floor quiet/inactive channels at 10% of the layer's median channel peak so dead gated
    # channels never receive extreme amplification factors at runtime.
    median_act = act_col_amax.median().clamp(min=NVFP4_SMOOTH_AMAX_FLOOR)
    act_floor = max(float(median_act.item()) * NVFP4_SMOOTH_RELATIVE_FLOOR, NVFP4_SMOOTH_AMAX_FLOOR)
    effective_act_amax = act_col_amax.clamp(min=act_floor)
    weight_col_amax = weight_fp32.abs().amax(dim=0).clamp(min=NVFP4_SMOOTH_AMAX_FLOOR)
    raw_smooth = effective_act_amax.pow(smooth_alpha) / weight_col_amax.pow(1.0 - smooth_alpha)
    geo_mean = torch.exp(raw_smooth.log().mean()).clamp(min=NVFP4_SMOOTH_AMAX_FLOOR)
    smooth_scale = (raw_smooth / geo_mean).clamp(
        min=NVFP4_SMOOTH_SCALE_MIN, max=NVFP4_SMOOTH_SCALE_MAX
    )
    return (1.0 / smooth_scale).to(torch.bfloat16).contiguous()


def quantize_svdquant_weight(
    weight,
    *,
    rank,
    act_global_scale=NVFP4_DEFAULT_ACT_GLOBAL_SCALE,
    act_channel_amax=None,
    smooth_alpha=NVFP4_SMOOTH_ALPHA,
    act_scale_headroom=NVFP4_CALIBRATION_HEADROOM,
):
    """Factor a linear weight into W ~ R_fp4 + L1 @ L2 and pack it for FlashInfer svdquant_linear."""
    if weight.ndim != 2:
        raise ValueError(f"SVDQuant expects a 2-D weight matrix, got shape {tuple(weight.shape)}.")
    out_features, in_features = weight.shape
    if out_features % NVFP4_DIM_QUANTUM or in_features % NVFP4_DIM_QUANTUM:
        raise ValueError(
            f"NVFP4 SVDQuant requires dimensions divisible by {NVFP4_DIM_QUANTUM}, "
            f"got {in_features}x{out_features}."
        )
    if rank < SVDQUANT_RANK_GRANULARITY or rank % SVDQUANT_RANK_GRANULARITY:
        raise ValueError(
            f"SVDQuant rank must be a positive multiple of {SVDQUANT_RANK_GRANULARITY}, got {rank}."
        )
    scale_value = float(act_global_scale)
    if not math.isfinite(scale_value) or scale_value <= 0.0:
        raise ValueError(f"act_global_scale must be positive and finite, got {act_global_scale!r}.")
    headroom_value = float(act_scale_headroom)
    if not math.isfinite(headroom_value) or headroom_value <= 0.0:
        raise ValueError(f"act_scale_headroom must be positive and finite, got {act_scale_headroom!r}.")
    smooth_alpha_value = float(smooth_alpha)
    if not math.isfinite(smooth_alpha_value) or not (
        NVFP4_SMOOTH_ALPHA_MIN <= smooth_alpha_value <= NVFP4_SMOOTH_ALPHA_MAX
    ):
        raise ValueError(
            f"smooth_alpha must be in [{NVFP4_SMOOTH_ALPHA_MIN}, {NVFP4_SMOOTH_ALPHA_MAX}], "
            f"got {smooth_alpha!r}."
        )

    flashinfer = _import_flashinfer()
    if not hasattr(flashinfer, "NVFP44Over6Config"):
        raise RuntimeError(
            "FlashInfer is missing `NVFP44Over6Config`; upgrade to flashinfer-python>=0.7.6."
        )
    device = weight.device
    w_fp32 = weight.detach().to(dtype=torch.float32, copy=True)

    if act_channel_amax is not None:
        pre_quant_scale = compute_smooth_pre_quant_scale(
            w_fp32, act_channel_amax, smooth_alpha=smooth_alpha_value
        )
        # Scale weights by the exact BF16 pre_quant_scale that the runtime kernel multiplies onto x.
        eff_inv_scale = pre_quant_scale.float()
        w_smooth = w_fp32.div_(eff_inv_scale.unsqueeze(0))
        act_col_amax = act_channel_amax.detach().to(device=device, dtype=torch.float32)
        smoothed_act_amax = float((act_col_amax * eff_inv_scale).amax().item())
        del act_col_amax
        if not math.isfinite(smoothed_act_amax) or smoothed_act_amax < 0.0:
            raise ValueError(f"act_amax must be finite and non-negative, got {smoothed_act_amax!r}.")
        scale_value = NVFP4_MAX_VALUE / max(smoothed_act_amax * headroom_value, NVFP4_AMAX_FLOOR)
    else:
        pre_quant_scale = torch.ones((in_features,), dtype=torch.bfloat16, device=device)
        eff_inv_scale = pre_quant_scale.float()
        w_smooth = w_fp32
    del w_fp32
    global_scale = torch.tensor([scale_value], dtype=torch.float32, device=device)

    l1, l2 = _refine_svd_residual(
        w_smooth,
        rank,
        niter=NVFP4_SVD_NITER,
        refine_iters=NVFP4_SVD_REFINE_ITERS,
    )

    l2t_smoothed = (eff_inv_scale.unsqueeze(1) * l2.t()).to(torch.bfloat16).contiguous()
    l2_eff = (l2t_smoothed.float() / eff_inv_scale.unsqueeze(1)).t()
    del l2, eff_inv_scale
    prelim_residual = torch.addmm(w_smooth, l1, l2_eff, alpha=-1.0, beta=1.0)
    prelim_amax = prelim_residual.abs().amax().float().clamp(min=NVFP4_AMAX_FLOOR)
    del prelim_residual
    prelim_wgs = (NVFP4_MAX_VALUE / prelim_amax).reshape(1).to(torch.float32)
    prelim_alpha = (1.0 / (global_scale * prelim_wgs)).reshape(1).to(torch.float32)
    l1_scaled = (l1 / prelim_alpha).to(torch.bfloat16).contiguous()
    l1_eff = l1_scaled.float() * prelim_alpha
    residual_fp32 = torch.addmm(w_smooth, l1_eff, l2_eff, alpha=-1.0, beta=1.0)
    del w_smooth, l1_eff, l2_eff

    actual_amax = residual_fp32.abs().amax().float().clamp(min=NVFP4_AMAX_FLOOR)
    if float(actual_amax.item()) <= float(prelim_amax.item()):
        weight_amax = prelim_amax
        weight_global_scale = prelim_wgs
        alpha = prelim_alpha
    else:
        logger.debug(
            f"NVFP4 residual amax grew after BF16 factor rounding ({float(prelim_amax):.4g} -> "
            f"{float(actual_amax):.4g}); rescaling L1"
        )
        weight_amax = actual_amax
        weight_global_scale = (NVFP4_MAX_VALUE / weight_amax).reshape(1).to(torch.float32)
        alpha = (1.0 / (global_scale * weight_global_scale)).reshape(1).to(torch.float32)
        l1_scaled = (l1 / alpha).to(torch.bfloat16).contiguous()
    del l1

    # Pack from FP16 (10-bit mantissa) instead of BF16 (7-bit) for finer 4/6 MSE and E4M3 scale selection.
    if float(weight_amax.item()) <= NVFP4_FP16_PACK_MAX:
        pack_dtype = torch.float16
    else:
        logger.debug(
            f"NVFP4 residual amax {float(weight_amax.item()):.1f} exceeds FP16 range; packing from BF16"
        )
        pack_dtype = torch.bfloat16
    residual = residual_fp32.to(pack_dtype).contiguous()
    del residual_fp32

    wq, w_sf = flashinfer.nvfp4_quantize(
        residual,
        weight_global_scale,
        sfLayout=flashinfer.SfLayout.layout_128x4,
        do_shuffle=False,
        nvfp4_4over6=flashinfer.NVFP44Over6Config(e4m3_max=448, err_mode="MSE"),
    )
    del residual

    weight_fp4 = wq.view(torch.uint8).contiguous()
    weight_sf = w_sf.view(torch.uint8).reshape(-1).contiguous()
    expected_sf_bytes = _swizzled_sf_size(out_features, in_features // 16)
    if weight_sf.numel() != expected_sf_bytes:
        raise RuntimeError(
            f"Unexpected NVFP4 scale-factor size for {in_features}x{out_features}: "
            f"expected {expected_sf_bytes} bytes, got {weight_sf.numel()}."
        )

    if (
        not torch.isfinite(l1_scaled).all()
        or not torch.isfinite(l2t_smoothed).all()
        or not torch.isfinite(alpha).all()
        or not torch.isfinite(global_scale).all()
    ):
        raise RuntimeError(
            f"Non-finite SVDQuant factors produced for {in_features}x{out_features} rank={rank} "
            f"(act_global_scale={scale_value})."
        )

    return _SvdQuantBuffers(
        weight_fp4=weight_fp4,
        weight_sf=weight_sf,
        alpha=alpha,
        pre_quant_scale=pre_quant_scale,
        l2t_smoothed=l2t_smoothed,
        l1_scaled=l1_scaled,
        global_scale=global_scale,
    )


class SvdQuantNvfp4Linear(nn.Module):
    """A BF16 linear replaced by fused NVFP4 residual + rank-r SVDQuant LoRA multiplication."""

    def __init__(
        self,
        weight,
        bias=None,
        *,
        rank=SVDQUANT_RANK_GRANULARITY,
        act_global_scale=NVFP4_DEFAULT_ACT_GLOBAL_SCALE,
        act_channel_amax=None,
        act_scale_headroom=NVFP4_CALIBRATION_HEADROOM,
        smooth_alpha=NVFP4_SMOOTH_ALPHA,
        backend="cutlass-sm120",
        stage2_weight=None,
        stage2_strength=None,
        stage2_act_channel_amax=None,
        stage2_act_scale_headroom=None,
        stage2_smooth_alpha=None,
    ):
        super().__init__()
        self.out_features, self.in_features = weight.shape
        self.rank = int(rank)
        self.backend = backend

        stage1 = quantize_svdquant_weight(
            weight,
            rank=self.rank,
            act_global_scale=float(act_global_scale),
            act_channel_amax=act_channel_amax,
            smooth_alpha=smooth_alpha,
            act_scale_headroom=act_scale_headroom,
        )
        self.act_global_scale = float(stage1.global_scale.item())
        self.register_buffer("weight_fp4", stage1.weight_fp4, persistent=False)
        self.register_buffer("weight_sf", stage1.weight_sf, persistent=False)
        self.register_buffer("alpha", stage1.alpha, persistent=False)
        self.register_buffer("pre_quant_scale", stage1.pre_quant_scale, persistent=False)
        self.register_buffer("l2t_smoothed", stage1.l2t_smoothed, persistent=False)
        self.register_buffer("l1_scaled", stage1.l1_scaled, persistent=False)
        self.register_buffer("global_scale", stage1.global_scale, persistent=False)

        if stage2_weight is not None:
            self.stage2_strength = validate_stage2_strength(
                stage2_strength, "Pre-merged stage-2 NVFP4 weight"
            )
            stage2 = quantize_svdquant_weight(
                stage2_weight,
                rank=self.rank,
                act_global_scale=float(act_global_scale),
                act_channel_amax=(
                    act_channel_amax if stage2_act_channel_amax is None else stage2_act_channel_amax
                ),
                smooth_alpha=(
                    smooth_alpha if stage2_smooth_alpha is None else stage2_smooth_alpha
                ),
                act_scale_headroom=(
                    act_scale_headroom if stage2_act_scale_headroom is None else stage2_act_scale_headroom
                ),
            )
            self.register_buffer("stage2_weight_fp4", stage2.weight_fp4, persistent=False)
            self.register_buffer("stage2_weight_sf", stage2.weight_sf, persistent=False)
            self.register_buffer("stage2_alpha", stage2.alpha, persistent=False)
            self.register_buffer("stage2_pre_quant_scale", stage2.pre_quant_scale, persistent=False)
            self.register_buffer("stage2_l2t_smoothed", stage2.l2t_smoothed, persistent=False)
            self.register_buffer("stage2_l1_scaled", stage2.l1_scaled, persistent=False)
            self.register_buffer("stage2_global_scale", stage2.global_scale, persistent=False)
        else:
            self.stage2_strength = None
            self.register_buffer("stage2_weight_fp4", None, persistent=False)
            self.register_buffer("stage2_weight_sf", None, persistent=False)
            self.register_buffer("stage2_alpha", None, persistent=False)
            self.register_buffer("stage2_pre_quant_scale", None, persistent=False)
            self.register_buffer("stage2_l2t_smoothed", None, persistent=False)
            self.register_buffer("stage2_l1_scaled", None, persistent=False)
            self.register_buffer("stage2_global_scale", None, persistent=False)

        if bias is None:
            self.register_parameter("bias", None)
        else:
            self.bias = nn.Parameter(bias.detach().to(torch.bfloat16).contiguous().clone())

    def extra_repr(self):
        base = (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"rank={self.rank}, backend={self.backend!r}, act_global_scale={self.act_global_scale}"
        )
        return base if self.stage2_strength is None else f"{base}, stage2_strength={self.stage2_strength}"

    def buffer_bytes(self):
        total = 0
        for tensor in self.buffers():
            if tensor is not None:
                total += tensor.numel() * tensor.element_size()
        if self.bias is not None:
            total += self.bias.numel() * self.bias.element_size()
        return total

    def forward(self, values):
        """Quantize BF16 activations, evaluate fused NVFP4+SVDQuant, and return BF16."""
        if values.dtype is not torch.bfloat16:
            raise RuntimeError(f"SvdQuantNvfp4Linear expects a bfloat16 input, got {values.dtype}.")
        shape = values.shape
        if shape[-1] != self.in_features:
            raise RuntimeError(
                f"SvdQuantNvfp4Linear expects a last dimension of {self.in_features}, got {tuple(shape)}."
            )
        strength = current_lora_strength()
        if self.stage2_weight_fp4 is None or strength == 0.0:
            weight_fp4 = self.weight_fp4
            weight_sf = self.weight_sf
            alpha = self.alpha
            pre_quant_scale = self.pre_quant_scale
            l2t_smoothed = self.l2t_smoothed
            l1_scaled = self.l1_scaled
            global_scale = self.global_scale
        elif strength == self.stage2_strength:
            weight_fp4 = self.stage2_weight_fp4
            weight_sf = self.stage2_weight_sf
            alpha = self.stage2_alpha
            pre_quant_scale = self.stage2_pre_quant_scale
            l2t_smoothed = self.stage2_l2t_smoothed
            l1_scaled = self.stage2_l1_scaled
            global_scale = self.stage2_global_scale
        else:
            raise RuntimeError(
                f"SvdQuantNvfp4Linear received unsupported LoRA strength {strength}; "
                f"supported strengths are 0.0 and {self.stage2_strength}."
            )
        flat = values.reshape(-1, self.in_features).contiguous()
        output = _svdquant_nvfp4_linear_op(
            flat,
            weight_fp4,
            weight_sf,
            alpha,
            pre_quant_scale,
            l2t_smoothed,
            l1_scaled,
            global_scale,
            self.bias,
            self.backend,
        )
        return output.view(*shape[:-1], self.out_features)


def _zero_svdquant_buffers(in_features, out_features, has_bias, *, rank, device):
    """Allocate dummy zeroed NVFP4 buffers on-device without paying SVD initialization cost."""
    weight_fp4 = torch.zeros((out_features, in_features // 2), dtype=torch.uint8, device=device)
    weight_sf = torch.zeros(
        (_swizzled_sf_size(out_features, in_features // 16),), dtype=torch.uint8, device=device
    )
    alpha = torch.ones((1,), dtype=torch.float32, device=device)
    pre_quant_scale = torch.ones((in_features,), dtype=torch.bfloat16, device=device)
    l2t_smoothed = torch.zeros((in_features, rank), dtype=torch.bfloat16, device=device)
    l1_scaled = torch.zeros((out_features, rank), dtype=torch.bfloat16, device=device)
    global_scale = torch.ones((1,), dtype=torch.float32, device=device)
    bias = torch.zeros((out_features,), dtype=torch.bfloat16, device=device) if has_bias else None
    return weight_fp4, weight_sf, alpha, pre_quant_scale, l2t_smoothed, l1_scaled, global_scale, bias


@functools.cache
def _probe_svdquant_shape(in_features, out_features, has_bias, *, rank, backend, device_str, rows=NVFP4_PROBE_ROWS):
    """Run one dummy launch per unique matrix shape so any kernel incompatibility fails up front."""
    device = torch.device(device_str)
    weight_fp4, weight_sf, alpha, pre_quant_scale, l2t_smoothed, l1_scaled, global_scale, bias = (
        _zero_svdquant_buffers(in_features, out_features, has_bias, rank=rank, device=device)
    )
    x = torch.zeros((int(rows), in_features), dtype=torch.bfloat16, device=device)
    with torch.no_grad():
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
    del x, bias, global_scale, l1_scaled, l2t_smoothed, pre_quant_scale, alpha, weight_sf, weight_fp4


@functools.cache
def _verify_svdquant_numerics(rank, backend, device_str):
    device = torch.device(device_str)
    m, k, n = NVFP4_VERIFY_SHAPE
    generator = torch.Generator(device=device).manual_seed(0)
    x = torch.randn((m, k), generator=generator, device=device, dtype=torch.bfloat16)
    weight = torch.randn((n, k), generator=generator, device=device, dtype=torch.bfloat16)
    bias = torch.randn((n,), generator=generator, device=device, dtype=torch.bfloat16)
    act_channel_amax = x.abs().amax(dim=0).float()
    layer = SvdQuantNvfp4Linear(
        weight,
        bias=bias,
        rank=rank,
        act_channel_amax=act_channel_amax,
        backend=backend,
    )
    with torch.no_grad():
        actual = layer(x)
        ref = torch.nn.functional.linear(x, weight, bias)
    if not torch.isfinite(actual).all():
        raise RuntimeError(
            f"NVFP4 SVDQuant numerical check produced non-finite output on {device} "
            f"(rank={rank}, backend={backend!r})."
        )
    signal_power = ref.float().pow(2).sum().item()
    noise_power = (ref.float() - actual.float()).pow(2).sum().item()
    sqnr_db = 10.0 * math.log10(signal_power / max(noise_power, 1e-12))
    del ref, actual, layer, act_channel_amax, bias, weight, x
    if sqnr_db < NVFP4_VERIFY_MIN_SQNR_DB:
        raise RuntimeError(
            f"NVFP4 SVDQuant numerical check failed on {device} (rank={rank}, backend={backend!r}): "
            f"SQNR={sqnr_db:.2f} dB < minimum {NVFP4_VERIFY_MIN_SQNR_DB:.1f} dB."
        )
    logger.info(
        f"NVFP4 SVDQuant numerical check passed on {device} (rank={rank}, backend={backend!r}, "
        f"SQNR={sqnr_db:.2f} dB)."
    )


def _module_bytes(module):
    total = 0
    for tensor in list(module.parameters()) + list(module.buffers()):
        if tensor is not None:
            total += tensor.numel() * tensor.element_size()
    return total


@dataclasses.dataclass(frozen=True)
class _SingleLayerPlan:
    path: str
    relative: str
    wrapped: bool
    in_features: int
    out_features: int
    has_bias: bool
    before_bytes: int


@dataclasses.dataclass(frozen=True)
class _FusedGroupPlan:
    block_index: int
    attn_attr: str
    fused_attr: str
    source_attrs: tuple
    wrapped_flags: tuple
    in_features: int
    out_features: int
    has_bias: bool
    before_bytes: int


def _conversion_headroom(single_plans, fused_plans, rank):
    """Peak temporary bytes needed while converting one layer or fused group at a time."""
    headroom = 0
    for entry in single_plans:
        # Three FP32 buffers (w_smooth, residual_fp32, q_residual/target) + FP16 packing temp + packed buffers.
        fp32_weight = entry.in_features * entry.out_features * 4
        temp = 3 * fp32_weight + entry.in_features * entry.out_features * 2
        sf_bytes = _swizzled_sf_size(entry.out_features, entry.in_features // 16)
        nvfp4_copy = (
            (entry.in_features * entry.out_features) // 2
            + sf_bytes
            + (entry.in_features + entry.out_features) * rank * 2
        )
        copies = 2 if entry.wrapped else 1
        headroom = max(headroom, temp + copies * nvfp4_copy)
    for group in fused_plans:
        fp32_weight = group.in_features * group.out_features * 4
        temp = 3 * fp32_weight + group.in_features * group.out_features * 4
        sf_bytes = _swizzled_sf_size(group.out_features, group.in_features // 16)
        nvfp4_copy = (
            (group.in_features * group.out_features) // 2
            + sf_bytes
            + (group.in_features + group.out_features) * rank * 2
        )
        copies = 2 if any(group.wrapped_flags) else 1
        headroom = max(headroom, temp + copies * nvfp4_copy)
    return headroom


def _validate_base_linear(path, module, wrapped):
    base = module.base if wrapped else module
    if isinstance(base, (SvdQuantNvfp4Linear, Fp8Linear)):
        raise RuntimeError(f"{path} is already quantized ({type(base).__name__}); a model may only be converted once.")
    if not isinstance(base, nn.Linear):
        raise TypeError(f"{path} holds {type(base).__name__}, not a Linear.")
    if not base.weight.is_floating_point() or base.weight.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
        raise TypeError(
            f"{path} holds a {base.weight.dtype} weight, which an NVFP4 SVDQuant layer cannot be built from."
        )
    return base


def _plan_nvfp4_conversion(transformer, layers, *, selected_blocks, fuse_qkv, k_align):
    """Plan fused attention groups and remaining single linears for NVFP4 conversion."""
    layer_set = set(layers)
    selected_set = set(selected_blocks)
    all_linears = dict(iter_linears(transformer, include_types=(SvdQuantNvfp4Linear, Fp8Linear)))
    fused_plans = []
    absorbed_paths = set()

    if fuse_qkv:
        for block_idx in selected_blocks:
            for attn_attr, fused_attr, source_attrs in FUSED_ATTENTION_GROUPS:
                rel_names = [f"{attn_attr}.{attr}" for attr in source_attrs]
                if not all(rel in layer_set for rel in rel_names):
                    continue
                paths = [f"transformer_blocks.{block_idx}.{rel}" for rel in rel_names]
                wrapped_flags = []
                bases = []
                before_bytes = 0
                for path in paths:
                    if path not in all_linears:
                        raise RuntimeError(
                            f"Cannot fuse {fused_attr} on block {block_idx}: expected linear {path} is missing."
                        )
                    wrapped = all_linears[path]
                    module = transformer.get_submodule(path)
                    base = _validate_base_linear(path, module, wrapped)
                    wrapped_flags.append(wrapped)
                    bases.append(base)
                    before_bytes += _module_bytes(module)
                in_features_set = {base.in_features for base in bases}
                if len(in_features_set) != 1:
                    raise RuntimeError(
                        f"Cannot fuse {paths}: mismatched in_features {[b.in_features for b in bases]}."
                    )
                bias_flags = {base.bias is not None for base in bases}
                if len(bias_flags) != 1:
                    raise RuntimeError(
                        f"Cannot fuse {paths}: inconsistent bias presence {[b.bias is not None for b in bases]}."
                    )
                in_features = bases[0].in_features
                out_features = sum(base.out_features for base in bases)
                if in_features % k_align or out_features % NVFP4_DIM_QUANTUM:
                    raise RuntimeError(
                        f"Fused {attn_attr}.{fused_attr} on block {block_idx} is {in_features}x{out_features}, "
                        f"which fails required alignment (in_features % {k_align}, "
                        f"out_features % {NVFP4_DIM_QUANTUM})."
                    )
                fused_plans.append(
                    _FusedGroupPlan(
                        block_index=block_idx,
                        attn_attr=attn_attr,
                        fused_attr=fused_attr,
                        source_attrs=source_attrs,
                        wrapped_flags=tuple(wrapped_flags),
                        in_features=in_features,
                        out_features=out_features,
                        has_bias=bases[0].bias is not None,
                        before_bytes=before_bytes,
                    )
                )
                absorbed_paths.update(paths)

    single_plans = []
    kept = 0
    for path, wrapped in all_linears.items():
        if path in absorbed_paths:
            continue
        block_index, relative = classify_block_linear(path)
        if block_index not in selected_set or relative not in layer_set:
            kept += 1
            continue
        module = transformer.get_submodule(path)
        base = _validate_base_linear(path, module, wrapped)
        if base.in_features % k_align or base.out_features % NVFP4_DIM_QUANTUM:
            raise RuntimeError(
                f"{path} is {base.in_features}x{base.out_features}, which fails required alignment "
                f"(in_features % {k_align}, out_features % {NVFP4_DIM_QUANTUM})."
            )
        single_plans.append(
            _SingleLayerPlan(
                path=path,
                relative=relative,
                wrapped=wrapped,
                in_features=base.in_features,
                out_features=base.out_features,
                has_bias=base.bias is not None,
                before_bytes=_module_bytes(module),
            )
        )

    if not single_plans and not fused_plans:
        raise RuntimeError(
            f"NVFP4 conversion matched no linear in blocks "
            f"[{selected_blocks[0]}, {selected_blocks[-1] + 1}); `nvfp4_layers` does not match this model."
        )
    return fused_plans, single_plans, kept


def apply_nvfp4(
    transformer,
    layers,
    *,
    stage2_lora_strength=None,
    rank=SVDQUANT_RANK_GRANULARITY,
    fuse_qkv=True,
    backend=None,
    autotune_cache_path="",
    calibration_path="",
    required_token_counts=(),
    expected_calibration_metadata=None,
    exclude_blocks=(),
):
    """Convert selected video-stream block projections into calibrated, autotune-verified NVFP4 modules."""
    from src.model.nvfp4_autotune import load_and_validate_nvfp4_autotune_cache
    from src.model.nvfp4_calibration import load_nvfp4_calibration, lookup_calibration

    owned_blocks = list(transformer.block_range)
    if not owned_blocks:
        raise RuntimeError("No transformer blocks are owned here, so there is nothing to convert to NVFP4.")
    excluded_set = set(exclude_blocks)
    selected_blocks = [block_idx for block_idx in owned_blocks if block_idx not in excluded_set]
    if not selected_blocks:
        raise RuntimeError(
            f"No transformer blocks remain for NVFP4 conversion in {owned_blocks[0]}..{owned_blocks[-1]} "
            f"after excluding {sorted(excluded_set)}."
        )
    rank = int(rank)
    if rank < SVDQUANT_RANK_GRANULARITY or rank % SVDQUANT_RANK_GRANULARITY:
        raise ValueError(
            f"nvfp4_svd_rank must be a positive multiple of {SVDQUANT_RANK_GRANULARITY}, got {rank}."
        )

    device = next(transformer.parameters()).device
    resolved_backend = resolve_nvfp4_backend(device, backend, rank=rank)
    if resolved_backend == "cutlass-sm120" and rank not in SM120_CUTLASS_RANKS:
        raise ValueError(
            f"nvfp4_backend='cutlass-sm120' only supports rank in {SM120_CUTLASS_RANKS}, got {rank}."
        )

    _import_flashinfer()
    k_align = _required_k_alignment(resolved_backend, rank)
    fused_plans, single_plans, kept = _plan_nvfp4_conversion(
        transformer,
        layers,
        selected_blocks=selected_blocks,
        fuse_qkv=fuse_qkv,
        k_align=k_align,
    )

    required_calibration_paths = [
        f"transformer_blocks.{group.block_index}.{group.attn_attr}.{attr}"
        for group in fused_plans
        for attr in group.source_attrs
    ] + [entry.path for entry in single_plans]
    calibration = load_nvfp4_calibration(
        calibration_path,
        expected_metadata=expected_calibration_metadata,
        required_paths=required_calibration_paths,
    )

    has_lora = any(entry.wrapped for entry in single_plans) or any(
        any(group.wrapped_flags) for group in fused_plans
    )
    if has_lora:
        validate_stage2_strength(stage2_lora_strength, "Pre-merging stage-2 LoRA into NVFP4 weights")

    require_device_capacity(
        device,
        _conversion_headroom(single_plans, fused_plans, rank),
        f"converting {len(single_plans)} single layers and {len(fused_plans)} fused groups to NVFP4",
        hint=(
            "Temporary SVD intermediates and quantized weights must fit beside remaining BF16 blocks "
            "during in-place conversion."
        ),
    )

    _verify_svdquant_numerics(rank, resolved_backend, str(device))

    unique_shapes = sorted(
        {
            (group.in_features, group.out_features, group.has_bias) for group in fused_plans
        }
        | {
            (entry.in_features, entry.out_features, entry.has_bias) for entry in single_plans
        }
    )
    cache_report = load_and_validate_nvfp4_autotune_cache(
        autotune_cache_path,
        required_shapes=unique_shapes,
        required_token_counts=required_token_counts,
        rank=rank,
        backend=resolved_backend,
        device=device,
    )
    probe_rows = int(required_token_counts[0]) if required_token_counts else NVFP4_PROBE_ROWS
    for in_features, out_features, has_bias in unique_shapes:
        try:
            _probe_svdquant_shape(
                in_features,
                out_features,
                has_bias,
                rank=rank,
                backend=resolved_backend,
                device_str=str(device),
                rows=probe_rows,
            )
        except Exception as error:
            raise RuntimeError(
                f"FlashInfer SVDQuant probe failed for shape {in_features}x{out_features} "
                f"(bias={has_bias}, rank={rank}, backend={resolved_backend!r}, rows={probe_rows}) on {device}: "
                f"{type(error).__name__}: {error}"
            ) from error

    bytes_before = 0
    bytes_after = 0
    premerged_lora = 0
    fused_qkv_count = 0
    fused_kv_count = 0
    logical_converted = 0
    installed_modules = 0

    with torch.no_grad():
        for group in fused_plans:
            block = transformer.transformer_blocks[group.block_index]
            attn = getattr(block, group.attn_attr)
            modules = [getattr(attn, attr) for attr in group.source_attrs]
            bases = [mod.base if wrapped else mod for mod, wrapped in zip(modules, group.wrapped_flags)]

            stage1_weight, bias = concat_linear_params(
                bases,
                allow_mixed_bias=False,
                context=f"{group.attn_attr}.{group.fused_attr}",
            )
            stage2_weight = None
            group_has_lora = any(group.wrapped_flags)
            if group_has_lora:
                stage2_weight = torch.cat(
                    [
                        merge_lora_weight(mod, wrapped, stage2_lora_strength)
                        for mod, wrapped in zip(modules, group.wrapped_flags)
                    ],
                    dim=0,
                )
                premerged_lora += sum(1 for wrapped in group.wrapped_flags if wrapped)

            source_paths = tuple(
                f"transformer_blocks.{group.block_index}.{group.attn_attr}.{attr}"
                for attr in group.source_attrs
            )
            act_channel_amax, act_clip_ratio, act_smooth_alpha = lookup_calibration(
                calibration, source_paths, group.in_features, stage="stage1"
            )
            s2_channel_amax, s2_clip_ratio, s2_smooth_alpha = lookup_calibration(
                calibration, source_paths, group.in_features, stage="stage2"
            )

            layer = SvdQuantNvfp4Linear(
                stage1_weight,
                bias=bias,
                rank=rank,
                act_channel_amax=act_channel_amax,
                act_scale_headroom=act_clip_ratio,
                smooth_alpha=act_smooth_alpha,
                backend=resolved_backend,
                stage2_weight=stage2_weight,
                stage2_strength=stage2_lora_strength if group_has_lora else None,
                stage2_act_channel_amax=s2_channel_amax,
                stage2_act_scale_headroom=s2_clip_ratio,
                stage2_smooth_alpha=s2_smooth_alpha,
            )
            setattr(attn, group.fused_attr, layer)
            for attr in group.source_attrs:
                setattr(attn, attr, None)

            bytes_before += group.before_bytes
            bytes_after += layer.buffer_bytes()
            logical_converted += len(group.source_attrs)
            installed_modules += 1
            if group.fused_attr == "to_qkv":
                fused_qkv_count += 1
            else:
                fused_kv_count += 1
            del stage1_weight, stage2_weight, bias, bases, modules, layer

        for entry in single_plans:
            module = transformer.get_submodule(entry.path)
            base = module.base if entry.wrapped else module
            stage2_weight = None
            if entry.wrapped:
                stage2_weight = merge_lora_weight(module, True, stage2_lora_strength)
                premerged_lora += 1

            act_channel_amax, act_clip_ratio, act_smooth_alpha = lookup_calibration(
                calibration, (entry.path,), entry.in_features, stage="stage1"
            )
            s2_channel_amax, s2_clip_ratio, s2_smooth_alpha = lookup_calibration(
                calibration, (entry.path,), entry.in_features, stage="stage2"
            )

            layer = SvdQuantNvfp4Linear(
                base.weight.detach(),
                bias=base.bias,
                rank=rank,
                act_channel_amax=act_channel_amax,
                act_scale_headroom=act_clip_ratio,
                smooth_alpha=act_smooth_alpha,
                backend=resolved_backend,
                stage2_weight=stage2_weight,
                stage2_strength=stage2_lora_strength if entry.wrapped else None,
                stage2_act_channel_amax=s2_channel_amax,
                stage2_act_scale_headroom=s2_clip_ratio,
                stage2_smooth_alpha=s2_smooth_alpha,
            )
            replace_module(transformer, entry.path, layer)

            bytes_before += entry.before_bytes
            bytes_after += layer.buffer_bytes()
            logical_converted += 1
            installed_modules += 1
            del stage2_weight, base, module, layer

    return {
        "blocks": [selected_blocks[0], selected_blocks[-1] + 1],
        "excluded_blocks": sorted(set(owned_blocks) & excluded_set),
        "backend": resolved_backend,
        "rank": rank,
        "converted_logical": logical_converted,
        "installed_modules": installed_modules,
        "fused_qkv": fused_qkv_count,
        "fused_kv": fused_kv_count,
        "premerged_lora": premerged_lora,
        "kept": kept,
        "weight_gb_before": round(bytes_before / 1024**3, 4),
        "weight_gb_after": round(bytes_after / 1024**3, 4),
        "autotune_cache_loaded": True,
        "autotune_verified_pairs": cache_report["verified_pairs"],
        "autotune_token_counts": cache_report["unique_token_counts"],
        "autotune_shapes": cache_report["unique_shapes"],
    }
