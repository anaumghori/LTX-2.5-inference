import dataclasses
import torch
import torch.nn as nn

from src.device_memory import require_device_capacity
from src.logging_utils import get_logger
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


FP8_DTYPE = torch.float8_e4m3fn
FP8_LIMIT = float(torch.finfo(FP8_DTYPE).max)
ROW_QUANTUM = 16
SCALE_FLOOR = 1.0 / (FP8_LIMIT * 512.0)
WEIGHT_CHUNK_ELEMENTS = 1 << 22


def _row_chunks(rows, columns):
    step = max(1, WEIGHT_CHUNK_ELEMENTS // max(1, columns))
    for start in range(0, rows, step):
        yield start, min(start + step, rows)


def quantize_weight(weight):
    values = weight.detach()
    rows, columns = values.shape
    quantized = torch.empty(values.shape, dtype=FP8_DTYPE, device=values.device)
    row_max = torch.empty(rows, dtype=torch.float32, device=values.device)
    for start, stop in _row_chunks(rows, columns):
        row_max[start:stop] = values[start:stop].float().abs().amax(dim=1)
    scale = (row_max / FP8_LIMIT).clamp(min=SCALE_FLOOR)
    for start, stop in _row_chunks(rows, columns):
        block = values[start:stop].float()
        block.div_(scale[start:stop, None])
        quantized[start:stop] = block.clamp_(-FP8_LIMIT, FP8_LIMIT).to(FP8_DTYPE)
    return quantized, scale.view(1, -1).contiguous()


# (rows, in, out, device) -> verified
_CAPABILITY = set()


def _ensure_scaled_mm_supported(rows, in_features, out_features, device, path):
    """Probe `torch._scaled_mm` at this shape and fail loudly if unsupported."""
    key = (int(rows), int(in_features), int(out_features), str(device))
    if key in _CAPABILITY:
        return
    weight = torch.zeros((out_features, in_features), dtype=FP8_DTYPE, device=device)
    left = torch.zeros((rows, in_features), dtype=FP8_DTYPE, device=device)
    scale_left = torch.ones((rows, 1), dtype=torch.float32, device=device)
    scale_right = torch.ones((1, out_features), dtype=torch.float32, device=device)
    try:
        torch._scaled_mm(
            left,
            weight.t(),
            scale_a=scale_left,
            scale_b=scale_right,
            out_dtype=torch.bfloat16,
            use_fast_accum=False,
        )
    except RuntimeError as error:
        raise RuntimeError(
            f"torch._scaled_mm cannot multiply {in_features}x{out_features} on "
            f"{device}, which {path} needs: {type(error).__name__}: {error}"
        ) from error
    del left, weight
    _CAPABILITY.add(key)


def padded_rows(rows):
    """The row count a call is padded up to, because the kernel requires a multiple of 16."""
    return rows if rows % ROW_QUANTUM == 0 else (rows + ROW_QUANTUM - 1) // ROW_QUANTUM * ROW_QUANTUM


class Fp8Linear(nn.Module):
    """A bf16 linear replaced by one fp8 multiply, with its scales fixed at load."""

    def __init__(self, weight, bias=None, *, stage2_weight=None, stage2_strength=None):
        super().__init__()
        self.in_features = int(weight.shape[1])
        self.out_features = int(weight.shape[0])
        q_weight, scale = quantize_weight(weight)
        self.register_buffer("weight_fp8", q_weight, persistent=False)
        self.register_buffer("weight_scale", scale, persistent=False)
        if stage2_weight is not None:
            self.stage2_strength = validate_stage2_strength(
                stage2_strength, "Pre-merged stage-2 FP8 weight"
            )
            s2_weight, s2_scale = quantize_weight(stage2_weight)
            self.register_buffer("stage2_weight_fp8", s2_weight, persistent=False)
            self.register_buffer("stage2_weight_scale", s2_scale, persistent=False)
        else:
            self.stage2_strength = None
            self.register_buffer("stage2_weight_fp8", None, persistent=False)
            self.register_buffer("stage2_weight_scale", None, persistent=False)
        if bias is None:
            self.register_parameter("bias", None)
        else:
            self.bias = nn.Parameter(bias.detach().to(torch.bfloat16).clone())

    def buffer_bytes(self):
        total = (
            self.weight_fp8.numel() * self.weight_fp8.element_size()
            + self.weight_scale.numel() * self.weight_scale.element_size()
        )
        if self.stage2_weight_fp8 is not None:
            total += (
                self.stage2_weight_fp8.numel() * self.stage2_weight_fp8.element_size()
                + self.stage2_weight_scale.numel() * self.stage2_weight_scale.element_size()
            )
        if self.bias is not None:
            total += self.bias.numel() * self.bias.element_size()
        return total

    def extra_repr(self):
        base = f"in_features={self.in_features}, out_features={self.out_features}"
        return base if self.stage2_strength is None else f"{base}, stage2_strength={self.stage2_strength}"

    def forward(self, values):
        """Quantize the input, multiply on FP8 tensor cores, add bias, and return BF16."""
        if values.dtype is not torch.bfloat16:
            raise RuntimeError(f"Fp8Linear expects a bfloat16 input, got {values.dtype}.")
        shape = values.shape
        if shape[-1] != self.in_features:
            raise RuntimeError(
                f"Fp8Linear expects a last dimension of {self.in_features}, got {tuple(shape)}."
            )
        strength = current_lora_strength()
        if strength == 0.0 or self.stage2_weight_fp8 is None:
            weight_fp8 = self.weight_fp8
            weight_scale = self.weight_scale
        elif strength == self.stage2_strength:
            weight_fp8 = self.stage2_weight_fp8
            weight_scale = self.stage2_weight_scale
        else:
            raise RuntimeError(
                f"Fp8Linear received unsupported LoRA strength {strength}; "
                f"supported strengths are 0.0 and {self.stage2_strength}."
            )
        rows = values.numel() // self.in_features
        flat = values.reshape(rows, self.in_features)
        # One scale per token: the e4m3 cast saturates, so a quotient above the limit becomes the
        # largest representable magnitude without a separate clamp pass over the activation.
        scale = (flat.abs().amax(dim=-1, keepdim=True).float() / FP8_LIMIT).clamp(min=SCALE_FLOOR)
        quantized = (flat / scale.to(flat.dtype)).to(FP8_DTYPE).contiguous()
        target = padded_rows(rows)
        if target != rows:
            quantized = torch.cat(
                (quantized, quantized.new_zeros((target - rows, self.in_features)))
            )
            scale = torch.cat(
                (scale, torch.ones((target - rows, 1), dtype=scale.dtype, device=scale.device))
            )
        output = torch._scaled_mm(
            quantized,
            weight_fp8.t(),
            scale_a=scale,
            scale_b=weight_scale,
            out_dtype=torch.bfloat16,
            use_fast_accum=False,
        )
        output = output[:rows]
        if self.bias is not None:
            output = output + self.bias
        return output.view(*shape[:-1], self.out_features)


@dataclasses.dataclass(frozen=True)
class _PlannedLayer:
    path: str
    block_index: int
    relative: str
    wrapped: bool
    weight_bytes: int
    lora_bytes: int
    in_features: int
    out_features: int


@dataclasses.dataclass(frozen=True)
class _FusedFp8GroupPlan:
    attn_path: str
    fused_attr: str
    component_names: tuple
    entries: tuple
    any_wrapped: bool
    weight_bytes: int
    lora_bytes: int
    in_features: int
    out_features: int


def _conversion_headroom(standalone, fused_groups=()):
    """Bytes the conversion needs on top of the bf16 layers that are still resident.
    One layer or fused group is converted at a time, so the requirement never grows past one."""
    scratch = WEIGHT_CHUNK_ELEMENTS * 4 * 3
    headroom = 0
    for entry in standalone:
        probe = (
            ROW_QUANTUM * entry.in_features
            + entry.out_features * entry.in_features
            + ROW_QUANTUM * entry.out_features * 2
        )
        layer_temp = entry.weight_bytes * 2 if entry.wrapped else entry.weight_bytes // 2
        headroom = max(headroom, layer_temp + probe + scratch)
    for group in fused_groups:
        probe = (
            ROW_QUANTUM * group.in_features
            + group.out_features * group.in_features
            + ROW_QUANTUM * group.out_features * 2
        )
        layer_temp = group.weight_bytes * 3 if group.any_wrapped else (group.weight_bytes * 3) // 2
        headroom = max(headroom, layer_temp + probe + scratch)
    return headroom


def _plan_fused_groups(planned, *, fuse_qkv):
    """Group planned QKV/KV siblings into fused FP8 projections when all components match."""
    if not fuse_qkv:
        return list(planned), []
    by_block_rel = {(entry.block_index, entry.relative): entry for entry in planned}
    block_indices = sorted({entry.block_index for entry in planned})
    consumed = set()
    fused_groups = []
    for block_index in block_indices:
        for attn_attr, fused_attr, component_names in FUSED_ATTENTION_GROUPS:
            keys = [(block_index, f"{attn_attr}.{name}") for name in component_names]
            if not all(key in by_block_rel for key in keys):
                continue
            entries = tuple(by_block_rel[key] for key in keys)
            if not all(entry.in_features == entries[0].in_features for entry in entries):
                continue
            attn_path = entries[0].path.rsplit(".", 1)[0]
            fused_groups.append(
                _FusedFp8GroupPlan(
                    attn_path=attn_path,
                    fused_attr=fused_attr,
                    component_names=component_names,
                    entries=entries,
                    any_wrapped=any(entry.wrapped for entry in entries),
                    weight_bytes=sum(entry.weight_bytes for entry in entries),
                    lora_bytes=sum(entry.lora_bytes for entry in entries),
                    in_features=entries[0].in_features,
                    out_features=sum(entry.out_features for entry in entries),
                )
            )
            consumed.update(entry.path for entry in entries)
    standalone = [entry for entry in planned if entry.path not in consumed]
    return standalone, fused_groups


def apply_fp8(transformer, layers, stage2_lora_strength=None, *, block_layers=None, fuse_qkv=True):
    """Convert selected block linears in place and report conversion memory stats."""
    selected_blocks = list(transformer.block_range)
    if not selected_blocks:
        raise RuntimeError("No transformer blocks are owned here, so there is nothing to convert to FP8.")
    if block_layers is None:
        target_by_block = {idx: set(layers) for idx in selected_blocks}
    else:
        target_by_block = {idx: set(block_layers.get(idx, ())) for idx in selected_blocks}
    planned = []
    kept = 0
    for path, wrapped in iter_linears(transformer, include_types=(Fp8Linear,)):
        block_index, relative = classify_block_linear(path)
        if block_index not in target_by_block or relative not in target_by_block[block_index]:
            kept += 1
            continue
        module = transformer.get_submodule(path)
        base = module.base if wrapped else module
        if isinstance(base, Fp8Linear):
            raise RuntimeError(f"{path} is already fp8; a model may only be converted once.")
        if not isinstance(base, nn.Linear):
            raise TypeError(f"{path} holds {type(base).__name__}, not a Linear.")
        if not base.weight.is_floating_point() or base.weight.dtype in (
            torch.float8_e4m3fn,
            torch.float8_e5m2,
        ):
            raise TypeError(
                f"{path} holds a {base.weight.dtype} weight, which an fp8 layer cannot be built from."
            )
        if base.in_features % ROW_QUANTUM or base.out_features % ROW_QUANTUM:
            raise RuntimeError(
                f"{path} is {base.in_features}x{base.out_features}, which is not a multiple of "
                f"{ROW_QUANTUM}; torch._scaled_mm cannot multiply it, and leaving it in bf16 "
                f"would silently mix two precisions in one block."
            )
        lora_bytes = (
            module.lora_A.numel() * module.lora_A.element_size()
            + module.lora_B.numel() * module.lora_B.element_size()
            if wrapped
            else 0
        )
        planned.append(
            _PlannedLayer(
                path,
                block_index,
                relative,
                wrapped,
                base.weight.numel() * base.weight.element_size(),
                lora_bytes,
                base.in_features,
                base.out_features,
            )
        )

    if not planned:
        raise RuntimeError(
            f"The FP8 conversion matched no linear in blocks "
            f"[{selected_blocks[0]}, {selected_blocks[-1] + 1}); the configured layers do not match this model."
        )
    if any(entry.wrapped for entry in planned):
        validate_stage2_strength(stage2_lora_strength, "Pre-merging stage-2 LoRA into FP8 weights")
    standalone, fused_groups = _plan_fused_groups(planned, fuse_qkv=fuse_qkv)
    device = next(transformer.parameters()).device
    require_device_capacity(
        device,
        _conversion_headroom(standalone, fused_groups),
        f"converting {len(planned)} layers to fp8",
        hint=(
            "The fp8 weights have to fit beside the bf16 layer they replace until that original "
            "is dropped, so this device has no room to convert in place."
        ),
    )

    # Probe every distinct output shape before mutating any module so an unsupported
    # shape fails atomically rather than leaving a partially converted transformer.
    probe_targets = [
        (group.in_features, group.out_features, f"{group.attn_path}.{group.fused_attr}")
        for group in fused_groups
    ] + [
        (entry.in_features, entry.out_features, entry.path)
        for entry in standalone
    ]
    for in_features, out_features, path in probe_targets:
        _ensure_scaled_mm_supported(ROW_QUANTUM, in_features, out_features, device, path)
    logger.debug(
        f"FP8 plan on {device}: {len(standalone)} standalone layers, {len(fused_groups)} fused groups, "
        f"{len(probe_targets)} probed shape targets"
    )

    bytes_before = 0
    bytes_after = 0
    premerged_lora = 0
    with torch.no_grad():
        for group in fused_groups:
            attn = transformer.get_submodule(group.attn_path)
            modules = [transformer.get_submodule(entry.path) for entry in group.entries]
            bases = [mod.base if entry.wrapped else mod for entry, mod in zip(group.entries, modules)]
            weight, bias = concat_linear_params(bases, allow_mixed_bias=True)
            if group.any_wrapped:
                stage2_weight = torch.cat(
                    [
                        merge_lora_weight(mod, entry.wrapped, stage2_lora_strength)
                        for entry, mod in zip(group.entries, modules)
                    ],
                    dim=0,
                )
                layer = Fp8Linear(
                    weight,
                    bias,
                    stage2_weight=stage2_weight,
                    stage2_strength=stage2_lora_strength,
                )
                del stage2_weight
                premerged_lora += sum(1 for entry in group.entries if entry.wrapped)
            else:
                layer = Fp8Linear(weight, bias)
            del weight, bias
            setattr(attn, group.fused_attr, layer)
            for comp_name in group.component_names:
                setattr(attn, comp_name, None)
            bytes_before += group.weight_bytes + group.lora_bytes
            bytes_after += layer.buffer_bytes()
            del bases, modules, layer

        for entry in standalone:
            module = transformer.get_submodule(entry.path)
            base = module.base if entry.wrapped else module
            if entry.wrapped:
                merged = merge_lora_weight(module, True, stage2_lora_strength)
                layer = Fp8Linear(
                    base.weight,
                    base.bias,
                    stage2_weight=merged,
                    stage2_strength=stage2_lora_strength,
                )
                del merged
                premerged_lora += 1
            else:
                layer = Fp8Linear(base.weight, base.bias)
            replace_module(transformer, entry.path, layer)
            bytes_before += entry.weight_bytes + entry.lora_bytes
            bytes_after += layer.buffer_bytes()
            del base, module, layer

    return {
        "blocks": [selected_blocks[0], selected_blocks[-1] + 1],
        "converted": len(standalone) + len(fused_groups),
        "fused_groups": len(fused_groups),
        "premerged_lora": premerged_lora,
        "kept": kept,
        "weight_gb_before": round(bytes_before / 1024**3, 4),
        "weight_gb_after": round(bytes_after / 1024**3, 4),
    }
