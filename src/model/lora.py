import contextlib
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.logging_utils import get_logger
from src.model.transformer import FUSED_ATTENTION_GROUPS, _ForeignBlock

logger = get_logger(__name__)

# Checkpoint files name layers differently than this codebase; longer prefixes come first
# because only the first matching prefix is applied.
CHECKPOINT_TO_LOCAL_PREFIXES = [
    ("audio_embeddings_connector.transformer_1d_blocks.", "connectors.audio_connector.transformer_blocks."),
    ("video_embeddings_connector.transformer_1d_blocks.", "connectors.video_connector.transformer_blocks."),
    ("audio_embeddings_connector.", "connectors.audio_connector."),
    ("video_embeddings_connector.", "connectors.video_connector."),
    ("av_ca_a2v_gate_adaln_single", "av_cross_attn_video_a2v_gate"),
    ("av_ca_audio_scale_shift_adaln_single", "av_cross_attn_audio_scale_shift"),
    ("av_ca_v2a_gate_adaln_single", "av_cross_attn_audio_v2a_gate"),
    ("av_ca_video_scale_shift_adaln_single", "av_cross_attn_video_scale_shift"),
    ("audio_prompt_adaln_single", "audio_prompt_adaln"),
    ("prompt_adaln_single", "prompt_adaln"),
    ("audio_adaln_single", "audio_time_embed"),
    ("audio_patchify_proj", "audio_proj_in"),
    ("adaln_single", "time_embed"),
    ("patchify_proj", "proj_in"),
]

# The strength every adapter currently computes with. Defaulting to 0.0 ensures an
# adapter never fires outside an explicit stage scope.
_strength = 0.0


@contextlib.contextmanager
def lora_strength(value):
    global _strength
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"LoRA strength must be finite and non-negative, got {value}.")
    previous = _strength
    _strength = value
    try:
        yield
    finally:
        _strength = previous


def current_lora_strength():
    return _strength


def map_lora_target(key):
    """Translate a LoRA weight name from checkpoint naming to this codebase's naming"""
    # Strip training-wrapper prefixes added by different saving paths, since they do
    # not correspond to real modules in this codebase.
    for prefix in ["base_model.model.", "model.diffusion_model.", "diffusion_model.", "transformer."]:
        if key.startswith(prefix):
            key = key[len(prefix):]
            break
    # Some checkpoints store every name under an extra grouping level that carries no
    # meaning here, so collapse it before matching.
    key = key.replace(".default.", ".")
    # Apply only the first matching rename so a general prefix cannot overwrite a more
    # specific one above. Matching requires a full path segment so similar names that
    # merely share leading characters are not renamed by accident.
    for checkpoint_prefix, local_prefix in CHECKPOINT_TO_LOCAL_PREFIXES:
        checkpoint_prefix = checkpoint_prefix.rstrip(".")
        if key == checkpoint_prefix or key.startswith(checkpoint_prefix + "."):
            key = local_prefix.rstrip(".") + key[len(checkpoint_prefix):]
            break
    return key


def parse_lora_state_dict(state):
    """Collect LoRA matrices from a checkpoint into transformer and connector target maps."""
    flat = {}
    scales = {}
    for key, value in state.items():
        key = map_lora_target(key)
        if key.endswith(".lora_A.weight"):
            target = key[: -len(".lora_A.weight")]
            flat.setdefault(target, {})["A"] = value
        elif key.endswith(".lora_B.weight"):
            target = key[: -len(".lora_B.weight")]
            flat.setdefault(target, {})["B"] = value
        elif key.endswith(".alpha"):
            target = key[: -len(".alpha")]
            scales[target] = float(value.reshape(-1)[0])
        else:
            raise ValueError(f"Unrecognized LoRA key {key}")
    if not flat:
        raise ValueError("LoRA state dict contains no lora_A/lora_B weight pairs")
    transformer_entries = {}
    connector_entries = {}
    for target, pair in flat.items():
        if "A" not in pair or "B" not in pair:
            raise ValueError(f"LoRA target {target} is missing its A or B matrix")
        rank = pair["A"].shape[0]
        if pair["B"].shape[1] != rank:
            raise ValueError(f"LoRA matrices for {target} have incompatible shapes {tuple(pair['A'].shape)} and {tuple(pair['B'].shape)}")
        # The effective strength is the stored alpha divided by rank. When no alpha was saved,
        # defaulting to rank gives a strength of one, which leaves the low-rank update unscaled.
        alpha = scales.get(target, float(rank))
        pair["scale"] = alpha / float(rank)
        # Connector and transformer weights live in different root modules at apply time,
        # so split them now and strip the shared leading path from connector entries.
        if target.startswith("connectors."):
            connector_entries[target[len("connectors."):]] = pair
        else:
            transformer_entries[target] = pair
    logger.debug(f"Parsed LoRA with {len(transformer_entries)} transformer targets and {len(connector_entries)} connector targets")
    return transformer_entries, connector_entries


def resolve_parent(root, dotted_path):
    """Find the parent module and attribute name for a dotted target path."""
    parts = dotted_path.split(".")
    module = root
    for part in parts[:-1]:
        if part.isdigit():
            module = module[int(part)]
        else:
            module = getattr(module, part)
    return module, parts[-1]


def replace_module(root, dotted_path, new_module):
    """Install `new_module` at `dotted_path` inside `root`."""
    holder, attribute = resolve_parent(root, dotted_path)
    if attribute.isdigit():
        holder[int(attribute)] = new_module
    else:
        setattr(holder, attribute, new_module)


def iter_linears(root, *, include_types=()):
    """Yield `(path, wrapped)` for every convertible linear, skipping `.base` inside LoRA wrappers."""
    wrappers = {
        path for path, module in root.named_modules() if isinstance(module, LoRAAugmentedLinear)
    }
    plan = []
    for path, module in root.named_modules():
        if not path:
            continue
        if include_types and isinstance(module, include_types):
            plan.append((path, False))
            continue
        if isinstance(module, LoRAAugmentedLinear):
            plan.append((path, True))
            continue
        if not isinstance(module, nn.Linear):
            continue
        if path.endswith(".base") and path[: -len(".base")] in wrappers:
            continue
        plan.append((path, False))
    return plan


def concat_linear_params(bases, *, allow_mixed_bias=True, context="layers"):
    """Concatenate weights and optional biases along output rows across fused projections."""
    weight = torch.cat([base.weight.detach() for base in bases], dim=0)
    bias_flags = [base.bias is not None for base in bases]
    if not any(bias_flags):
        return weight, None
    if not all(bias_flags) and not allow_mixed_bias:
        raise RuntimeError(f"Cannot fuse {context}: inconsistent bias presence {bias_flags}.")
    bias = torch.cat(
        [
            base.bias.detach()
            if base.bias is not None
            else torch.zeros(base.out_features, device=weight.device, dtype=weight.dtype)
            for base in bases
        ],
        dim=0,
    )
    return weight, bias


def validate_stage2_strength(stage2_strength, context):
    """Ensure a pre-merged Stage-2 LoRA strength is a positive finite float."""
    if (
        stage2_strength is None
        or not math.isfinite(float(stage2_strength))
        or float(stage2_strength) <= 0.0
    ):
        raise ValueError(
            f"{context} requires a positive finite stage2_lora_strength, got {stage2_strength!r}."
        )
    return float(stage2_strength)


class LoRAAugmentedLinear(nn.Module):
    """A linear layer with a low-rank adapter added to its output."""

    def __init__(self, base, lora_a, lora_b, scale):
        super().__init__()
        self.base = base
        device = base.weight.device
        dtype = base.weight.dtype
        self.lora_A = nn.Parameter(lora_a.detach().clone().to(device=device, dtype=dtype))
        self.lora_B = nn.Parameter(lora_b.detach().clone().to(device=device, dtype=dtype))
        self.lora_scale = scale
        self._fuse_row_threshold = (base.in_features * base.out_features) // (
            base.in_features + base.out_features
        )

    def forward(self, x):
        strength = _strength
        if strength == 0.0:
            return self.base(x)
        rows = x.numel() // self.base.in_features
        if rows > self._fuse_row_threshold:
            weight = torch.addmm(
                self.base.weight,
                self.lora_B,
                self.lora_A,
                alpha=strength * self.lora_scale,
            )
            return F.linear(x, weight, self.base.bias)
        out = self.base(x)
        # Run the low-rank path in its stored precision for stability before adding to `out`.
        lora_out = F.linear(F.linear(x.to(self.lora_A.dtype), self.lora_A), self.lora_B)
        return out + (strength * self.lora_scale) * lora_out.to(out.dtype)


def merge_lora_weight(module, wrapped, stage2_lora_strength):
    """Return a detached weight matrix with any Stage-2 LoRA adapter baked in at `stage2_lora_strength`."""
    base = module.base if wrapped else module
    if not wrapped:
        return base.weight.detach()
    return torch.addmm(
        base.weight.detach(),
        module.lora_B.detach(),
        module.lora_A.detach(),
        alpha=float(stage2_lora_strength) * module.lora_scale,
    )


class FusedLoRAAugmentedLinear(nn.Module):
    """Fused QKV/KV linear whose component slices keep independent Stage-2 LoRA adapters."""
    def __init__(self, base, components):
        super().__init__()
        self.base = base
        self.lora_As = nn.ParameterList()
        self.lora_Bs = nn.ParameterList()
        slices = []
        offset = 0
        for comp in components:
            if isinstance(comp, LoRAAugmentedLinear):
                out_features = comp.base.out_features
                adapter_idx = len(self.lora_As)
                self.lora_As.append(nn.Parameter(comp.lora_A.detach().clone()))
                self.lora_Bs.append(nn.Parameter(comp.lora_B.detach().clone()))
                slices.append((offset, out_features, comp.lora_scale, adapter_idx))
            else:
                out_features = comp.out_features
                slices.append((offset, out_features, 0.0, None))
            offset += out_features
        self._slices = tuple(slices)
        self._fuse_row_threshold = (base.in_features * base.out_features) // (
            base.in_features + base.out_features
        )

    def forward(self, x):
        strength = _strength
        if strength == 0.0:
            return self.base(x)
        rows = x.numel() // self.base.in_features
        if rows > self._fuse_row_threshold:
            weight_chunks = [
                self.base.weight[offset : offset + length]
                if adapter_idx is None
                else torch.addmm(
                    self.base.weight[offset : offset + length],
                    self.lora_Bs[adapter_idx],
                    self.lora_As[adapter_idx],
                    alpha=strength * scale,
                )
                for offset, length, scale, adapter_idx in self._slices
            ]
            return F.linear(x, torch.cat(weight_chunks, dim=0), self.base.bias)
        out = self.base(x)
        delta_chunks = [
            out.new_zeros((*out.shape[:-1], length))
            if adapter_idx is None
            else (strength * scale)
            * F.linear(
                F.linear(x.to(self.lora_As[adapter_idx].dtype), self.lora_As[adapter_idx]),
                self.lora_Bs[adapter_idx],
            ).to(out.dtype)
            for offset, length, scale, adapter_idx in self._slices
        ]
        return out + torch.cat(delta_chunks, dim=-1)


def fuse_bf16_attention(transformer, *, fuse_qkv=True):
    """Fuse adjacent same-input BF16 attention projections (`to_qkv`, `to_kv`) across blocks."""
    if not fuse_qkv:
        return 0
    fused_groups = 0
    for block in getattr(transformer, "transformer_blocks", ()):
        for attn_attr, fused_attr, component_names in FUSED_ATTENTION_GROUPS:
            attn = getattr(block, attn_attr, None)
            if attn is None or getattr(attn, fused_attr, None) is not None:
                continue
            components = [getattr(attn, name, None) for name in component_names]
            bases = [
                comp.base if isinstance(comp, LoRAAugmentedLinear) else comp
                for comp in components
            ]
            if not all(isinstance(base, nn.Linear) for base in bases):
                continue
            in_features = bases[0].in_features
            device = bases[0].weight.device
            dtype = bases[0].weight.dtype
            if not all(
                base.in_features == in_features and base.weight.device == device and base.weight.dtype == dtype
                for base in bases
            ):
                continue
            merged_weight, merged_bias = concat_linear_params(bases, allow_mixed_bias=True)
            with torch.device("meta"):
                base_linear = nn.Linear(
                    in_features,
                    merged_weight.shape[0],
                    bias=merged_bias is not None,
                )
            base_linear.weight = nn.Parameter(merged_weight)
            if merged_bias is not None:
                base_linear.bias = nn.Parameter(merged_bias)
            if any(isinstance(comp, LoRAAugmentedLinear) for comp in components):
                fused = FusedLoRAAugmentedLinear(base_linear, components)
            else:
                fused = base_linear
            setattr(attn, fused_attr, fused)
            for name in component_names:
                setattr(attn, name, None)
            fused_groups += 1
    if fused_groups:
        logger.debug(f"Fused {fused_groups} BF16 attention projection groups")
    return fused_groups


def _resolve_owned_target(root, target):
    parts = target.split(".")
    is_partial_transformer = hasattr(root, "block_range") and (not root.with_input or not root.with_output)
    if is_partial_transformer and not hasattr(root, parts[0]):
        return None, None
    module = root
    for part in parts[:-1]:
        module = module[int(part)] if part.isdigit() else getattr(module, part)
        if isinstance(module, _ForeignBlock):
            return None, None
    return module, parts[-1]


def apply_lora(root, entries):
    """Attach LoRA adapters to matching linear layers owned by `root`."""
    applied = 0
    skipped = []
    for target, pair in entries.items():
        parent, name = _resolve_owned_target(root, target)
        base = None if parent is None else getattr(parent, name, None)
        if not isinstance(base, nn.Linear):
            skipped.append(target)
            continue
        if pair["A"].shape[1] != base.in_features or pair["B"].shape[0] != base.out_features:
            raise ValueError(
                f"LoRA matrices for {target} do not match Linear({base.in_features}, {base.out_features})"
            )
        setattr(parent, name, LoRAAugmentedLinear(base, pair["A"], pair["B"], pair["scale"]))
        applied += 1
    if skipped:
        logger.debug(
            f"LoRA skipped {len(skipped)} of {len(entries)} targets outside this module "
            f"(first: {skipped[0]})"
        )
    if entries and not applied:
        raise ValueError(
            f"LoRA matched none of its {len(entries)} targets in this module, so the adapter does not belong to it"
        )
    logger.debug(
        f"Applied LoRA to {applied} of {len(entries)} targets ({len(skipped)} outside this module)"
    )
