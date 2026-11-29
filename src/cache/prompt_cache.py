import collections
import dataclasses
from typing import Optional
import torch

from src.logging_utils import get_logger

logger = get_logger(__name__)


def _to_cpu(tensor):
    return None if tensor is None else tensor.detach().cpu()


def _to_device(tensor, device):
    return None if tensor is None else tensor.to(device=device, non_blocking=tensor.is_pinned())


@dataclasses.dataclass(frozen=True)
class PositivePromptEntry:
    """Connector outputs cached on CPU for one prompt at stage 1 and optional stage 2."""
    stage1_video: torch.Tensor
    stage1_audio: torch.Tensor
    stage1_mask: Optional[torch.Tensor]
    stage2_video: Optional[torch.Tensor]
    stage2_audio: Optional[torch.Tensor]
    stage2_mask: Optional[torch.Tensor]


@dataclasses.dataclass(frozen=True)
class NegativePromptEntry:
    """Connector outputs cached on CPU for one negative prompt."""
    video: torch.Tensor
    audio: torch.Tensor
    mask: Optional[torch.Tensor]


class PromptEmbeddingCache:
    """Bounded CPU LRU cache for connector-level prompt embeddings"""

    def __init__(self, max_entries=8):
        if max_entries < 1:
            raise ValueError(f"max_entries must be at least 1, got {max_entries}.")
        self.max_entries = int(max_entries)
        self._positive = collections.OrderedDict()
        self._negative = collections.OrderedDict()

    def get_positive(self, prompt, max_sequence_length, stage2_lora_strength, device):
        key = (prompt, max_sequence_length, stage2_lora_strength)
        entry = self._positive.get(key)
        if entry is None:
            logger.debug(
                f"Positive prompt cache miss (seq_len={max_sequence_length}, "
                f"stage2_lora={stage2_lora_strength}, cached={len(self._positive)})"
            )
            return None
        self._positive.move_to_end(key)
        logger.debug(
            f"Positive prompt cache hit (seq_len={max_sequence_length}, "
            f"stage2_lora={stage2_lora_strength}, cached={len(self._positive)})"
        )
        return PositivePromptEntry(
            stage1_video=_to_device(entry.stage1_video, device),
            stage1_audio=_to_device(entry.stage1_audio, device),
            stage1_mask=_to_device(entry.stage1_mask, device),
            stage2_video=_to_device(entry.stage2_video, device),
            stage2_audio=_to_device(entry.stage2_audio, device),
            stage2_mask=_to_device(entry.stage2_mask, device),
        )

    def put_positive(self, prompt, max_sequence_length, stage2_lora_strength, entry):
        key = (prompt, max_sequence_length, stage2_lora_strength)
        self._positive[key] = PositivePromptEntry(
            stage1_video=_to_cpu(entry.stage1_video),
            stage1_audio=_to_cpu(entry.stage1_audio),
            stage1_mask=_to_cpu(entry.stage1_mask),
            stage2_video=_to_cpu(entry.stage2_video),
            stage2_audio=_to_cpu(entry.stage2_audio),
            stage2_mask=_to_cpu(entry.stage2_mask),
        )
        self._positive.move_to_end(key)
        while len(self._positive) > self.max_entries:
            self._positive.popitem(last=False)
            logger.debug(f"Positive prompt cache evicted oldest entry (max={self.max_entries})")

    def get_negative(self, negative_prompt, max_sequence_length, device):
        key = (negative_prompt, max_sequence_length)
        entry = self._negative.get(key)
        if entry is None:
            logger.debug(
                f"Negative prompt cache miss (seq_len={max_sequence_length}, cached={len(self._negative)})"
            )
            return None
        self._negative.move_to_end(key)
        logger.debug(
            f"Negative prompt cache hit (seq_len={max_sequence_length}, cached={len(self._negative)})"
        )
        return (
            _to_device(entry.video, device),
            _to_device(entry.audio, device),
            _to_device(entry.mask, device),
        )

    def put_negative(self, negative_prompt, max_sequence_length, video, audio, mask):
        key = (negative_prompt, max_sequence_length)
        self._negative[key] = NegativePromptEntry(
            video=_to_cpu(video),
            audio=_to_cpu(audio),
            mask=_to_cpu(mask),
        )
        self._negative.move_to_end(key)
        while len(self._negative) > self.max_entries:
            self._negative.popitem(last=False)
            logger.debug(f"Negative prompt cache evicted oldest entry (max={self.max_entries})")
