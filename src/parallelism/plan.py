import dataclasses
from typing import Optional

# Passes travel as short codes, so the receiving GPU can name the pass it was told to run
# without sending the name as text.
PASS_CFG = 1
PASS_STG = 2
PASS_MODALITY = 3


def uses_text_guidance(settings):
    """Whether text guidance runs a negative and a positive prompt side by side."""
    return settings.guidance_scale != 1.0 or settings.audio_guidance_scale != 1.0


def stage2_settings(settings):
    return dataclasses.replace(
        settings,
        guidance_scale=1.0,
        stg_scale=0.0,
        modality_scale=1.0,
        guidance_rescale=0.0,
        audio_guidance_scale=1.0,
        audio_stg_scale=0.0,
        audio_modality_scale=1.0,
        audio_guidance_rescale=0.0,
    )


@dataclasses.dataclass(frozen=True)
class PipelineSplit:
    """How the transformer block stack is divided between the two GPUs, decided once at startup."""
    block_count: int
    front_blocks: int
    cache_start: int
    cache_end: int
    stg_start: int
    has_stg: bool

    @property
    def split_index(self):
        """Index of the first block the second GPU owns."""
        return self.front_blocks

    @property
    def front_range(self):
        return range(0, self.front_blocks)

    @property
    def back_range(self):
        return range(self.front_blocks, self.block_count)

    def describe(self):
        return (
            f"{self.block_count} blocks split after block {self.front_blocks - 1}: "
            f"front {self.front_range.start}-{self.front_range.stop - 1}, "
            f"back {self.back_range.start}-{self.back_range.stop - 1}, "
            f"cache {self.cache_start}-{self.cache_end - 1}, "
            f"mid-stack start {self.stg_start if self.has_stg else 'unused'}"
        )


@dataclasses.dataclass(frozen=True)
class FullStackPlan:
    """Block, cache, and guidance boundaries when each GPU holds the full transformer stack."""
    block_count: int
    cache_start: int
    cache_end: int
    stg_start: int
    has_stg: bool

    def describe(self):
        return (
            f"{self.block_count} blocks full-replica (0-{self.block_count - 1}), "
            f"cache {self.cache_start}-{self.cache_end - 1}, "
            f"mid-stack start {self.stg_start if self.has_stg else 'unused'}"
        )


def has_guidance_passes(settings):
    """Which guidance passes the settings enable: mid-stack (STG) and modality isolation."""
    stg = settings.stg_scale != 0.0 or settings.audio_stg_scale != 0.0
    modality = settings.modality_scale != 1.0 or settings.audio_modality_scale != 1.0
    return stg, modality


def plan_split(block_count, settings, cache_settings):
    has_stg, has_modality = has_guidance_passes(settings)
    if has_stg and not settings.stg_blocks:
        raise ValueError("stg_blocks cannot be empty when STG guidance is enabled.")
    stg_start = min(settings.stg_blocks) if has_stg else block_count
    full_stack_passes = (2 if uses_text_guidance(settings) else 1) + (1 if has_modality else 0)
    mid_stack_blocks = block_count - stg_start if has_stg else 0
    split = round((block_count * full_stack_passes + mid_stack_blocks) / (2 * full_stack_passes))
    lower_bound = cache_settings.leading_blocks + 1
    cache_end = block_count - cache_settings.tail_blocks
    max_split_for_cache = cache_end - 1 if cache_settings.leading_blocks > 0 else cache_end
    upper_bound = min(max_split_for_cache, stg_start)
    if lower_bound > upper_bound:
        raise ValueError(
            f"The cache keeps blocks {cache_settings.leading_blocks} through "
            f"{cache_end - 1} and the mid-stack pass starts at {stg_start}, "
            "so there is no block to split after."
        )
    split = min(max(split, lower_bound), upper_bound)
    return PipelineSplit(
        block_count=block_count,
        front_blocks=split,
        cache_start=cache_settings.leading_blocks,
        cache_end=cache_end,
        stg_start=stg_start,
        has_stg=has_stg,
    )


def plan_full_stack(block_count, settings, cache_settings):
    has_stg, _ = has_guidance_passes(settings)
    if has_stg and not settings.stg_blocks:
        raise ValueError("stg_blocks cannot be empty when STG guidance is enabled.")
    stg_start = min(settings.stg_blocks) if has_stg else block_count
    cache_start = cache_settings.leading_blocks
    cache_end = block_count - cache_settings.tail_blocks
    if not 0 <= cache_start <= cache_end <= block_count:
        raise ValueError(
            f"Cache region [{cache_start}, {cache_end}) does not fit inside {block_count} blocks."
        )
    if has_stg and not 0 <= stg_start < block_count:
        raise ValueError(
            f"Mid-stack guidance start block {stg_start} does not fit inside {block_count} blocks."
        )
    return FullStackPlan(
        block_count=block_count,
        cache_start=cache_start,
        cache_end=cache_end,
        stg_start=stg_start,
        has_stg=has_stg,
    )


@dataclasses.dataclass(frozen=True)
class PassPlan:
    """One transformer pass over the block stack within a step."""
    name: str
    code: int
    batch: int
    start_block: int
    captures: bool
    isolates_modalities: bool
    cached: bool

    @property
    def needs_front(self):
        """Whether the first GPU has any blocks to run for this pass."""
        return self.start_block == 0

    def describe(self):
        return (
            f"{self.name} batch {self.batch} from block {self.start_block}"
            f"{' capturing' if self.captures else ''}"
            f"{' isolated' if self.isolates_modalities else ''}"
        )


def step_passes(settings, plan):
    """The passes one step runs, in execution order."""
    stg, modality = has_guidance_passes(settings)
    text_guidance = uses_text_guidance(settings)
    passes = [
        PassPlan(
            name="cfg",
            code=PASS_CFG,
            batch=2 if text_guidance else 1,
            start_block=0,
            captures=stg and plan.stg_start > 0,
            isolates_modalities=False,
            cached=plan.cache_start > 0,
        )
    ]
    if stg:
        passes.append(
            PassPlan(
                name="stg",
                code=PASS_STG,
                batch=1,
                start_block=plan.stg_start,
                captures=False,
                isolates_modalities=False,
                cached=False,
            )
        )
    if modality:
        passes.append(
            PassPlan(
                name="modality",
                code=PASS_MODALITY,
                batch=1,
                start_block=0,
                captures=False,
                isolates_modalities=True,
                cached=False,
            )
        )
    return tuple(passes)


def stg_pass_after_decision(passes, reuse) -> Optional[PassPlan]:
    if reuse:
        return None
    return next((candidate for candidate in passes if candidate.name == "stg"), None)
