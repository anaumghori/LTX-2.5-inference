import dataclasses
from typing import Optional
import torch

from src.cache import ResidualCache
from src.logging_utils import get_logger
from src.model.attention_backend import stage_backends
from src.model.lora import lora_strength
from src.model.pipeline import combine_guided_step, stage_one_schedulers
from src.model.transformer import (
    STAGE_CONDITIONING_TENSORS,
    STEP_CONDITIONING_TENSORS,
    PassConditioning,
)
from src.parallelism.plan import stage2_settings, stg_pass_after_decision, uses_text_guidance
from src.parallelism.runtime import DecodePayload, ExecutionRuntime, ExecutionState
from src.profiling import end_step

logger = get_logger(__name__)


@dataclasses.dataclass
class BackLane(ExecutionState):
    """The second GPU's own state, on top of what every lane carries."""
    coarse_audio_latents: Optional[torch.Tensor]
    scheduler: object
    audio_scheduler: object
    captured: dict
    predictions: dict
    cfg_conditioning: Optional[PassConditioning]
    ref_tokens: Optional[torch.Tensor]
    refined_ref_tokens: Optional[torch.Tensor]
    conditioning: dict
    text_guidance: bool = False
    cached_guidance_deltas: dict = dataclasses.field(default_factory=dict)


class BackHalf(ExecutionRuntime):
    """The pipeline components on the second GPU: trailing blocks, samplers, decoders, and file output."""
    def __init__(
        self,
        model_config,
        engine_config,
        transformer,
        vae,
        audio_vae,
        vocoder,
        upsampler,
        device,
        dtype,
        split,
        lora_installed,
    ):
        super().__init__(model_config, engine_config, transformer, device, dtype, split, lora_installed)
        self.vae = vae
        self.audio_vae = audio_vae
        self.vocoder = vocoder
        self.upsampler = upsampler

    def _validate(self, settings):
        self._check_crop_size(settings)
        if settings.higher_resolution and self.upsampler is None:
            raise ValueError("higher_resolution is enabled but no upsampler is loaded.")
        self._check_refinement_support(settings)
        self._check_patch_size(settings)

    @torch.no_grad()
    def prepare(self, request_id, lane_index, settings, num_frames):
        """Build a request's coarse-stage state and encode its reference frame, if any."""
        self._validate(settings)
        video_grid = self.geometry.video_grid_for(num_frames, settings.height, settings.width)
        audio_grid = self.geometry.audio_grid(num_frames)
        ref_tokens = None
        refined_ref_tokens = None
        ref_token_mask = None
        if settings.image_path:
            ref_tokens, refined_ref_tokens = self.encode_reference_tokens(
                self.vae,
                settings.image_path,
                settings.height,
                settings.width,
                include_refined=settings.higher_resolution,
            )
            ref_token_mask = self._ref_token_mask(video_grid)
        lane = BackLane(
            request_id=request_id,
            lane=lane_index,
            settings=settings,
            stage=0,
            stage_settings=settings,
            passes=(),
            queue=[],
            step_reuse=False,
            latents=None,
            audio_latents=None,
            coarse_audio_latents=None,
            timesteps=torch.empty(0),
            step_index=0,
            scheduler=None,
            audio_scheduler=None,
            cache=None,
            captured={},
            predictions={},
            cfg_conditioning=None,
            rotary_emb=None,
            ref_token_mask=ref_token_mask,
            conditioning={},
            ref_tokens=ref_tokens,
            refined_ref_tokens=refined_ref_tokens,
            video_grid=video_grid,
            audio_grid=audio_grid,
        )
        self.start_stage(lane, 0)
        return lane, ref_tokens

    def start_stage(self, lane, stage):
        if stage == 0:
            lane.stage_settings = lane.settings
            lane.scheduler, lane.audio_scheduler, lane.timesteps = stage_one_schedulers(
                self.model_config.scheduler, lane.settings, self.device
            )
            lane.cache = None
            if self.plan.split_index < self.plan.cache_end:
                lane.cache = ResidualCache(
                    total_blocks=self.plan.block_count,
                    replay_start=self.plan.split_index,
                    replay_end=self.plan.cache_end,
                    settings=self.engine_config.cache,
                    lane_index=lane.lane,
                    decision_pass=None,
                )
        else:
            lane.stage_settings = stage2_settings(lane.settings)
            lane.scheduler, lane.audio_scheduler, lane.timesteps = self.stage_two_schedulers()
            lane.cache = None
            lane.video_grid = lane.video_grid.refined()
        lane.stage = stage
        lane.text_guidance = uses_text_guidance(lane.stage_settings)
        lane.passes = self._stage_passes(lane.stage_settings, lane.cache)
        lane.queue = []
        lane.step_index = 0
        lane.step_reuse = False
        lane.predictions = {}
        lane.cached_guidance_deltas.clear()
        lane.captured = {}
        lane.cfg_conditioning = None
        lane.conditioning = {}
        lane.rotary_emb = self._rotary(lane.video_grid, lane.audio_grid)
        logger.debug(
            f"Request {lane.request_id} stage {stage + 1}: {len(lane.timesteps)} steps, "
            f"{lane.video_grid.tokens} video tokens, {lane.audio_grid.tokens} audio tokens"
        )

    def adopt_state(self, lane, video, audio):
        """Take the latents a stage starts from, as sent by the first GPU."""
        self._adopt_latents(lane, video, audio, f"stage {lane.stage + 1}")
        self.begin_step(lane)

    def begin_step(self, lane):
        self._open_step(lane)
        lane.queue = [plan for plan in lane.passes if plan.name != "stg"]
        lane.predictions = {}
        lane.cached_guidance_deltas.clear()
        lane.captured = {}

    def _run_blocks(self, lane, plan, hidden_states, audio_hidden_states, conditioning, reuse):
        with lora_strength(self._adapter_strength(lane)), stage_backends(self._backend_stage(lane)):
            hidden_states, audio_hidden_states, used = self._blocks(
                lane,
                plan,
                hidden_states,
                audio_hidden_states,
                conditioning,
                reuse,
                lo=max(plan.start_block, self.plan.split_index),
                hi=self.plan.block_count,
                capture_block=self.plan.stg_start if plan.captures else None,
                captured_states=lane.captured,
            )
            video, audio = self.transformer.finalize(
                hidden_states,
                audio_hidden_states,
                conditioning,
                ref_token_mask=lane.ref_token_mask,
            )
        return used, video, audio

    def accept_pass(self, lane, plan, header, tensors):
        """Run this GPU's blocks for a pass whose input arrived from the first GPU."""
        if header.stage != lane.stage:
            raise RuntimeError(
                f"Request {lane.request_id} received a stage {header.stage + 1} pass while in stage "
                f"{lane.stage + 1}."
            )
        if header.step != lane.step_index:
            raise RuntimeError(
                f"Request {lane.request_id} received a pass for step {header.step} while in step "
                f"{lane.step_index}."
            )
        if header.pass_code != plan.code or header.batch != plan.batch:
            raise RuntimeError(
                f"Request {lane.request_id} expected pass {plan.name} with batch {plan.batch} but received "
                f"pass code {header.pass_code} with batch {header.batch}."
            )
        if header.start_block != 0:
            raise RuntimeError(
                f"Request {lane.request_id} received a {plan.name} pass that starts at block "
                f"{header.start_block}; only passes built from the top of the stack cross the boundary."
            )
        hidden_states, audio_hidden_states = tensors[0], tensors[1]
        if (
            header.video_tokens != hidden_states.shape[1]
            or header.video_width != hidden_states.shape[2]
            or header.audio_tokens != audio_hidden_states.shape[1]
            or header.audio_width != audio_hidden_states.shape[2]
        ):
            raise RuntimeError(
                f"Request {lane.request_id} announced {header.video_tokens} video tokens of width "
                f"{header.video_width} and {header.audio_tokens} audio tokens of width {header.audio_width}, "
                f"but sent {tuple(hidden_states.shape)} and {tuple(audio_hidden_states.shape)}."
            )
        if not plan.cached and header.reuse:
            raise RuntimeError(
                f"Request {lane.request_id} received a {plan.name} pass that claims to replay the cache, "
                f"but that pass runs the whole stack from block {plan.start_block} and reuses nothing."
            )
        if plan.cached and header.reuse:
            recorded = lane.cache.residual_step(plan.name)
            if recorded != header.cache_epoch:
                raise RuntimeError(
                    f"Request {lane.request_id} pass {plan.name} was told to replay the residual recorded at "
                    f"step {header.cache_epoch}, but this half recorded it at step {recorded}; the two halves "
                    "disagree about which step they are in."
                )
        conditioning = self._conditioning(lane, plan, header, tensors[2:])
        reuse, video, audio = self._run_blocks(
            lane, plan, hidden_states, audio_hidden_states, conditioning, header.reuse
        )
        lane.predictions[plan.name] = (video, audio)
        if plan.cached:
            lane.step_reuse = reuse
        if plan.name == "cfg":
            lane.cfg_conditioning = conditioning
        return reuse

    def _conditioning(self, lane, plan, header, sent):
        """Rebuild a pass's conditioning, storing the stage-constant part once per (stage, batch)."""
        key = (header.stage, plan.batch)
        expected = STEP_CONDITIONING_TENSORS + (
            STAGE_CONDITIONING_TENSORS if header.carries_conditioning else 0
        )
        if len(sent) != expected:
            raise RuntimeError(
                f"Request {lane.request_id} pass {plan.name} carried {len(sent)} conditioning tensors, "
                f"expected {expected} with carries_conditioning={header.carries_conditioning}."
            )
        if header.carries_conditioning:
            lane.conditioning[key] = sent[STEP_CONDITIONING_TENSORS:]
        constant = lane.conditioning.get(key)
        if constant is None:
            raise RuntimeError(
                f"Request {lane.request_id} pass {plan.name} arrived without the stage conditioning for "
                f"stage {header.stage + 1} at batch {plan.batch}, and this half was never sent one."
            )
        if constant[0].shape[0] != plan.batch:
            raise RuntimeError(
                f"Request {lane.request_id} pass {plan.name} runs at batch {plan.batch} but the stage "
                f"conditioning this half holds describes {constant[0].shape[0]} sample(s)."
            )
        return PassConditioning.from_tensors(sent[:STEP_CONDITIONING_TENSORS], constant)

    @torch.no_grad()
    def run_local(self, lane, plan):
        """Run a mid-stack (STG) pass on this GPU, starting from the state captured earlier in the step."""
        captured = lane.captured.get("state")
        if captured is None:
            raise RuntimeError(
                f"Request {lane.request_id} reached its {plan.name} pass without a captured state at block "
                f"{self.plan.stg_start}; the guidance pass never reached that block."
            )
        conditioning = lane.cfg_conditioning.positive_branch()
        hidden_states, audio_hidden_states = captured
        _, video, audio = self._run_blocks(
            lane, plan, hidden_states, audio_hidden_states, conditioning, False
        )
        lane.predictions[plan.name] = (video, audio)

    def finish_pass(self, lane, plan):
        self._pop_plan(lane, plan)
        if plan.name == "cfg":
            if lane.step_reuse:
                lane.queue.clear()
            else:
                follow = stg_pass_after_decision(lane.passes, lane.step_reuse)
                if follow is not None:
                    lane.queue.insert(0, follow)

    def finish_step(self, lane):
        """Combine a step's pass predictions into one sampler step and return the new latents."""
        lane.latents, lane.audio_latents = combine_guided_step(
            lane.latents,
            lane.audio_latents,
            lane.predictions,
            lane.stage_settings,
            lane.text_guidance,
            lane.step_index,
            lane.timesteps[lane.step_index],
            lane.scheduler,
            lane.audio_scheduler,
            ref_tokens=lane.ref_tokens,
            tokens_per_frame=lane.video_grid.tokens_per_frame,
            cached_guidance_deltas=lane.cached_guidance_deltas,
        )
        lane.step_index += 1
        lane.queue = []
        lane.predictions = {}
        lane.cached_guidance_deltas.clear()
        lane.captured = {}
        end_step(lane.lane)
        return lane.latents, lane.audio_latents

    def refine_noise(self, lane):
        generator = torch.Generator(device=self.device).manual_seed(lane.settings.seed)
        coarse = lane.video_grid
        torch.randn(
            (
                1,
                self.geometry.latent_channels,
                coarse.latent_frames,
                coarse.latent_height,
                coarse.latent_width,
            ),
            generator=generator,
            device=self.device,
            dtype=torch.float32,
        )
        torch.randn(
            (1, self.geometry.audio_latent_channels, lane.audio_grid.frames, lane.audio_grid.mel_bins),
            generator=generator,
            device=self.device,
            dtype=torch.float32,
        )
        refined = coarse.refined()
        return (
            torch.randn(
                (1, refined.tokens, self.geometry.latent_channels),
                generator=generator,
                device=self.device,
                dtype=torch.float32,
            ),
            torch.randn(
                (1, lane.audio_grid.tokens, lane.audio_grid.width),
                generator=generator,
                device=self.device,
                dtype=torch.float32,
            ),
        )

    @torch.no_grad()
    def begin_refinement(self, lane):
        """Reshape a finished coarse stage into the refinement stage's larger grid."""
        video_noise, audio_noise = self.refine_noise(lane)
        refined_latents, refined_audio_latents = self.upsample_and_renoise(
            lane.request_id,
            lane.latents,
            lane.audio_latents,
            lane.video_grid,
            self.vae,
            self.upsampler,
            video_noise,
            audio_noise,
            refined_ref_tokens=lane.refined_ref_tokens,
            image_strength=lane.settings.image_strength,
        )
        refined = lane.video_grid.refined()
        lane.coarse_audio_latents = lane.audio_latents
        lane.latents = refined_latents
        lane.audio_latents = refined_audio_latents
        lane.ref_tokens = lane.refined_ref_tokens
        lane.refined_ref_tokens = None
        lane.ref_token_mask = self._ref_token_mask(refined) if lane.settings.image_path else None
        self.start_stage(lane, 1)
        self.begin_step(lane)
        logger.debug(
            f"Request {lane.request_id} refinement stage prepared: {refined.tokens} video tokens at "
            f"{refined.latent_height}x{refined.latent_width}, {len(lane.timesteps)} steps"
        )
        return lane.latents, lane.audio_latents

    def decode_payload(self, lane):
        return DecodePayload(
            latents=lane.latents,
            audio_latents=lane.coarse_audio_latents if lane.stage == 1 else lane.audio_latents,
            video_grid=lane.video_grid,
            audio_grid=lane.audio_grid,
            seed=lane.settings.seed,
        )

    def decode(self, payload):
        return self.decode_media(self.vae, self.audio_vae, self.vocoder, payload)
