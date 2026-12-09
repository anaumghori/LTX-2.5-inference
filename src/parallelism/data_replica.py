import dataclasses
from typing import Optional
import torch

from src.cache import PromptEmbeddingCache, ResidualCache
from src.logging_utils import get_logger
from src.model.lora import lora_strength
from src.model.pipeline import combine_guided_step, stage_one_schedulers
from src.parallelism.plan import stage2_settings, stg_pass_after_decision, uses_text_guidance
from src.parallelism.runtime import ExecutionRuntime, ExecutionState
from src.profiling import end_step, span

logger = get_logger(__name__)


@dataclasses.dataclass
class ReplicaState(ExecutionState):
    """Per-request state on a single data-parallel GPU replica."""
    generator: torch.Generator
    prompt_embeds: torch.Tensor
    audio_prompt_embeds: torch.Tensor
    attention_mask: Optional[torch.Tensor]
    pos_prompt_embeds: torch.Tensor
    pos_audio_prompt_embeds: torch.Tensor
    pos_attention_mask: Optional[torch.Tensor]
    stage2_prompt_embeds: Optional[torch.Tensor]
    stage2_audio_prompt_embeds: Optional[torch.Tensor]
    stage2_attention_mask: Optional[torch.Tensor]
    keyframes_mask: torch.Tensor
    coarse_audio_latents: Optional[torch.Tensor]
    scheduler: object
    audio_scheduler: object
    ref_tokens: Optional[torch.Tensor]
    refined_ref_tokens: Optional[torch.Tensor]
    text_guidance: bool = False
    cached_guidance_deltas: dict = dataclasses.field(default_factory=dict)
    positive_prompt_cache_hit: bool = False
    negative_prompt_cache_hit: bool = False
    stage1_reused_steps: int = 0
    stage1_total_steps: int = 0


class DataReplica(ExecutionRuntime):
    """Full single-GPU LTX-2.5 replica supporting GPU-resident or host-staged text encoding."""

    def __init__(
        self,
        model_config,
        engine_config,
        transformer,
        tokenizer,
        text_encoder,
        text_encoder_stager,
        connectors,
        duration_head,
        vae,
        audio_vae,
        vocoder,
        upsampler,
        device,
        dtype,
        plan,
    ):
        super().__init__(
            model_config,
            engine_config,
            transformer,
            device,
            dtype,
            plan,
            duration_head=duration_head,
        )
        self.tokenizer = tokenizer
        self.text_encoder = text_encoder
        self.text_encoder_stager = text_encoder_stager
        self.connectors = connectors
        self.vae = vae
        self.audio_vae = audio_vae
        self.vocoder = vocoder
        self.upsampler = upsampler
        self.prompt_cache = PromptEmbeddingCache()

    @torch.no_grad()
    def prepare(self, request_id, settings):
        """Prepare prompts, grids, noise, schedulers, and reference tokens on one GPU."""
        self._validate_prompt_settings(settings)
        device = self.device
        prompts = self.prepare_prompts(
            settings,
            tokenizer=self.tokenizer,
            text_encoder=self.text_encoder,
            connectors=self.connectors,
            prompt_cache=self.prompt_cache,
            text_encoder_stager=self.text_encoder_stager,
        )
        settings = dataclasses.replace(settings, duration_seconds=prompts.duration_seconds)
        video_grid = self.geometry.video_grid(settings)
        audio_grid = self.geometry.audio_grid(video_grid.num_frames)
        logger.debug(
            f"Request {request_id}: {video_grid.num_frames} frames -> "
            f"latent ({video_grid.latent_frames}, {video_grid.latent_height}, {video_grid.latent_width}), "
            f"{video_grid.tokens} video tokens, {audio_grid.tokens} audio tokens"
        )
        generator = torch.Generator(device=device).manual_seed(settings.seed)
        latents, audio_latents = self._pack_initial_noise(video_grid, audio_grid, generator)
        ref_tokens = None
        refined_ref_tokens = None
        ref_token_mask = None
        if settings.image_path:
            ref_tokens, refined_ref_tokens = self.encode_reference_tokens(
                self.vae, settings.image_path, settings.height, settings.width
            )
            self._blend_reference_tokens(
                latents, ref_tokens.unsqueeze(0), video_grid.tokens_per_frame, settings.image_strength
            )
            ref_token_mask = self._ref_token_mask(video_grid)
        scheduler, audio_scheduler, timesteps = stage_one_schedulers(
            self.model_config.scheduler, settings, device
        )
        cache = None
        if self.plan.cache_start > 0:
            cache = ResidualCache(
                total_blocks=self.plan.block_count,
                replay_start=self.plan.cache_start,
                replay_end=self.plan.cache_end,
                settings=self.engine_config.cache,
                lane_index=0,
                decision_pass="cfg",
            )
        return ReplicaState(
            request_id=request_id,
            lane=0,
            settings=settings,
            stage=0,
            stage_settings=settings,
            passes=self._stage_passes(settings, cache),
            step_reuse=False,
            generator=generator,
            prompt_embeds=prompts.stage1_video,
            audio_prompt_embeds=prompts.stage1_audio,
            attention_mask=prompts.stage1_mask,
            pos_prompt_embeds=prompts.pos_video,
            pos_audio_prompt_embeds=prompts.pos_audio,
            pos_attention_mask=prompts.pos_mask,
            stage2_prompt_embeds=prompts.stage2_video,
            stage2_audio_prompt_embeds=prompts.stage2_audio,
            stage2_attention_mask=prompts.stage2_mask,
            latents=latents,
            audio_latents=audio_latents,
            coarse_audio_latents=None,
            timesteps=timesteps,
            step_index=0,
            scheduler=scheduler,
            audio_scheduler=audio_scheduler,
            cache=cache,
            rotary_emb=self._rotary(video_grid, audio_grid),
            keyframes_mask=self._keyframes_mask(video_grid),
            ref_token_mask=ref_token_mask,
            ref_tokens=ref_tokens,
            refined_ref_tokens=refined_ref_tokens,
            video_grid=video_grid,
            audio_grid=audio_grid,
            text_guidance=uses_text_guidance(settings),
            positive_prompt_cache_hit=prompts.positive_cache_hit,
            negative_prompt_cache_hit=prompts.negative_cache_hit,
            stage1_total_steps=len(timesteps),
        )

    def _execute_pass(self, state, plan, *, captured=None, cfg_conditioning=None):
        if plan.name == "stg" and plan.start_block > 0:
            state_pair = captured.get("state")
            if state_pair is None:
                raise RuntimeError(
                    f"Request {state.request_id} reached {plan.name} without a captured state at block "
                    f"{self.plan.stg_start}."
                )
            conditioning = cfg_conditioning.positive_branch()
            hidden_states, audio_hidden_states = state_pair
            with lora_strength(self._adapter_strength(state)):
                hidden_states, audio_hidden_states, _ = self._blocks(
                    state,
                    plan,
                    hidden_states,
                    audio_hidden_states,
                    conditioning,
                    False,
                    lo=plan.start_block,
                    hi=self.plan.block_count,
                )
                video, audio = self.transformer.finalize(
                    hidden_states,
                    audio_hidden_states,
                    conditioning,
                    ref_token_mask=state.ref_token_mask,
                )
            return False, video, audio, conditioning

        with lora_strength(self._adapter_strength(state)):
            hidden_states, audio_hidden_states, conditioning = self._run_pass_input(state, plan)
            reuse = None if plan.cached else False
            hidden_states, audio_hidden_states, reuse = self._blocks(
                state,
                plan,
                hidden_states,
                audio_hidden_states,
                conditioning,
                reuse,
                lo=0,
                hi=self.plan.block_count,
                capture_block=self.plan.stg_start if plan.captures else None,
                captured_states=captured,
            )
            video, audio = self.transformer.finalize(
                hidden_states,
                audio_hidden_states,
                conditioning,
                ref_token_mask=state.ref_token_mask,
            )
        return bool(reuse), video, audio, conditioning

    @torch.no_grad()
    def run_step(self, state):
        """Run all transformer passes and the sampler update for one denoising step."""
        self._open_step(state)
        predictions = {}
        captured = {}
        cfg_plan = state.passes[0]
        with span(f"pass {cfg_plan.name} b{cfg_plan.batch}"):
            reuse, video, audio, cfg_conditioning = self._execute_pass(
                state, cfg_plan, captured=captured
            )
        state.step_reuse = reuse if cfg_plan.cached else False
        if state.stage == 0 and state.step_reuse:
            state.stage1_reused_steps += 1
        logger.debug(
            f"Request {state.request_id} stage {state.stage + 1} step {state.step_index}: "
            f"reuse={state.step_reuse}"
        )
        predictions[cfg_plan.name] = (video, audio)
        stg_plan = stg_pass_after_decision(state.passes, state.step_reuse)
        if stg_plan is not None:
            label = (
                f"pass {stg_plan.name} local b{stg_plan.batch}"
                if stg_plan.start_block > 0
                else f"pass {stg_plan.name} b{stg_plan.batch}"
            )
            with span(label):
                _, stg_video, stg_audio, _ = self._execute_pass(
                    state, stg_plan, captured=captured, cfg_conditioning=cfg_conditioning
                )
            predictions[stg_plan.name] = (stg_video, stg_audio)
        for plan in state.passes[1:]:
            if plan.name == "stg" or (state.step_reuse and plan.name == "modality"):
                continue
            with span(f"pass {plan.name} b{plan.batch}"):
                _, p_video, p_audio, _ = self._execute_pass(state, plan)
            predictions[plan.name] = (p_video, p_audio)
        with span("combine"):
            state.latents, state.audio_latents = combine_guided_step(
                state.latents,
                state.audio_latents,
                predictions,
                state.stage_settings,
                state.text_guidance,
                state.step_index,
                state.timesteps[state.step_index],
                state.scheduler,
                state.audio_scheduler,
                ref_tokens=state.ref_tokens,
                tokens_per_frame=state.video_grid.tokens_per_frame,
                cached_guidance_deltas=state.cached_guidance_deltas,
            )
        end_step(state.lane)
        state.step_index += 1
        if state.step_index >= len(state.timesteps):
            if state.cache is not None:
                state.cache.reset(f"end of stage {state.stage + 1}")
            return True
        return False

    @torch.no_grad()
    def begin_refinement(self, state):
        refined = state.video_grid.refined()
        video_noise = torch.randn(
            (1, refined.tokens, self.geometry.latent_channels),
            generator=state.generator,
            device=self.device,
            dtype=torch.float32,
        )
        audio_noise = torch.randn(
            (1, state.audio_grid.tokens, state.audio_grid.width),
            generator=state.generator,
            device=self.device,
            dtype=torch.float32,
        )
        refined_latents, refined_audio_latents = self.upsample_and_renoise(
            state.request_id,
            state.latents,
            state.audio_latents,
            state.video_grid,
            self.vae,
            self.upsampler,
            video_noise,
            audio_noise,
            refined_ref_tokens=state.refined_ref_tokens,
            image_strength=state.settings.image_strength,
        )
        state.coarse_audio_latents = state.audio_latents
        state.latents = refined_latents
        state.audio_latents = refined_audio_latents
        state.stage = 1
        state.stage_settings = stage2_settings(state.settings)
        state.text_guidance = uses_text_guidance(state.stage_settings)
        self._swap_stage2_prompts(state)
        state.scheduler, state.audio_scheduler, state.timesteps = self.stage_two_schedulers()
        state.step_index = 0
        state.step_reuse = False
        state.cache = None
        state.passes = self._stage_passes(state.stage_settings, None)
        state.video_grid = refined
        state.keyframes_mask = self._keyframes_mask(refined)
        state.rotary_emb = self._rotary(refined, state.audio_grid)
        state.ref_tokens = state.refined_ref_tokens
        state.refined_ref_tokens = None
        state.cached_guidance_deltas.clear()
        state.ref_token_mask = self._ref_token_mask(refined) if state.settings.image_path else None
        logger.debug(
            f"Request {state.request_id} refinement stage prepared: {refined.tokens} video tokens at "
            f"{refined.latent_height}x{refined.latent_width}, {len(state.timesteps)} steps"
        )

    def decode(self, payload):
        return self.decode_media(self.vae, self.audio_vae, self.vocoder, payload)
