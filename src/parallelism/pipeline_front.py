import dataclasses
from typing import Optional
import torch

from src.cache import PromptEmbeddingCache, ResidualCache
from src.logging_utils import get_logger
from src.model.attention_backend import stage_backends
from src.model.lora import lora_strength
from src.model.pipeline import pack_audio_latents, pack_video_latents, stage_one_timesteps
from src.parallelism.plan import stage2_settings, stg_pass_after_decision
from src.parallelism.runtime import ExecutionRuntime, ExecutionState
from src.profiling import end_step

logger = get_logger(__name__)


@dataclasses.dataclass
class FrontLane(ExecutionState):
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
    conditioning_sent: set


class FrontHalf(ExecutionRuntime):
    """The pipeline components on the first GPU: text encoding, conditioning, and leading blocks."""
    def __init__(
        self,
        model_config,
        engine_config,
        transformer,
        tokenizer,
        text_encoder,
        connectors,
        duration_head,
        device,
        dtype,
        split,
        lora_installed,
    ):
        super().__init__(
            model_config,
            engine_config,
            transformer,
            device,
            dtype,
            split,
            lora_installed,
            duration_head=duration_head,
        )
        self.tokenizer = tokenizer
        self.text_encoder = text_encoder
        self.connectors = connectors
        self.prompt_cache = PromptEmbeddingCache()

    @torch.no_grad()
    def prepare(self, request_id, lane_index, settings):
        """Validate a request, build its coarse-stage state, and draw the noise it starts from."""
        self._validate_prompt_settings(settings)
        device = self.device
        generator = torch.Generator(device=device).manual_seed(settings.seed)
        prompts = self.prepare_prompts(
            settings,
            tokenizer=self.tokenizer,
            text_encoder=self.text_encoder,
            connectors=self.connectors,
            prompt_cache=self.prompt_cache,
        )
        settings = dataclasses.replace(settings, duration_seconds=prompts.duration_seconds)
        video_grid = self.geometry.video_grid(settings)
        audio_grid = self.geometry.audio_grid(video_grid.num_frames)
        logger.debug(
            f"Request {request_id}: {video_grid.num_frames} frames -> "
            f"latent ({video_grid.latent_frames}, {video_grid.latent_height}, {video_grid.latent_width}), "
            f"{video_grid.tokens} video tokens, {audio_grid.tokens} audio tokens"
        )
        patch_size = self.geometry.transformer_patch_size
        patch_size_t = self.geometry.transformer_patch_size_t
        shape = (
            1,
            self.geometry.latent_channels,
            video_grid.latent_frames,
            video_grid.latent_height,
            video_grid.latent_width,
        )
        ref_mask = None
        noise = torch.randn(shape, generator=generator, device=device, dtype=torch.float32)
        latents = pack_video_latents(noise, patch_size, patch_size_t)
        if settings.image_path:
            ref_mask = torch.zeros((1, video_grid.tokens), device=device, dtype=torch.float32)
            ref_mask[:, : video_grid.tokens_per_frame] = settings.image_strength
        audio_shape = (1, self.geometry.audio_latent_channels, audio_grid.frames, audio_grid.mel_bins)
        audio_latents = pack_audio_latents(
            torch.randn(audio_shape, generator=generator, device=device, dtype=torch.float32)
        )
        cache = None
        if self.plan.cache_start > 0:
            cache = ResidualCache(
                total_blocks=self.plan.block_count,
                replay_start=self.plan.cache_start,
                replay_end=self.plan.split_index,
                settings=self.engine_config.cache,
                lane_index=lane_index,
                decision_pass="cfg",
            )
        return FrontLane(
            request_id=request_id,
            lane=lane_index,
            settings=settings,
            stage=0,
            stage_settings=settings,
            passes=self._stage_passes(settings, cache),
            queue=[],
            step_reuse=False,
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
            timesteps=stage_one_timesteps(self.model_config.scheduler, settings, device),
            step_index=0,
            keyframes_mask=self._keyframes_mask(video_grid),
            rotary_emb=self._rotary(video_grid, audio_grid),
            cache=cache,
            ref_mask=ref_mask,
            conditioning_sent=set(),
            video_grid=video_grid,
            audio_grid=audio_grid,
        )

    def adopt_reference_tokens(self, lane, tokens):
        """Blend the reference frame's tokens into the request's leading frame."""
        expected = (lane.video_grid.tokens_per_frame, self.geometry.latent_channels)
        if tuple(tokens.shape) != expected:
            raise RuntimeError(
                f"Request {lane.request_id} received reference tokens of shape {tuple(tokens.shape)} "
                f"but its grid needs {expected}."
            )
        tokens = tokens.to(device=self.device, dtype=torch.float32)
        strength = lane.settings.image_strength
        lane.latents[:, : expected[0]] = (
            strength * tokens.unsqueeze(0) + (1 - strength) * lane.latents[:, : expected[0]]
        )

    def state_payload(self, lane):
        """The latents the second GPU needs to start or resume a stage."""
        return (lane.latents, lane.audio_latents)

    def begin_step(self, lane):
        self._open_step(lane)
        lane.queue = [plan for plan in lane.passes if plan.needs_front]

    @torch.no_grad()
    def execute_pass(self, lane, plan):
        """Build one pass's model input, run this GPU's blocks, and return what to send."""
        timestep = lane.timesteps[lane.step_index]
        batch = plan.batch
        if plan.name == "cfg":
            prompt_embeds = lane.prompt_embeds
            audio_prompt_embeds = lane.audio_prompt_embeds
            attention_mask = lane.attention_mask
        else:
            prompt_embeds = lane.pos_prompt_embeds
            audio_prompt_embeds = lane.pos_audio_prompt_embeds
            attention_mask = lane.pos_attention_mask
        latent_model_input = torch.cat([lane.latents] * batch).to(self.dtype)
        audio_model_input = torch.cat([lane.audio_latents] * batch).to(self.dtype)
        timestep = timestep.expand(batch)
        if lane.ref_mask is not None:
            step_ref_mask = lane.ref_mask.repeat((batch,) + (1,) * (lane.ref_mask.ndim - 1))
            video_timestep = timestep.unsqueeze(-1) * (1 - step_ref_mask)
        else:
            video_timestep = timestep
        with lora_strength(self._adapter_strength(lane)), stage_backends(self._backend_stage(lane)):
            hidden_states, audio_hidden_states, conditioning = self.transformer.run_input(
                latent_model_input,
                audio_model_input,
                timestep=video_timestep,
                audio_timestep=timestep,
                sigma=timestep,
                encoder_hidden_states=prompt_embeds,
                audio_encoder_hidden_states=audio_prompt_embeds,
                encoder_attention_mask=attention_mask,
                audio_encoder_attention_mask=attention_mask,
                video_keyframes_mask=lane.keyframes_mask,
                use_cross_timestep=True,
                prompts_projected=True,
            )
            reuse = None if plan.cached else False
            hidden_states, audio_hidden_states, reuse = self._blocks(
                lane,
                plan,
                hidden_states,
                audio_hidden_states,
                conditioning,
                reuse,
                lo=0,
                hi=self.plan.split_index,
            )
        payload = (hidden_states, audio_hidden_states) + conditioning.step_tensors(self.device, self.dtype)
        constant = conditioning.stage_tensors(self.device, self.dtype)
        if not plan.cached:
            return False, -1, payload, constant
        reuse = bool(reuse)
        epoch = lane.cache.residual_step(plan.name) if reuse else -1
        return reuse, epoch, payload, constant

    def finish_pass(self, lane, plan, reuse):
        self._pop_plan(lane, plan)
        if plan.cached:
            lane.step_reuse = reuse
        if plan.name == "cfg":
            follow = stg_pass_after_decision(lane.passes, self.plan, reuse)
            if follow is not None and follow.needs_front:
                lane.queue.insert(0, follow)

    @torch.no_grad()
    def adopt_step_latents(self, lane, video, audio):
        """Take a step's latents from the second GPU, or report that the stage just ended."""
        self._adopt_latents(lane, video, audio, "step")
        end_step(lane.lane)
        lane.step_index += 1
        if lane.step_index >= len(lane.timesteps):
            if lane.cache is not None:
                lane.cache.reset("end of stage 1")
            return True
        self.begin_step(lane)
        return False

    @torch.no_grad()
    def transition(self, lane):
        """Turn a finished coarse stage into the refinement stage."""
        end_step(lane.lane)
        if lane.cache is not None:
            lane.cache.reset("end of stage 1")
        settings = lane.settings
        stage_settings = stage2_settings(settings)
        refined = lane.video_grid.refined()
        lane.stage = 1
        lane.stage_settings = stage_settings
        lane.prompt_embeds = lane.pos_prompt_embeds = lane.stage2_prompt_embeds
        lane.audio_prompt_embeds = lane.pos_audio_prompt_embeds = lane.stage2_audio_prompt_embeds
        lane.attention_mask = lane.pos_attention_mask = lane.stage2_attention_mask
        lane.stage2_prompt_embeds = None
        lane.stage2_audio_prompt_embeds = None
        lane.stage2_attention_mask = None
        lane.passes = self._stage_passes(stage_settings, None)
        lane.queue = []
        lane.step_reuse = False
        lane.timesteps = self._stage2_timesteps
        lane.step_index = 0
        lane.cache = None
        lane.conditioning_sent = set()
        lane.latents = None
        lane.audio_latents = None
        lane.video_grid = refined
        lane.keyframes_mask = self._keyframes_mask(refined)
        lane.rotary_emb = self._rotary(refined, lane.audio_grid)
        if settings.image_path:
            lane.ref_mask = torch.zeros((1, refined.tokens), device=self.device, dtype=torch.float32)
            lane.ref_mask[:, : refined.tokens_per_frame] = settings.image_strength
        else:
            lane.ref_mask = None

    @torch.no_grad()
    def adopt_refined_state(self, lane, video, audio):
        """Take the refinement stage's starting latents from the second GPU."""
        self._adopt_latents(lane, video, audio, "refinement")
        self.begin_step(lane)
