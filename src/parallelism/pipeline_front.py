import dataclasses
from typing import Optional
import torch

from src.cache import CACHE_EXHAUSTED_EPOCH, PromptEmbeddingCache, ResidualCache
from src.logging_utils import get_logger
from src.model.lora import lora_strength
from src.model.pipeline import stage_one_timesteps
from src.parallelism.plan import stage2_settings
from src.parallelism.runtime import ExecutionRuntime, ExecutionState
from src.profiling import end_step

logger = get_logger(__name__)


@dataclasses.dataclass
class FrontLane(ExecutionState):
    queue: list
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
    positive_prompt_cache_hit: bool = False
    negative_prompt_cache_hit: bool = False
    stage1_reused_steps: int = 0
    stage1_total_steps: int = 0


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
        vae,
        audio_vae,
        vocoder,
        *,
        text_encoder_stager=None,
    ):
        super().__init__(
            model_config,
            engine_config,
            transformer,
            device,
            dtype,
            split,
            duration_head=duration_head,
        )
        self.tokenizer = tokenizer
        self.text_encoder = text_encoder
        self.text_encoder_stager = text_encoder_stager
        self.connectors = connectors
        self.vae = vae
        self.audio_vae = audio_vae
        self.vocoder = vocoder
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
        latents, audio_latents = self._pack_initial_noise(video_grid, audio_grid, generator)
        ref_token_mask = self._ref_token_mask(video_grid) if settings.image_path else None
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
        timesteps = stage_one_timesteps(self.model_config.scheduler, settings, device)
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
            timesteps=timesteps,
            step_index=0,
            keyframes_mask=self._keyframes_mask(video_grid),
            rotary_emb=self._rotary(video_grid, audio_grid),
            cache=cache,
            ref_token_mask=ref_token_mask,
            conditioning_sent=set(),
            video_grid=video_grid,
            audio_grid=audio_grid,
            positive_prompt_cache_hit=prompts.positive_cache_hit,
            negative_prompt_cache_hit=prompts.negative_cache_hit,
            stage1_total_steps=len(timesteps),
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
        self._blend_reference_tokens(
            lane.latents, tokens.unsqueeze(0), expected[0], lane.settings.image_strength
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
        with lora_strength(self._adapter_strength(lane)):
            hidden_states, audio_hidden_states, conditioning = self._run_pass_input(lane, plan)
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
        epoch = (
            lane.cache.residual_step(plan.name)
            if reuse
            else (CACHE_EXHAUSTED_EPOCH if lane.cache.is_exhausted else -1)
        )
        return reuse, epoch, payload, constant

    def finish_pass(self, lane, plan, reuse):
        self._pop_plan(lane, plan)
        if plan.cached:
            lane.step_reuse = reuse
            if lane.stage == 0 and reuse:
                lane.stage1_reused_steps += 1
        if plan.name == "cfg" and lane.step_reuse:
            lane.queue.clear()

    @torch.no_grad()
    def adopt_step_latents(self, lane, video, audio):
        """Take a step's latents from the second GPU and advance to the next step."""
        self._adopt_latents(lane, video, audio, "step")
        end_step(lane.lane)
        lane.step_index += 1
        if lane.step_index >= len(lane.timesteps):
            raise RuntimeError(
                f"Request {lane.request_id} received unexpected terminal latents for stage "
                f"{lane.stage + 1} step {lane.step_index - 1}."
            )
        self.begin_step(lane)

    @torch.no_grad()
    def transition(self, lane):
        """Turn a finished coarse stage into the refinement stage."""
        if lane.cache is not None:
            lane.cache.reset(f"end of stage {lane.stage + 1}")
        settings = lane.settings
        stage_settings = stage2_settings(settings)
        refined = lane.video_grid.refined()
        lane.stage = 1
        lane.stage_settings = stage_settings
        self._swap_stage2_prompts(lane)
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
        lane.ref_token_mask = self._ref_token_mask(refined) if settings.image_path else None

    @torch.no_grad()
    def adopt_refined_state(self, lane, video, audio):
        """Take the refinement stage's starting latents from the second GPU."""
        self._adopt_latents(lane, video, audio, "refinement")
        end_step(lane.lane)
        self.begin_step(lane)

    def decode_video(self, payload):
        return self.decode_video_latents(self.vae, payload)

    def decode_audio(self, payload):
        return self.decode_audio_latents(self.audio_vae, self.vocoder, payload)
