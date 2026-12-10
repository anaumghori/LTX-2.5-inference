import contextlib
import dataclasses
import threading
from typing import Optional
import torch

from src.cache import PositivePromptEntry, ResidualCache, cache_for_pass
from src.config import PRECISION_FP8, PRECISION_NVFP4_SVDQUANT, GenerationSettings
from src.logging_utils import get_logger
from src.model.common import DiagonalGaussian
from src.model.lora import lora_strength
from src.model.pipeline import (
    LatentGeometry,
    denormalize_audio_latents,
    denormalize_video_latents,
    normalize_video_latents,
    pack_audio_latents,
    pack_video_latents,
    preprocess_reference_image,
    renoise_packed_latents,
    stage_two_schedule,
    unpack_audio_latents,
    unpack_video_latents,
)
from src.model.scheduler import FlowMatchEulerScheduler
from src.model.transformer import PassConditioning
from src.parallelism.plan import has_guidance_passes, stage2_settings, step_passes, uses_text_guidance
from src.profiling import begin_step, span

logger = get_logger(__name__)

_cudnn_deterministic_lock = threading.Lock()


@dataclasses.dataclass
class ExecutionState:
    request_id: int
    lane: int
    settings: GenerationSettings
    stage: int
    stage_settings: GenerationSettings
    passes: tuple
    step_reuse: bool
    latents: Optional[torch.Tensor]
    audio_latents: Optional[torch.Tensor]
    timesteps: torch.Tensor
    step_index: int
    cache: Optional[ResidualCache]
    rotary_emb: object
    ref_token_mask: Optional[torch.Tensor]
    video_grid: object
    audio_grid: object


@dataclasses.dataclass
class DecodePayload:
    latents: torch.Tensor
    audio_latents: torch.Tensor
    video_grid: object
    audio_grid: object
    seed: int


@dataclasses.dataclass
class PreparedPrompts:
    stage1_video: torch.Tensor
    stage1_audio: torch.Tensor
    stage1_mask: Optional[torch.Tensor]
    pos_video: torch.Tensor
    pos_audio: torch.Tensor
    pos_mask: Optional[torch.Tensor]
    stage2_video: Optional[torch.Tensor]
    stage2_audio: Optional[torch.Tensor]
    stage2_mask: Optional[torch.Tensor]
    duration_seconds: float
    positive_cache_hit: bool = False
    negative_cache_hit: bool = False


class ExecutionRuntime:
    def __init__(
        self,
        model_config,
        engine_config,
        transformer,
        device,
        dtype,
        plan,
        duration_head=None,
    ):
        self.model_config = model_config
        self.engine_config = engine_config
        self.transformer = transformer
        self.device = device
        self.dtype = dtype
        self.plan = plan
        self.duration_head = duration_head
        self.geometry = LatentGeometry.from_configs(model_config, engine_config)
        self._stage2_scheduler_config, self._stage2_sigmas, self._stage2_timesteps = (
            stage_two_schedule(model_config.scheduler, engine_config.stage2_sigmas, device)
        )

    def stage_two_schedulers(self):
        return (
            FlowMatchEulerScheduler.from_schedule(
                self._stage2_scheduler_config, self._stage2_sigmas, self._stage2_timesteps
            ),
            FlowMatchEulerScheduler.from_schedule(
                self._stage2_scheduler_config, self._stage2_sigmas, self._stage2_timesteps
            ),
            self._stage2_timesteps,
        )

    @torch.no_grad()
    def warmup_compiled_blocks(self):
        if self.device.type != "cuda" or not self.engine_config.compile_blocks:
            return
        config = self.transformer.config
        settings = self.engine_config.generation
        video_dim = config.num_attention_heads * config.attention_head_dim
        audio_dim = config.audio_num_attention_heads * config.audio_attention_head_dim
        video_mod = 9 if config.cross_attn_mod else 6
        audio_mod = 9 if config.audio_cross_attn_mod else 6
        has_prompt_mod = (
            (config.cross_attn_mod or config.audio_cross_attn_mod) and config.use_prompt_adaln_single
        )
        lo = self.transformer.block_range.start
        hi = self.transformer.block_range.stop
        num_frames = self.geometry.resolve_frames(self.engine_config.min_seconds)
        base_video_grid = self.geometry.video_grid_for(num_frames, settings.height, settings.width)
        audio_grid = self.geometry.audio_grid(num_frames)
        prompt_tokens = settings.max_sequence_length

        for stage in (0, 1):
            video_grid = base_video_grid.refined() if stage == 1 else base_video_grid
            rotary_emb = self._rotary(video_grid, audio_grid)
            s_settings = stage2_settings(settings) if stage == 1 else settings
            has_stg, has_modality = has_guidance_passes(s_settings)
            pass_specs = [("cfg", 2 if uses_text_guidance(s_settings) else 1, False, (), lo)]
            if has_modality:
                pass_specs.append(("modality", 1, True, (), lo))
            if has_stg and s_settings.stg_blocks:
                stg_start = min(s_settings.stg_blocks)
                if hi > stg_start:
                    pass_specs.append(("stg", 1, False, tuple(s_settings.stg_blocks), max(lo, stg_start)))
            lora_ctx = lora_strength(s_settings.stage2_lora_strength) if stage == 1 else lora_strength(0.0)
            with lora_ctx:
                for has_ref_frame in (False, True):
                    temb_len = 2 if has_ref_frame else 1
                    ref_token_mask = self._ref_token_mask(video_grid) if has_ref_frame else None
                    for pass_name, batch_size, isolate_modalities, perturb_blocks, pass_lo in pass_specs:
                        logger.debug(
                            f"Warming compiled blocks for stage {stage + 1} pass {pass_name!r} "
                            f"(batch={batch_size}, ref_frame={has_ref_frame}, blocks={pass_lo}..{hi})"
                        )
                        hidden_states = torch.zeros(
                            (batch_size, video_grid.tokens, video_dim),
                            device=self.device,
                            dtype=self.dtype,
                        )
                        audio_hidden_states = torch.zeros(
                            (batch_size, audio_grid.tokens, audio_dim),
                            device=self.device,
                            dtype=self.dtype,
                        )
                        conditioning = PassConditioning(
                            temb=torch.zeros(
                                (batch_size, temb_len, video_mod * video_dim),
                                device=self.device,
                                dtype=self.dtype,
                            ),
                            temb_audio=torch.zeros(
                                (batch_size, 1, audio_mod * audio_dim),
                                device=self.device,
                                dtype=self.dtype,
                            ),
                            embedded_timestep=torch.zeros(
                                (batch_size, temb_len, video_dim),
                                device=self.device,
                                dtype=self.dtype,
                            ),
                            audio_embedded_timestep=torch.zeros(
                                (batch_size, 1, audio_dim),
                                device=self.device,
                                dtype=self.dtype,
                            ),
                            temb_prompt=(
                                torch.zeros((batch_size, 1, 2 * video_dim), device=self.device, dtype=self.dtype)
                                if has_prompt_mod
                                else None
                            ),
                            temb_prompt_audio=(
                                torch.zeros((batch_size, 1, 2 * audio_dim), device=self.device, dtype=self.dtype)
                                if has_prompt_mod
                                else None
                            ),
                            temb_ca_scale_shift=torch.zeros(
                                (batch_size, 1, 4 * video_dim), device=self.device, dtype=self.dtype
                            ),
                            temb_ca_audio_scale_shift=torch.zeros(
                                (batch_size, 1, 4 * audio_dim), device=self.device, dtype=self.dtype
                            ),
                            temb_ca_gate=torch.zeros(
                                (batch_size, 1, video_dim), device=self.device, dtype=self.dtype
                            ),
                            temb_ca_audio_gate=torch.zeros(
                                (batch_size, 1, audio_dim), device=self.device, dtype=self.dtype
                            ),
                            encoder_hidden_states=torch.zeros(
                                (batch_size, prompt_tokens, config.cross_attention_dim),
                                device=self.device,
                                dtype=self.dtype,
                            ),
                            audio_encoder_hidden_states=torch.zeros(
                                (batch_size, prompt_tokens, config.audio_cross_attention_dim),
                                device=self.device,
                                dtype=self.dtype,
                            ),
                            encoder_attention_mask=None,
                            audio_encoder_attention_mask=None,
                        )
                        self.transformer.run_blocks(
                            hidden_states,
                            audio_hidden_states,
                            lo=pass_lo,
                            hi=hi,
                            conditioning=conditioning,
                            rotary_emb=rotary_emb,
                            pass_name=pass_name,
                            step_index=0,
                            stage=stage,
                            perturb_blocks=perturb_blocks,
                            isolate_modalities=isolate_modalities,
                            ref_token_mask=ref_token_mask,
                        )

    def _check_crop_size(self, settings):
        divisor = self.geometry.vae_spatial_compression
        if settings.height % divisor != 0 or settings.width % divisor != 0:
            raise ValueError(
                f"`height` and `width` have to be divisible by {divisor} but are "
                f"{settings.height} and {settings.width}."
            )

    def _check_patch_size(self, settings):
        if settings.image_path and (
            self.geometry.transformer_patch_size != 1 or self.geometry.transformer_patch_size_t != 1
        ):
            raise ValueError(
                "Image conditioning pins frame 0 in packed token space, which needs unpatched latents, "
                f"but the transformer patch sizes are ({self.geometry.transformer_patch_size}, "
                f"{self.geometry.transformer_patch_size_t})."
            )

    def _validate_prompt_settings(self, settings):
        self._check_crop_size(settings)
        if not 0.0 <= settings.image_strength <= 1.0:
            raise ValueError(f"`image_strength` must be in [0, 1], got {settings.image_strength}.")
        if not isinstance(settings.prompt, str) or not settings.prompt.strip():
            raise ValueError("`prompt` must be a single non-empty string.")
        if not isinstance(settings.negative_prompt, str):
            raise ValueError("`negative_prompt` must be a single string, not a list.")
        # Quantized weights fold or calibrate against the startup stage-2 LoRA strength.
        if self.engine_config.resolved_precision in (PRECISION_FP8, PRECISION_NVFP4_SVDQUANT):
            expected_strength = self.engine_config.generation.stage2_lora_strength
            if abs(settings.stage2_lora_strength - expected_strength) > 1e-6:
                raise ValueError(
                    f"`stage2_lora_strength` ({settings.stage2_lora_strength}) must match configured "
                    f"startup value ({expected_strength}) under {self.engine_config.resolved_precision}."
                )
        self._check_patch_size(settings)

    def _adapter_strength(self, state):
        return 0.0 if state.stage == 0 else state.stage_settings.stage2_lora_strength

    def _rotary(self, video_grid, audio_grid):
        """Build the rotary tables a token grid needs; they depend on position only, so once per stage is enough."""
        video_coords = self.transformer.rope.prepare_video_coords(
            1,
            video_grid.latent_frames,
            video_grid.latent_height,
            video_grid.latent_width,
            self.device,
            fps=self.geometry.frame_rate,
        )
        audio_coords = self.transformer.audio_rope.prepare_audio_coords(
            1, audio_grid.frames, self.device
        )
        return self.transformer.prepare_rotary_embeddings(
            video_coords, audio_coords, self.device, self.device
        )

    def _keyframes_mask(self, video_grid):
        mask = torch.zeros((1, video_grid.tokens, 1), device=self.device, dtype=torch.float32)
        mask[:, : video_grid.tokens_per_frame] = 1.0
        return mask

    def next_plan(self, state):
        """The next pass this GPU has to run, or None when it has no more work in the step."""
        return state.queue[0] if state.queue else None

    def _stage_passes(self, settings, cache):
        """The passes one step runs, with caching turned off for a stage that has no cache."""
        return tuple(
            dataclasses.replace(plan, cached=plan.cached and cache is not None)
            for plan in step_passes(settings, self.plan)
        )

    def _open_step(self, state):
        """Start a step: tell the cache which step this is, clear the reuse decision, mark the step."""
        if state.cache is not None:
            state.cache.begin_step(state.step_index)
        state.step_reuse = False
        begin_step(state.lane, state.request_id, state.stage, state.step_index)

    def _pop_plan(self, state, plan):
        """Remove the pass the queue is waiting for, refusing any other pass."""
        if not state.queue or state.queue[0] is not plan:
            raise RuntimeError(f"Request {state.request_id} finished pass {plan.name!r} out of order.")
        state.queue.pop(0)

    def _adopt_latents(self, state, video, audio, what):
        """Take the latents a stage starts from, checking they match that stage's grid."""
        expected_audio = (1, state.audio_grid.tokens, state.audio_grid.width)
        expected_video = (1, state.video_grid.tokens, self.geometry.latent_channels)
        if tuple(video.shape) != expected_video:
            raise RuntimeError(
                f"Request {state.request_id} received {what} latents of shape "
                f"{tuple(video.shape)} but its grid needs {expected_video}."
            )
        if tuple(audio.shape) != expected_audio:
            raise RuntimeError(
                f"Request {state.request_id} received {what} audio latents of shape "
                f"{tuple(audio.shape)} but its grid needs {expected_audio}."
            )
        state.latents = video.to(device=self.device, dtype=torch.float32)
        state.audio_latents = audio.to(device=self.device, dtype=torch.float32)

    def _ref_token_mask(self, video_grid):
        mask = torch.zeros((1, video_grid.tokens, 1), device=self.device, dtype=torch.bool)
        mask[:, : video_grid.tokens_per_frame, :] = True
        return mask

    @staticmethod
    def _video_timestep(timestep, image_strength, has_ref_frame):
        if not has_ref_frame:
            return timestep
        return torch.stack((timestep * (1 - image_strength), timestep), dim=-1)

    def _pack_initial_noise(self, video_grid, audio_grid, generator):
        patch_size = self.geometry.transformer_patch_size
        patch_size_t = self.geometry.transformer_patch_size_t
        video_shape = (
            1,
            self.geometry.latent_channels,
            video_grid.latent_frames,
            video_grid.latent_height,
            video_grid.latent_width,
        )
        latents = pack_video_latents(
            torch.randn(video_shape, generator=generator, device=self.device, dtype=torch.float32),
            patch_size,
            patch_size_t,
        )
        audio_shape = (1, self.geometry.audio_latent_channels, audio_grid.frames, audio_grid.mel_bins)
        audio_latents = pack_audio_latents(
            torch.randn(audio_shape, generator=generator, device=self.device, dtype=torch.float32)
        )
        return latents, audio_latents

    @staticmethod
    def _blend_reference_tokens(latents, tokens, tokens_per_frame, image_strength):
        latents[:, :tokens_per_frame] = (
            image_strength * tokens + (1 - image_strength) * latents[:, :tokens_per_frame]
        )

    def _run_pass_input(self, state, plan):
        if plan.name == "cfg":
            prompt_embeds = state.prompt_embeds
            audio_prompt_embeds = state.audio_prompt_embeds
            attention_mask = state.attention_mask
        else:
            prompt_embeds = state.pos_prompt_embeds
            audio_prompt_embeds = state.pos_audio_prompt_embeds
            attention_mask = state.pos_attention_mask
        batch = plan.batch
        timestep = state.timesteps[state.step_index].expand(batch)
        latent_model_input = torch.cat([state.latents] * batch).to(self.dtype)
        audio_model_input = torch.cat([state.audio_latents] * batch).to(self.dtype)
        video_timestep = self._video_timestep(
            timestep, state.stage_settings.image_strength, state.ref_token_mask is not None
        )
        return self.transformer.run_input(
            latent_model_input,
            audio_model_input,
            timestep=video_timestep,
            audio_timestep=timestep,
            sigma=timestep,
            encoder_hidden_states=prompt_embeds,
            audio_encoder_hidden_states=audio_prompt_embeds,
            encoder_attention_mask=attention_mask,
            audio_encoder_attention_mask=attention_mask,
            video_keyframes_mask=state.keyframes_mask,
        )

    @staticmethod
    def _swap_stage2_prompts(state):
        state.prompt_embeds = state.pos_prompt_embeds = state.stage2_prompt_embeds
        state.audio_prompt_embeds = state.pos_audio_prompt_embeds = state.stage2_audio_prompt_embeds
        state.attention_mask = state.pos_attention_mask = state.stage2_attention_mask
        state.stage2_prompt_embeds = None
        state.stage2_audio_prompt_embeds = None
        state.stage2_attention_mask = None

    def decode_payload(self, state):
        return DecodePayload(
            latents=state.latents,
            audio_latents=state.coarse_audio_latents if state.stage == 1 else state.audio_latents,
            video_grid=state.video_grid,
            audio_grid=state.audio_grid,
            seed=state.settings.seed,
        )

    def _blocks(
        self,
        state,
        plan,
        hidden_states,
        audio_hidden_states,
        conditioning,
        reuse,
        *,
        lo,
        hi,
        capture_block=None,
        captured_states=None,
    ):
        """Run the blocks this GPU owns for one pass."""
        return self.transformer.run_blocks(
            hidden_states,
            audio_hidden_states,
            lo=lo,
            hi=hi,
            conditioning=conditioning,
            rotary_emb=state.rotary_emb,
            pass_name=plan.name,
            step_index=state.step_index,
            stage=state.stage,
            cache=cache_for_pass(state.cache, plan.name) if plan.cached else None,
            reuse=reuse,
            capture_block=capture_block,
            captured_states=captured_states,
            perturb_blocks=state.stage_settings.stg_blocks if plan.name == "stg" else (),
            isolate_modalities=plan.isolates_modalities,
            ref_token_mask=state.ref_token_mask,
        )

    @torch.no_grad()
    def encode_text(self, tokenizer, text_encoder, prompt, max_sequence_length):
        text_inputs = tokenizer(
            prompt.strip(),
            padding="max_length",
            max_length=max_sequence_length,
            truncation=True,
            add_special_tokens=True,
            return_tensors="pt",
        )
        input_ids = text_inputs.input_ids.to(self.device)
        attention_mask = text_inputs.attention_mask.to(self.device)
        encoder_outputs = text_encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
        )
        hidden_states = torch.stack(encoder_outputs.hidden_states, dim=-1)
        prompt_embeds = hidden_states.flatten(2, 3).to(dtype=self.dtype)
        logger.debug(f"Prompt embeds shape: {tuple(prompt_embeds.shape)}")
        return prompt_embeds, attention_mask

    @torch.no_grad()
    def predict_duration(self, video_tokens, audio_tokens):
        """Predict a request's duration from its projected prompts using the resident duration head."""
        if self.duration_head is None:
            raise RuntimeError("Duration head is not loaded on this device.")
        return float(self.duration_head(video_tokens[:1], audio_tokens[:1]).item())

    @torch.no_grad()
    def prepare_prompts(
        self,
        settings,
        *,
        tokenizer,
        text_encoder,
        connectors,
        prompt_cache,
        text_encoder_stager=None,
    ):
        """Encode and project the stage-1 and stage-2 prompts, using host staging if provided."""
        text_guidance = uses_text_guidance(settings)
        s2_strength = settings.stage2_lora_strength
        pos_cached = prompt_cache.get_positive(
            settings.prompt, settings.max_sequence_length, s2_strength, self.device
        )
        neg_cached = (
            prompt_cache.get_negative(settings.negative_prompt, settings.max_sequence_length, self.device)
            if text_guidance
            else None
        )
        need_pos_encode = pos_cached is None
        need_neg_encode = text_guidance and neg_cached is None
        raw_pos_embeds = raw_pos_mask = None
        raw_neg_embeds = raw_neg_mask = None
        if need_pos_encode or need_neg_encode:
            scope = text_encoder_stager.on_device() if text_encoder_stager is not None else contextlib.nullcontext()
            with scope:
                if need_pos_encode:
                    raw_pos_embeds, raw_pos_mask = self.encode_text(
                        tokenizer, text_encoder, settings.prompt, settings.max_sequence_length
                    )
                if need_neg_encode:
                    raw_neg_embeds, raw_neg_mask = self.encode_text(
                        tokenizer, text_encoder, settings.negative_prompt, settings.max_sequence_length
                    )
        if pos_cached is not None:
            pos_video = pos_cached.stage1_video
            pos_audio = pos_cached.stage1_audio
            pos_mask = pos_cached.stage1_mask
            s2_video = pos_cached.stage2_video
            s2_audio = pos_cached.stage2_audio
            s2_mask = pos_cached.stage2_mask
        else:
            with lora_strength(0.0):
                pos_video, pos_audio, pos_mask = connectors(
                    raw_pos_embeds, raw_pos_mask, padding_side="left"
                )
            with lora_strength(settings.stage2_lora_strength):
                s2_video, s2_audio, s2_mask = connectors(
                    raw_pos_embeds, raw_pos_mask, padding_side="left"
                )
            del raw_pos_embeds, raw_pos_mask
            prompt_cache.put_positive(
                settings.prompt,
                settings.max_sequence_length,
                s2_strength,
                PositivePromptEntry(
                    stage1_video=pos_video,
                    stage1_audio=pos_audio,
                    stage1_mask=pos_mask,
                    stage2_video=s2_video,
                    stage2_audio=s2_audio,
                    stage2_mask=s2_mask,
                ),
            )
        if text_guidance:
            if neg_cached is not None:
                neg_video, neg_audio, neg_mask = neg_cached
            else:
                with lora_strength(0.0):
                    neg_video, neg_audio, neg_mask = connectors(
                        raw_neg_embeds, raw_neg_mask, padding_side="left"
                    )
                del raw_neg_embeds, raw_neg_mask
                prompt_cache.put_negative(
                    settings.negative_prompt, settings.max_sequence_length, neg_video, neg_audio, neg_mask
                )
            video_prompt = torch.cat([neg_video, pos_video], dim=0)
            audio_prompt = torch.cat([neg_audio, pos_audio], dim=0)
            connector_mask = (
                None if (neg_mask is None and pos_mask is None) else torch.cat([neg_mask, pos_mask], dim=0)
            )
        else:
            video_prompt, audio_prompt, connector_mask = pos_video, pos_audio, pos_mask
        requested = settings.duration_seconds
        if requested is None:
            requested = self.predict_duration(pos_video, pos_audio)
            logger.debug(f"Predicted duration {requested:.2f}s")
        try:
            requested = float(requested)
        except (TypeError, ValueError) as error:
            raise ValueError(f"duration must be a real number of seconds, got {requested!r}.") from error
        if requested < self.geometry.min_seconds or requested > self.geometry.max_seconds:
            clamped = min(max(requested, self.geometry.min_seconds), self.geometry.max_seconds)
            logger.warning(
                f"Duration {requested:.2f}s outside "
                f"[{self.geometry.min_seconds:.2f}s, {self.geometry.max_seconds:.2f}s], "
                f"using {clamped:.2f}s"
            )
            requested = clamped
        with lora_strength(0.0):
            video_prompt, audio_prompt = self.transformer.project_prompts(video_prompt, audio_prompt)
        if text_guidance:
            pos_video = video_prompt[1:].clone()
            pos_audio = audio_prompt[1:].clone()
        else:
            pos_video = video_prompt
            pos_audio = audio_prompt
        with lora_strength(settings.stage2_lora_strength):
            s2_video, s2_audio = self.transformer.project_prompts(s2_video, s2_audio)
        return PreparedPrompts(
            stage1_video=video_prompt,
            stage1_audio=audio_prompt,
            stage1_mask=connector_mask,
            pos_video=pos_video,
            pos_audio=pos_audio,
            pos_mask=pos_mask,
            stage2_video=s2_video,
            stage2_audio=s2_audio,
            stage2_mask=s2_mask,
            duration_seconds=requested,
            positive_cache_hit=(pos_cached is not None),
            negative_cache_hit=(neg_cached is not None),
        )

    @torch.no_grad()
    def encode_reference_tokens(self, vae, image_path, height, width):
        """Encode the reference image once for stage 1 and stage 2."""
        if vae.encoder is None:
            raise RuntimeError("VideoVAE encoder is not loaded on this device.")
        with span("encode reference image"):
            patch_size = self.geometry.transformer_patch_size
            patch_size_t = self.geometry.transformer_patch_size_t
            enc_dtype = next(vae.encoder.parameters()).dtype

            def encode_size(target_h, target_w):
                pixel_tensor = preprocess_reference_image(image_path, target_h, target_w, self.device, enc_dtype)
                with _cudnn_deterministic_lock:
                    encoded = vae.encode(pixel_tensor)
                del pixel_tensor
                latents = DiagonalGaussian(encoded.float()).mode()
                del encoded
                normalized = normalize_video_latents(
                    latents, vae.latents_mean, vae.latents_std, vae.config.scaling_factor
                )
                del latents
                return pack_video_latents(normalized[:, :, :1], patch_size, patch_size_t).squeeze(0)

            return encode_size(height, width), encode_size(height * 2, width * 2)

    @torch.no_grad()
    def upsample_and_renoise(
        self,
        request_id,
        latents,
        audio_latents,
        coarse_grid,
        vae,
        upsampler,
        video_noise,
        audio_noise,
        *,
        refined_ref_tokens=None,
        image_strength=0.0,
    ):
        patch_size = self.geometry.transformer_patch_size
        patch_size_t = self.geometry.transformer_patch_size_t
        stage1_video = denormalize_video_latents(
            unpack_video_latents(
                latents,
                coarse_grid.latent_frames,
                coarse_grid.latent_height,
                coarse_grid.latent_width,
                patch_size,
                patch_size_t,
            ),
            vae.latents_mean,
            vae.latents_std,
            vae.config.scaling_factor,
        )
        upsampler_dtype = next(upsampler.parameters()).dtype
        with _cudnn_deterministic_lock:
            upsampled = upsampler(stage1_video.to(upsampler_dtype))
        del stage1_video
        refined = coarse_grid.refined()
        stage2_video = normalize_video_latents(
            upsampled,
            vae.latents_mean,
            vae.latents_std,
            vae.config.scaling_factor,
        )
        del upsampled
        refined_latents = pack_video_latents(stage2_video, patch_size, patch_size_t)
        del stage2_video
        if (1, refined.tokens, self.geometry.latent_channels) != tuple(refined_latents.shape):
            raise RuntimeError(
                f"Request {request_id} upsampled to {tuple(refined_latents.shape)} but its refined grid needs "
                f"{(1, refined.tokens, self.geometry.latent_channels)}."
            )
        noise_scale = self.engine_config.stage2_sigmas[0]
        refined_latents = renoise_packed_latents(refined_latents, noise_scale, video_noise)
        if refined_ref_tokens is not None:
            tokens = refined_ref_tokens.to(device=self.device, dtype=torch.float32).unsqueeze(0)
            self._blend_reference_tokens(
                refined_latents, tokens, refined.tokens_per_frame, image_strength
            )
        refined_audio_latents = renoise_packed_latents(audio_latents, noise_scale, audio_noise)
        return refined_latents, refined_audio_latents

    @torch.no_grad()
    def decode_video_latents(self, vae, payload):
        """Decode finished video latents into a GPU video tensor."""
        with span("decode video"):
            final = payload.video_grid
            latents = unpack_video_latents(
                payload.latents,
                final.latent_frames,
                final.latent_height,
                final.latent_width,
                self.geometry.transformer_patch_size,
                self.geometry.transformer_patch_size_t,
            )
            latents = denormalize_video_latents(
                latents, vae.latents_mean, vae.latents_std, vae.config.scaling_factor
            )
            generator = torch.Generator(device=self.device).manual_seed(payload.seed)
            vae_dtype = next(vae.parameters()).dtype
            video = vae.decode(latents.to(vae_dtype), generator=generator)
            del latents
            return video

    @torch.no_grad()
    def decode_audio_latents(self, audio_vae, vocoder, payload):
        """Decode finished audio latents into a GPU audio waveform."""
        with span("decode audio"):
            audio_latents = denormalize_audio_latents(
                payload.audio_latents, audio_vae.latents_mean, audio_vae.latents_std
            )
            audio_latents = unpack_audio_latents(audio_latents, payload.audio_grid.mel_bins)
            generated_mel = audio_vae.decode(
                audio_latents.to(next(audio_vae.parameters()).dtype)
            )
            del audio_latents
            with _cudnn_deterministic_lock:
                previous_cudnn_deterministic = torch.backends.cudnn.deterministic
                previous_cudnn_benchmark = torch.backends.cudnn.benchmark
                if self.device.type == "cuda":
                    torch.backends.cudnn.deterministic = True
                    # Variable audio lengths would otherwise trigger repetitive cuDNN autotuning.
                    torch.backends.cudnn.benchmark = False
                try:
                    audio = vocoder(generated_mel.to(next(vocoder.parameters()).dtype))
                finally:
                    torch.backends.cudnn.deterministic = previous_cudnn_deterministic
                    torch.backends.cudnn.benchmark = previous_cudnn_benchmark
            del generated_mel
            return audio

    @torch.no_grad()
    def decode_media(self, vae, audio_vae, vocoder, payload):
        """Decode finished latents into a video tensor and an audio waveform."""
        return (
            self.decode_video_latents(vae, payload),
            self.decode_audio_latents(audio_vae, vocoder, payload),
        )
