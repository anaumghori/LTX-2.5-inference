from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

PARALLELISM_PIPELINE = "pipeline"
PARALLELISM_DATA = "data"
PARALLELISM_MODES = (PARALLELISM_PIPELINE, PARALLELISM_DATA)

PRECISION_NVFP4_SVDQUANT = "nvfp4_svdquant"
PRECISION_FP8 = "fp8"
PRECISION_BF16 = "bf16"
PRECISION_MODES = (PRECISION_NVFP4_SVDQUANT, PRECISION_FP8, PRECISION_BF16)
RESIDENT_TEXT_ENCODER_MIN_VRAM_GB = 88.0

ENGINE_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = ENGINE_ROOT / "scripts"
DEFAULT_RESULTS_DIR = str(ENGINE_ROOT / "results")
DEFAULT_NVFP4_AUTOTUNE_CACHE = str(SCRIPTS_DIR / "nvfp4_autotune_sm120.json")
DEFAULT_NVFP4_CALIBRATION = str(SCRIPTS_DIR / "nvfp4_calibration.safetensors")


def validate_parallelism_mode(mode):
    if mode not in PARALLELISM_MODES:
        raise ValueError(
            f"parallelism_mode must be one of {PARALLELISM_MODES}, got {mode!r}."
        )
    return mode


def validate_precision_mode(mode):
    if mode not in PRECISION_MODES:
        raise ValueError(
            f"precision must be one of {PRECISION_MODES}, got {mode!r}."
        )
    return mode


@dataclass
class TransformerConfig:
    """Architecture of the transformer that denoises the packed latents."""
    in_channels: int
    out_channels: int
    patch_size: int
    patch_size_t: int
    num_attention_heads: int
    attention_head_dim: int
    cross_attention_dim: int
    vae_scale_factors: tuple
    pos_embed_max_pos: int
    base_height: int
    base_width: int
    gated_attn: bool
    cross_attn_mod: bool
    audio_in_channels: int
    audio_out_channels: int
    audio_patch_size: int
    audio_patch_size_t: int
    audio_num_attention_heads: int
    audio_attention_head_dim: int
    audio_cross_attention_dim: int
    audio_scale_factor: int
    audio_pos_embed_max_pos: int
    audio_sampling_rate: int
    audio_hop_length: int
    audio_gated_attn: bool
    audio_cross_attn_mod: bool
    num_layers: int
    activation_fn: str
    qk_norm: str
    norm_elementwise_affine: bool
    norm_eps: float
    caption_channels: int
    attention_bias: bool
    attention_out_bias: bool
    rope_theta: float
    rope_double_precision: bool
    causal_offset: int
    timestep_scale_multiplier: int
    cross_attn_timestep_scale_multiplier: int
    rope_type: str
    use_prompt_embeddings: bool
    perturbed_attn: bool
    ff_bias: bool
    audio_ff_bias: bool
    use_prompt_adaln_single: bool
    use_keyframes_abs_pos_embedding: bool


@dataclass
class ConnectorConfig:
    """Architecture of the connectors that compress text into conditioning tokens."""
    caption_channels: int
    text_proj_in_factor: int
    video_connector_num_attention_heads: int
    video_connector_attention_head_dim: int
    video_connector_num_layers: int
    video_connector_num_learnable_registers: int
    video_gated_attn: bool
    audio_connector_num_attention_heads: int
    audio_connector_attention_head_dim: int
    audio_connector_num_layers: int
    audio_connector_num_learnable_registers: int
    audio_gated_attn: bool
    connector_rope_base_seq_len: int
    rope_theta: float
    rope_double_precision: bool
    rope_type: str
    per_modality_projections: bool
    video_hidden_dim: int
    audio_hidden_dim: int
    proj_bias: bool


@dataclass
class DurationHeadConfig:
    """Architecture of the head that predicts a duration from the prompt."""
    video_cross_attention_dim: int
    audio_cross_attention_dim: int
    pooler_hidden_dim: int
    num_queries: int
    num_pooler_heads: int
    mlp_hidden_dim: int


@dataclass
class VideoVAEConfig:
    """Architecture of the video VAE that converts between pixels and latents."""
    in_channels: int
    out_channels: int
    latent_channels: int
    block_out_channels: tuple
    down_block_types: tuple
    decoder_block_out_channels: tuple
    layers_per_block: tuple
    decoder_layers_per_block: tuple
    spatio_temporal_scaling: tuple
    decoder_spatio_temporal_scaling: tuple
    decoder_inject_noise: tuple
    downsample_type: tuple
    upsample_type: tuple
    upsample_residual: tuple
    upsample_factor: tuple
    timestep_conditioning: bool
    patch_size: int
    patch_size_t: int
    resnet_norm_eps: float
    scaling_factor: float
    encoder_causal: bool
    decoder_causal: bool
    encoder_spatial_padding_mode: str
    decoder_spatial_padding_mode: str
    spatial_compression_ratio: int
    temporal_compression_ratio: int


@dataclass
class AudioVAEConfig:
    """Architecture of the audio VAE that converts between mel spectrograms and latents."""
    base_channels: int
    output_channels: int
    ch_mult: tuple
    num_res_blocks: int
    attn_resolutions: Optional[list]
    in_channels: int
    resolution: int
    latent_channels: int
    norm_type: str
    causality_axis: str
    dropout: float
    mid_block_add_attention: bool
    sample_rate: int
    mel_hop_length: int
    is_causal: bool
    mel_bins: int
    # Not named by the audio VAE's own config, so the engine supplies them.
    temporal_compression_ratio: int = 4
    mel_compression_ratio: int = 4


@dataclass
class VocoderConfig:
    """Architecture of the vocoder that turns mel spectrograms into a waveform."""
    in_channels: int
    hidden_channels: int
    out_channels: int
    upsample_kernel_sizes: tuple
    upsample_factors: tuple
    resnet_kernel_sizes: tuple
    resnet_dilations: tuple
    act_fn: str
    leaky_relu_negative_slope: float
    antialias: bool
    antialias_ratio: int
    antialias_kernel_size: int
    final_act_fn: Optional[str]
    final_bias: bool
    bwe_in_channels: int
    bwe_hidden_channels: int
    bwe_out_channels: int
    bwe_upsample_kernel_sizes: tuple
    bwe_upsample_factors: tuple
    bwe_resnet_kernel_sizes: tuple
    bwe_resnet_dilations: tuple
    bwe_act_fn: str
    bwe_leaky_relu_negative_slope: float
    bwe_antialias: bool
    bwe_antialias_ratio: int
    bwe_antialias_kernel_size: int
    bwe_final_act_fn: Optional[str]
    bwe_final_bias: bool
    filter_length: int
    hop_length: int
    window_length: int
    num_mel_channels: int
    input_sampling_rate: int
    output_sampling_rate: int


@dataclass
class UpsamplerConfig:
    """Architecture of the latent upsampler used by stage-2 refinement."""
    in_channels: int
    mid_channels: int
    num_blocks_per_stage: int
    dims: int
    spatial_upsample: bool
    temporal_upsample: bool
    rational_spatial_scale: float
    use_rational_resampler: bool


@dataclass
class SchedulerConfig:
    """Sampling settings for the flow-matching scheduler."""
    num_train_timesteps: int
    shift: float
    use_dynamic_shifting: bool
    base_shift: float
    max_shift: float
    base_image_seq_len: int
    max_image_seq_len: int
    shift_terminal: Optional[float]
    use_karras_sigmas: bool
    use_exponential_sigmas: bool
    use_beta_sigmas: bool
    invert_sigmas: bool
    stochastic_sampling: bool
    time_shift_type: str
    # Not named by the scheduler config, so the engine supplies them.
    sigma_min: float = 0.0
    sigma_max: float = 1.0


@dataclass
class ModelConfig:
    """Settings read from the checkpoint's component config files."""
    transformer: TransformerConfig
    connectors: ConnectorConfig
    vae: VideoVAEConfig
    audio_vae: AudioVAEConfig
    vocoder: VocoderConfig
    scheduler: SchedulerConfig
    duration_head: DurationHeadConfig
    upsampler: UpsamplerConfig


@dataclass
class GenerationSettings:
    prompt: str = ""
    negative_prompt: str = (
        "blurry, out of focus, overexposed, underexposed, low contrast, washed out colors, excessive noise, "
        "grainy texture, poor lighting, flickering, motion blur, distorted proportions, unnatural skin tones, "
        "deformed facial features, asymmetrical face, missing facial features, extra limbs, disfigured hands, "
        "wrong hand count, artifacts around text, inconsistent perspective, camera shake, incorrect depth of "
        "field, background too sharp, background clutter, distracting reflections, harsh shadows, inconsistent "
        "lighting direction, color banding, cartoonish rendering, 3D CGI look, unrealistic materials, uncanny "
        "valley effect, incorrect ethnicity, wrong gender, exaggerated expressions, wrong gaze direction, "
        "mismatched lip sync, silent or muted audio, distorted voice, robotic voice, echo, background noise, "
        "off-sync audio, incorrect dialogue, added dialogue, repetitive speech, jittery movement, awkward "
        "pauses, incorrect timing, unnatural transitions, inconsistent framing, tilted camera, flat lighting, "
        "inconsistent tone, cinematic oversaturation, stylized filters, or AI artifacts."
    )
    height: int = 512
    width: int = 768
    duration_seconds: Optional[float] = None
    num_inference_steps: int = 30
    guidance_scale: float = 3.0
    stg_scale: float = 1.0
    modality_scale: float = 3.0
    guidance_rescale: float = 0.7
    audio_guidance_scale: float = 7.0
    audio_stg_scale: float = 1.0
    audio_modality_scale: float = 3.0
    audio_guidance_rescale: float = 0.7
    stg_blocks: list = field(default_factory=lambda: [28])
    seed: int = 0
    stage2_lora_strength: float = 0.5
    image_path: str = ""
    image_strength: float = 0.8
    max_sequence_length: int = 1024
    output_name: str = "ltx25_output.mp4"


@dataclass
class CacheSettings:
    """How the step-level residual cache decides to skip the middle of the block stack."""
    leading_blocks: int = 8
    tail_blocks: int = 8
    drift_budget: float = 0.50
    warmup_steps: int = 8
    max_consecutive_reused_steps: int = 2


@dataclass
class SamplingSettings:
    """The engine's override of the sampling values the checkpoint ships."""
    use_dynamic_shifting: bool = True
    shift_terminal: Optional[float] = 0.1


# The transformer linears that run in fp8 when `EngineConfig.resolved_precision` is "fp8",
# matching all 12 video-stream projections quantized under NVFP4 (main + FP8 fallback)
# so BF16/FP8/NVFP4 benchmarks compare precision formats across the same projection set.
FP8_LAYERS = (
    "attn1.to_q",
    "attn1.to_k",
    "attn1.to_v",
    "attn1.to_out.0",
    "attn2.to_q",
    "attn2.to_out.0",
    "audio_to_video_attn.to_q",
    "audio_to_video_attn.to_out.0",
    "video_to_audio_attn.to_k",
    "video_to_audio_attn.to_v",
    "ff.net.0.proj",
    "ff.net.2",
)

# The transformer linears that run in native NVFP4 + fused rank-32 SVDQuant/LoRA when
# `EngineConfig.resolved_precision` is "nvfp4_svdquant", named relative to a block.
NVFP4_LAYERS = (
    "attn1.to_q",
    "attn1.to_k",
    "attn1.to_v",
    "attn1.to_out.0",
    "attn2.to_q",
    "video_to_audio_attn.to_k",
    "video_to_audio_attn.to_v",
    "ff.net.0.proj",
    "ff.net.2",
)

# Video-stream projections kept in FP8 on middle blocks under NVFP4 due to extreme
# gated-attention sparsity (`attn2.to_out.0`, `audio_to_video_attn.to_out.0`) or
# large cross-modal activation spikes (`audio_to_video_attn.to_q`).
NVFP4_FP8_FALLBACK_LAYERS = (
    "attn2.to_out.0",
    "audio_to_video_attn.to_q",
    "audio_to_video_attn.to_out.0",
)

# First and last transformer blocks kept in FP8 across all 12 video-stream projections
# under NVFP4 to protect initial feature encoding and final latent reconstruction.
NVFP4_FP8_BOUNDARY_BLOCKS = (0, 43, 44, 45, 46, 47)


@dataclass
class EngineConfig:
    """Settings the engine owns: which checkpoint to load and how to run it."""
    repo_id: str = "Lightricks/LTX-2.5-Diffusers"
    repo_revision: str = "4791a1100e0cf97f7ed5c55c12dd71dce13f9dd3"
    # A local checkpoint folder to load instead of downloading `repo_id`, and where the
    # finished videos and waveforms are written. Empty means the downloaded checkpoint and
    # the results folder beside the engine's code.
    checkpoint_dir: str = ""
    results_dir: str = ""
    # Deployment limits, not per-request inputs.
    frame_rate: float = 24.0
    min_seconds: float = 3.0
    max_seconds: float = 20.0
    generation: GenerationSettings = field(default_factory=GenerationSettings)
    cache: CacheSettings = field(default_factory=CacheSettings)
    # The chosen strategy: "data" unless the caller selects "pipeline" explicitly.
    parallelism_mode: str = PARALLELISM_DATA
    # Explicit GPU device indices for the chosen strategy: exactly two for pipeline mode, one or
    # more replicas for data mode. When omitted, pipeline mode uses (front_device, back_device)
    # and data mode uses all visible CUDA devices.
    devices: Optional[tuple] = None
    # The two devices pipeline parallelism splits across; unset means devices 0 and 1.
    front_device: Optional[int] = None
    back_device: Optional[int] = None
    # How many requests a pipeline run holds in flight at once, so one request can cross the split
    # while another is still in the leading blocks; unset means 2. Data parallelism runs one request
    # per replica, so its concurrency is the number of devices and it refuses this.
    lane_count: Optional[int] = None

    lane_memory_multiple: float = 4.0
    queue_capacity: int = 8
    # Whether each owned transformer block runs as a compiled graph. Compiling costs a few
    # minutes on a process's first request and pays back on every later pass, so it is on by
    # default.
    compile_blocks: bool = True
    # Merge adjacent same-input attention projections (`attn1` Q/K/V -> `to_qkv` and
    # `video_to_audio_attn` K/V -> `to_kv`) across all precision paths (`bf16`, `fp8`,
    # `nvfp4_svdquant`). Setting False keeps the projections separate, which calibration
    # uses when capturing per-projection activation statistics.
    fuse_qkv: bool = True
    # The distilled three-step noise schedule the refinement stage runs. The sampler appends
    # the terminal zero itself, so no trailing 0.0 belongs here.
    stage2_sigmas: tuple = (0.909375, 0.725, 0.421875)
    # Linear precision mode: "nvfp4_svdquant" (default), "fp8", or "bf16".
    # Applied at model load, so switching modes requires restarting the engine.
    precision: str = PRECISION_NVFP4_SVDQUANT
    # NVFP4 SVDQuant configuration when `resolved_precision == "nvfp4_svdquant"`.
    nvfp4_svd_rank: int = 32
    nvfp4_backend: Optional[str] = None
    nvfp4_autotune_cache: str = DEFAULT_NVFP4_AUTOTUNE_CACHE
    nvfp4_calibration: str = DEFAULT_NVFP4_CALIBRATION
    nvfp4_fp8_boundary_blocks: tuple = NVFP4_FP8_BOUNDARY_BLOCKS
    # Whether replicas (in data mode) and the front half (in pipeline mode) keep the text
    # encoder resident on GPU instead of staging it from host RAM per request. `None`
    # auto-selects from VRAM (multi-replica data mode checks RESIDENT_TEXT_ENCODER_MIN_VRAM_GB
    # before deciding whether to build shared host slabs).
    keep_text_encoder_on_gpu: Optional[bool] = None
    sampling: SamplingSettings = field(default_factory=SamplingSettings)
    # How long a worker may wait for the other worker's message before the pipeline is
    # declared stuck, and how long startup may take before the engine gives up.
    # Compiling a block can hold the other worker waiting for minutes, so a cold compiled
    # start needs a larger message timeout than steady-state serving does.
    message_timeout_seconds: float = 90.0
    startup_timeout_seconds: float = 1800.0
    # How long a worker may sit inside a call its loop never returns from before a watchdog
    # fails the process.
    stall_timeout_seconds: float = 120.0
    # How long shutdown waits for a decode already in flight. Decoding a long clip on a busy
    # device can outlast a short bound, and a worker killed mid-decode loses the request it
    # was finishing, so this is generous by default.
    decode_shutdown_seconds: float = 60.0
    shutdown_grace_seconds: float = 30.0
    failure_shutdown_grace_seconds: float = 15.0

    @property
    def resolved_precision(self):
        """Validate and return the active transformer linear precision mode."""
        mode = validate_precision_mode(self.precision)
        self._check_precision_path_settings(mode)
        return mode

    def _check_precision_path_settings(self, mode):
        """Refuse explicit NVFP4 overrides on a path that does not run NVFP4 SVDQuant kernels."""
        if mode == PRECISION_NVFP4_SVDQUANT:
            return
        nvfp4_settings = []
        if self.nvfp4_svd_rank != 32:
            nvfp4_settings.append(f"nvfp4_svd_rank={self.nvfp4_svd_rank!r}")
        if self.nvfp4_backend is not None:
            nvfp4_settings.append(f"nvfp4_backend={self.nvfp4_backend!r}")
        if self.nvfp4_autotune_cache not in (DEFAULT_NVFP4_AUTOTUNE_CACHE, ""):
            nvfp4_settings.append(f"nvfp4_autotune_cache={self.nvfp4_autotune_cache!r}")
        if self.nvfp4_calibration not in (DEFAULT_NVFP4_CALIBRATION, ""):
            nvfp4_settings.append(f"nvfp4_calibration={self.nvfp4_calibration!r}")
        if tuple(self.nvfp4_fp8_boundary_blocks) != NVFP4_FP8_BOUNDARY_BLOCKS:
            nvfp4_settings.append(f"nvfp4_fp8_boundary_blocks={self.nvfp4_fp8_boundary_blocks!r}")
        if nvfp4_settings:
            raise ValueError(
                f"precision={mode!r} does not run NVFP4 SVDQuant kernels, so it does not accept "
                + ", ".join(nvfp4_settings)
                + ". Leave the NVFP4 settings at their defaults or select precision='nvfp4_svdquant'."
            )

    @property
    def fp8_layers(self):
        """The linears the resolved precision selects for FP8, or none otherwise."""
        return FP8_LAYERS if self.resolved_precision == PRECISION_FP8 else ()

    @property
    def nvfp4_layers(self):
        """The linears the resolved precision selects for NVFP4 SVDQuant, or none otherwise."""
        return NVFP4_LAYERS if self.resolved_precision == PRECISION_NVFP4_SVDQUANT else ()

    @property
    def nvfp4_fp8_fallback_layers(self):
        """Sensitive video-stream linears kept in FP8 on non-boundary blocks under NVFP4."""
        return NVFP4_FP8_FALLBACK_LAYERS if self.resolved_precision == PRECISION_NVFP4_SVDQUANT else ()
