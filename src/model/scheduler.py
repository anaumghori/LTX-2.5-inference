import math
import numpy as np
import torch


def calculate_shift(image_seq_len, base_seq_len=256, max_seq_len=4096, base_shift=0.5, max_shift=1.15):
    """Calculate the shift value based on the image sequence length.

    Args:
        image_seq_len: Number of tokens in the image or video sequence.
        base_seq_len: Sequence length at which to use `base_shift`.
        max_seq_len: Sequence length at which to use `max_shift`.
        base_shift: Shift value for the base sequence length.
        max_shift: Shift value for the maximum sequence length.

    Returns:
        The calculated shift value.
    """
    m = (max_shift - base_shift) / (max_seq_len - base_seq_len)
    b = base_shift - m * base_seq_len
    # Longer packed sequences need a stronger shift to keep the noise schedule in a
    # useful range, so interpolate linearly between the base and maximum settings.
    return image_seq_len * m + b


def rescale_noise_cfg(noise_cfg, noise_pred_text, guidance_rescale=0.0):
    """Adjust the guided prediction to reduce problems caused by strong guidance.

    Args:
        noise_cfg: Prediction after classifier-free guidance has been applied.
        noise_pred_text: Prediction made using the text prompt, used as a reference for rescaling.
        guidance_rescale: Controls how much rescaling to apply.

    Returns:
        The guided prediction after rescaling.
    """
    std_text = noise_pred_text.std(dim=list(range(1, noise_pred_text.ndim)), keepdim=True)
    std_cfg = noise_cfg.std(dim=list(range(1, noise_cfg.ndim)), keepdim=True)
    # A degenerate prediction has no spread to match, so leave it unscaled instead
    # of dividing by zero.
    scale = torch.where(std_cfg > torch.finfo(noise_cfg.dtype).eps, std_text / std_cfg, torch.ones_like(std_cfg))
    noise_pred_rescaled = noise_cfg * scale
    return guidance_rescale * noise_pred_rescaled + (1 - guidance_rescale) * noise_cfg


def retrieve_timesteps(scheduler, num_inference_steps, device, sigmas=None, mu=None):
    """Set up the scheduler and return its timesteps."""
    if sigmas is not None:
        scheduler.set_timesteps(num_inference_steps=num_inference_steps, device=device, sigmas=sigmas, mu=mu)
    else:
        scheduler.set_timesteps(num_inference_steps, device=device, mu=mu)
    return scheduler.timesteps


class FlowMatchEulerScheduler:
    """Euler sampler for flow-matching models."""

    def __init__(self, config):
        if config.invert_sigmas or config.stochastic_sampling:
            raise NotImplementedError(
                "The checkpoint scheduler requests invert_sigmas="
                f"{config.invert_sigmas}, stochastic_sampling={config.stochastic_sampling}, "
                "which this engine does not implement."
            )
        self.config = config
        self.num_train_timesteps = config.num_train_timesteps
        self.shift = config.shift
        self.sigma_min = config.sigma_min
        self.sigma_max = config.sigma_max
        self.num_inference_steps = 0
        self.timesteps = torch.tensor([1.0])
        self.sigmas = torch.tensor([1.0, 0.0])
        self._step_index = None
        self._begin_index = None

    @classmethod
    def from_schedule(cls, config, sigmas, timesteps):
        """Construct a scheduler instance directly from prebuilt schedule tensors on device."""
        scheduler = cls(config)
        scheduler.num_inference_steps = len(timesteps)
        scheduler.timesteps = timesteps
        scheduler.sigmas = sigmas
        scheduler._step_index = None
        scheduler._begin_index = 0
        return scheduler

    def time_shift(self, mu, exponent, sigmas):
        """Remap sigmas so sampling spends more steps at the noise levels `mu` selects.

        Args:
            mu: Controls how strongly the schedule is shifted.
            exponent: Shapes the shift curve. The engine always passes 1.0.
            sigmas: Sigma values to transform.

        Returns:
            The shifted sigma values.
        """
        # Linear applies the shift directly, while exponential applies it in log space,
        # which pushes the schedule more strongly toward low noise.
        if self.config.time_shift_type == "linear":
            return mu / (mu + (1 / sigmas - 1) ** exponent)
        return math.exp(mu) / (math.exp(mu) + (1 / sigmas - 1) ** exponent)

    def stretch_shift_to_terminal(self, sigmas):
        """Adjust the sigma values so the last value reaches the target terminal value."""
        # Shifting moves the endpoint away from its configured target, so rescale the
        # distance from fully denoised to put the final sigma back on the target.
        one_minus_z = 1 - sigmas
        scale_factor = one_minus_z[-1] / (1 - self.config.shift_terminal)
        return 1 - (one_minus_z / scale_factor)

    def set_timesteps(self, num_inference_steps=None, device=None, sigmas=None, mu=None):
        """Create the inference schedule and store its timesteps and sigma values."""
        if self.config.use_dynamic_shifting and mu is None:
            raise ValueError("`mu` must be passed when `use_dynamic_shifting` is True")
        if num_inference_steps is not None:
            if sigmas is not None and len(sigmas) != num_inference_steps:
                raise ValueError("`sigmas` should have the same length as num_inference_steps")
        else:
            num_inference_steps = len(sigmas)
        self.num_inference_steps = num_inference_steps
        if sigmas is None:
            sigmas = np.linspace(self.sigma_max, self.sigma_min, num_inference_steps).astype(np.float32)
        else:
            sigmas = np.array(sigmas).astype(np.float32)
        if self.config.use_dynamic_shifting:
            sigmas = self.time_shift(mu, 1.0, sigmas)
        else:
            sigmas = self.shift * sigmas / (1 + (self.shift - 1) * sigmas)
        if self.config.shift_terminal:
            sigmas = self.stretch_shift_to_terminal(sigmas)
        if self.config.use_karras_sigmas or self.config.use_exponential_sigmas or self.config.use_beta_sigmas:
            raise ValueError("Karras, exponential, and beta sigma schedules are not supported.")
        sigmas_np = np.append(sigmas.astype(np.float32, copy=False), np.float32(0.0))
        if device is not None and torch.device(device).type == "cuda":
            sigmas = torch.from_numpy(sigmas_np).pin_memory().to(dtype=torch.float32, device=device, non_blocking=True)
        else:
            sigmas = torch.from_numpy(sigmas_np).to(dtype=torch.float32, device=device)
        # Timesteps are the training-scale version of sigmas; trailing zero gives the last step a target sigma.
        self.timesteps = sigmas[:-1] * self.num_train_timesteps
        self.sigmas = sigmas
        self._step_index = None
        self._begin_index = None

    def set_begin_index(self, begin_index):
        """Set the index at which inference should begin."""
        self._begin_index = begin_index

    def step(self, model_output, timestep, sample):
        """Update the latent sample by one Euler step and advance the schedule index."""
        if self._step_index is None:
            if self._begin_index is None:
                raise RuntimeError("Scheduler step() called before set_begin_index().")
            self._step_index = self._begin_index
        sample = sample.to(torch.float32)
        sigma_idx = self._step_index
        sigma = self.sigmas[sigma_idx]
        sigma_next = self.sigmas[sigma_idx + 1]
        dt = sigma_next - sigma
        prev_sample = sample + dt * model_output
        self._step_index += 1
        return prev_sample.to(model_output.dtype)

