import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class UpsampleResBlock(nn.Module):
    """Refine upsampler features through two convolutions with a residual link."""

    def __init__(self, channels, dims=3):
        super().__init__()
        Conv = nn.Conv2d if dims == 2 else nn.Conv3d
        self.conv1 = Conv(channels, channels, kernel_size=3, padding=1)
        self.norm1 = nn.GroupNorm(32, channels)
        self.conv2 = Conv(channels, channels, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(32, channels)
        self.activation = nn.SiLU()

    def forward(self, hidden_states):
        residual = hidden_states
        hidden_states = self.conv1(hidden_states)
        hidden_states = self.norm1(hidden_states)
        hidden_states = self.activation(hidden_states)
        hidden_states = self.conv2(hidden_states)
        hidden_states = self.norm2(hidden_states)
        return self.activation(hidden_states + residual)


class PixelShuffleND(nn.Module):
    """Fold expanded channels into extra spatial or temporal resolution."""

    def __init__(self, dims, upscale_factors=(2, 2, 2)):
        super().__init__()
        if dims not in (2, 3):
            raise ValueError(f"dims must be 2 or 3, got {dims}")
        self.dims = dims
        self.upscale_factors = upscale_factors

    def forward(self, x):
        if self.dims == 3:
            return x.unflatten(1, (-1, *self.upscale_factors[:3])).permute(
                0, 1, 5, 2, 6, 3, 7, 4
            ).flatten(6, 7).flatten(4, 5).flatten(2, 3)
        return x.unflatten(1, (-1, *self.upscale_factors[:2])).permute(
            0, 1, 4, 2, 5, 3
        ).flatten(4, 5).flatten(2, 3)


class BlurDownsample(nn.Module):
    """Spatial binomial blur downsampling used by the rational resampler."""

    def __init__(self, stride, kernel_size=5):
        super().__init__()
        if kernel_size < 3 or kernel_size % 2 != 1:
            raise ValueError(f"`kernel_size` must be an odd number >= 3 but is {kernel_size}")
        self.stride = stride
        self.kernel_size = kernel_size
        k = torch.tensor([math.comb(kernel_size - 1, kk) for kk in range(kernel_size)])
        k2d = k[:, None] @ k[None, :]
        k2d = (k2d / k2d.sum()).float()
        self.register_buffer("kernel", k2d[None, None, :, :])

    def forward(self, x):
        if self.stride == 1:
            return x
        c = x.shape[1]
        weight = self.kernel.expand(c, 1, self.kernel_size, self.kernel_size)
        return F.conv2d(x, weight=weight, bias=None, stride=self.stride, padding=self.kernel_size // 2, groups=c)


RATIONAL_RESAMPLER_SCALE_MAPPING = {0.75: (3, 4), 1.5: (3, 2), 2.0: (2, 1), 4.0: (4, 1)}


class SpatialRationalResampler(nn.Module):
    """Upsample by a fractional ratio through integer upscaling plus blur-downsampling."""

    def __init__(self, mid_channels=1024, scale=2.0):
        super().__init__()
        num_denom = RATIONAL_RESAMPLER_SCALE_MAPPING.get(scale)
        if num_denom is None:
            raise ValueError(
                f"The supplied `scale` {scale} is not supported; "
                f"supported scales are {list(RATIONAL_RESAMPLER_SCALE_MAPPING.keys())}"
            )
        self.num, self.den = num_denom
        self.conv = nn.Conv2d(mid_channels, (self.num ** 2) * mid_channels, kernel_size=3, padding=1)
        self.pixel_shuffle = PixelShuffleND(2, upscale_factors=(self.num, self.num))
        self.blur_down = BlurDownsample(stride=self.den)

    def forward(self, x):
        x = self.conv(x)
        x = self.pixel_shuffle(x)
        return self.blur_down(x)


class LatentUpsampler(nn.Module):
    """Raise latent resolution for the second refinement stage."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        ConvNd = nn.Conv2d if config.dims == 2 else nn.Conv3d
        self.initial_conv = ConvNd(config.in_channels, config.mid_channels, kernel_size=3, padding=1)
        self.initial_norm = nn.GroupNorm(32, config.mid_channels)
        self.initial_activation = nn.SiLU()
        self.res_blocks = nn.ModuleList([
            UpsampleResBlock(config.mid_channels, dims=config.dims) for _ in range(config.num_blocks_per_stage)
        ])
        if config.spatial_upsample and config.temporal_upsample:
            self.upsampler = nn.Sequential(
                nn.Conv3d(config.mid_channels, 8 * config.mid_channels, kernel_size=3, padding=1),
                PixelShuffleND(3),
            )
        elif config.spatial_upsample:
            if config.use_rational_resampler:
                self.upsampler = SpatialRationalResampler(
                    mid_channels=config.mid_channels, scale=config.rational_spatial_scale
                )
            else:
                self.upsampler = nn.Sequential(
                    nn.Conv2d(config.mid_channels, 4 * config.mid_channels, kernel_size=3, padding=1),
                    PixelShuffleND(2),
                )
        else:
            raise ValueError("LatentUpsampler requires spatial_upsample=True")
        self.post_upsample_res_blocks = nn.ModuleList([
            UpsampleResBlock(config.mid_channels, dims=config.dims) for _ in range(config.num_blocks_per_stage)
        ])
        self.final_conv = ConvNd(config.mid_channels, config.in_channels, kernel_size=3, padding=1)

    def forward(self, hidden_states):
        config = self.config
        batch_size = hidden_states.shape[0]
        if config.dims == 2:
            hidden_states = hidden_states.permute(0, 2, 1, 3, 4).flatten(0, 1)
            hidden_states = self.initial_conv(hidden_states)
            hidden_states = self.initial_norm(hidden_states)
            hidden_states = self.initial_activation(hidden_states)
            for block in self.res_blocks:
                hidden_states = block(hidden_states)
            hidden_states = self.upsampler(hidden_states)
            for block in self.post_upsample_res_blocks:
                hidden_states = block(hidden_states)
            hidden_states = self.final_conv(hidden_states)
            hidden_states = hidden_states.unflatten(0, (batch_size, -1)).permute(0, 2, 1, 3, 4)
        else:
            hidden_states = self.initial_conv(hidden_states)
            hidden_states = self.initial_norm(hidden_states)
            hidden_states = self.initial_activation(hidden_states)
            for block in self.res_blocks:
                hidden_states = block(hidden_states)
            if config.temporal_upsample:
                hidden_states = self.upsampler(hidden_states)
                # Temporal upsampling produces one extra leading frame, which is dropped
                # to keep the frame count consistent with the refinement schedule.
                hidden_states = hidden_states[:, :, 1:, :, :]
            else:
                hidden_states = hidden_states.permute(0, 2, 1, 3, 4).flatten(0, 1)
                hidden_states = self.upsampler(hidden_states)
                hidden_states = hidden_states.unflatten(0, (batch_size, -1)).permute(0, 2, 1, 3, 4)
            for block in self.post_upsample_res_blocks:
                hidden_states = block(hidden_states)
            hidden_states = self.final_conv(hidden_states)
        return hidden_states
