import torch
import torch.nn as nn
import torch.nn.functional as F


class AudioCausalConv2d(nn.Module):
    """2D convolution that never looks beyond the current position along one axis.
    Padding is computed by hand so the causal axis only repeats past values,
    while the other axis uses symmetric padding.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, dilation=1, groups=1, bias=True, causality_axis="height"):
        super().__init__()
        self.causality_axis = causality_axis
        kernel_size = (kernel_size, kernel_size) if isinstance(kernel_size, int) else kernel_size
        dilation = (dilation, dilation) if isinstance(dilation, int) else dilation
        pad_h = (kernel_size[0] - 1) * dilation[0]
        pad_w = (kernel_size[1] - 1) * dilation[1]
        if self.causality_axis == "none":
            padding = (pad_w // 2, pad_w - pad_w // 2, pad_h // 2, pad_h - pad_h // 2)
        elif self.causality_axis in {"width", "width-compatibility"}:
            padding = (pad_w, 0, pad_h // 2, pad_h - pad_h // 2)
        elif self.causality_axis == "height":
            padding = (pad_w // 2, pad_w - pad_w // 2, pad_h, 0)
        else:
            raise ValueError(f"Invalid causality_axis: {causality_axis}")
        self.padding = padding
        self.conv = nn.Conv2d(
            in_channels, out_channels, kernel_size, stride=stride, padding=0, dilation=dilation,
            groups=groups, bias=bias,
        )

    def forward(self, x):
        x = F.pad(x, self.padding)
        return self.conv(x)


class AudioPixelNorm(nn.Module):
    """Normalize each position to unit root-mean-square across the channel axis."""
    def __init__(self, dim=1, eps=1e-8):
        super().__init__()
        self.dim = dim
        self.eps = eps

    def forward(self, x):
        mean_sq = torch.mean(x**2, dim=self.dim, keepdim=True)
        return x * torch.rsqrt(mean_sq + self.eps)


class AudioAttnBlock(nn.Module):
    """Refine audio features with self-attention over the flattened time-frequency grid."""
    def __init__(self, in_channels, norm_type="group"):
        super().__init__()
        self.in_channels = in_channels
        if norm_type == "group":
            self.norm = nn.GroupNorm(num_groups=32, num_channels=in_channels, eps=1e-6, affine=True)
        elif norm_type == "pixel":
            self.norm = AudioPixelNorm(dim=1, eps=1e-6)
        else:
            raise ValueError(f"Invalid normalization type: {norm_type}")
        self.q = nn.Conv2d(in_channels, in_channels, kernel_size=1, stride=1, padding=0)
        self.k = nn.Conv2d(in_channels, in_channels, kernel_size=1, stride=1, padding=0)
        self.v = nn.Conv2d(in_channels, in_channels, kernel_size=1, stride=1, padding=0)
        self.proj_out = nn.Conv2d(in_channels, in_channels, kernel_size=1, stride=1, padding=0)

    def forward(self, x):
        h_ = self.norm(x)
        q = self.q(h_)
        k = self.k(h_)
        v = self.v(h_)
        batch, channels, height, width = q.shape
        q = q.reshape(batch, channels, height * width).permute(0, 2, 1).contiguous()
        k = k.reshape(batch, channels, height * width).contiguous()
        attn = torch.bmm(q, k) * (int(channels) ** (-0.5))
        attn = F.softmax(attn, dim=2)
        v = v.reshape(batch, channels, height * width)
        attn = attn.permute(0, 2, 1).contiguous()
        h_ = torch.bmm(v, attn).reshape(batch, channels, height, width)
        h_ = self.proj_out(h_)
        return x + h_


class AudioResnetBlock(nn.Module):
    """Refine audio features through two causal convolutions with a residual link."""

    def __init__(
        self,
        in_channels,
        out_channels=None,
        dropout=0.0,
        norm_type="group",
        causality_axis="height",
    ):
        super().__init__()
        self.causality_axis = causality_axis
        if self.causality_axis != "none" and norm_type == "group":
            raise ValueError("Causal ResnetBlock with GroupNorm is not supported.")
        self.in_channels = in_channels
        out_channels = in_channels if out_channels is None else out_channels
        self.out_channels = out_channels
        if norm_type == "group":
            self.norm1 = nn.GroupNorm(num_groups=32, num_channels=in_channels, eps=1e-6, affine=True)
            self.norm2 = nn.GroupNorm(num_groups=32, num_channels=out_channels, eps=1e-6, affine=True)
        elif norm_type == "pixel":
            self.norm1 = AudioPixelNorm(dim=1, eps=1e-6)
            self.norm2 = AudioPixelNorm(dim=1, eps=1e-6)
        else:
            raise ValueError(f"Invalid normalization type: {norm_type}")
        self.non_linearity = nn.SiLU()
        self.conv1 = AudioCausalConv2d(
            in_channels, out_channels, kernel_size=3, stride=1, causality_axis=causality_axis
        )
        self.dropout = nn.Dropout(dropout)
        self.conv2 = AudioCausalConv2d(
            out_channels, out_channels, kernel_size=3, stride=1, causality_axis=causality_axis
        )
        if self.in_channels != self.out_channels:
            self.nin_shortcut = AudioCausalConv2d(
                in_channels, out_channels, kernel_size=1, stride=1, causality_axis=causality_axis
            )

    def forward(self, x):
        h = self.norm1(x)
        h = self.non_linearity(h)
        h = self.conv1(h)
        h = self.norm2(h)
        h = self.non_linearity(h)
        h = self.dropout(h)
        h = self.conv2(h)
        if self.in_channels != self.out_channels:
            x = self.nin_shortcut(x)
        return x + h


class AudioUpsample(nn.Module):
    """Double audio resolution, then trim the extra border row the causal convolution adds."""
    
    def __init__(self, in_channels, causality_axis="height"):
        super().__init__()
        self.causality_axis = causality_axis
        self.conv = AudioCausalConv2d(
            in_channels, in_channels, kernel_size=3, stride=1, causality_axis=causality_axis
        )

    def forward(self, x):
        x = F.interpolate(x, scale_factor=2.0, mode="nearest")
        x = self.conv(x)
        if self.causality_axis == "height":
            return x[:, :, 1:, :]
        if self.causality_axis == "width":
            return x[:, :, :, 1:]
        if self.causality_axis in ("none", "width-compatibility"):
            return x
        raise ValueError(f"Invalid causality_axis: {self.causality_axis}")


class AudioDecoder(nn.Module):
    """Rebuild audio spectrograms from latent features through upsampling."""

    def __init__(
        self,
        base_channels,
        output_channels,
        num_res_blocks,
        attn_resolutions,
        resolution,
        latent_channels,
        ch_mult,
        norm_type,
        causality_axis,
        dropout,
        mid_block_add_attention,
        mel_bins,
        temporal_compression_ratio=4,
    ):
        super().__init__()
        self.mel_bins = mel_bins
        self.base_channels = base_channels
        self.num_resolutions = len(ch_mult)
        self.num_res_blocks = num_res_blocks
        self.resolution = resolution
        self.out_ch = output_channels
        self.norm_type = norm_type
        self.channel_multipliers = ch_mult
        self.attn_resolutions = attn_resolutions
        self.causality_axis = causality_axis
        self.temporal_compression_ratio = temporal_compression_ratio
        base_block_channels = base_channels * self.channel_multipliers[-1]
        self.conv_in = AudioCausalConv2d(
            latent_channels, base_block_channels, kernel_size=3, stride=1, causality_axis=self.causality_axis
        )
        self.mid = nn.Module()
        self.mid.block_1 = AudioResnetBlock(
            in_channels=base_block_channels,
            out_channels=base_block_channels,
            dropout=dropout,
            norm_type=self.norm_type,
            causality_axis=self.causality_axis,
        )
        if mid_block_add_attention:
            self.mid.attn_1 = AudioAttnBlock(base_block_channels, norm_type=self.norm_type)
        else:
            self.mid.attn_1 = nn.Identity()
        self.mid.block_2 = AudioResnetBlock(
            in_channels=base_block_channels,
            out_channels=base_block_channels,
            dropout=dropout,
            norm_type=self.norm_type,
            causality_axis=self.causality_axis,
        )
        self.up = nn.ModuleList()
        block_in = base_block_channels
        curr_res = self.resolution // (2 ** (self.num_resolutions - 1))
        for level in reversed(range(self.num_resolutions)):
            stage = nn.Module()
            stage.block = nn.ModuleList()
            stage.attn = nn.ModuleList()
            block_out = self.base_channels * self.channel_multipliers[level]
            for _ in range(self.num_res_blocks + 1):
                stage.block.append(
                    AudioResnetBlock(
                        in_channels=block_in,
                        out_channels=block_out,
                        dropout=dropout,
                        norm_type=self.norm_type,
                        causality_axis=self.causality_axis,
                    )
                )
                block_in = block_out
                if self.attn_resolutions and curr_res in self.attn_resolutions:
                    stage.attn.append(AudioAttnBlock(block_in, norm_type=self.norm_type))
            if level != 0:
                stage.upsample = AudioUpsample(block_in, causality_axis=self.causality_axis)
                curr_res *= 2
            self.up.insert(0, stage)
        final_block_channels = block_in
        if self.norm_type == "group":
            self.norm_out = nn.GroupNorm(num_groups=32, num_channels=final_block_channels, eps=1e-6, affine=True)
        elif self.norm_type == "pixel":
            self.norm_out = AudioPixelNorm(dim=1, eps=1e-6)
        else:
            raise ValueError(f"Invalid normalization type: {self.norm_type}")
        self.non_linearity = nn.SiLU()
        self.conv_out = AudioCausalConv2d(
            final_block_channels, output_channels, kernel_size=3, stride=1, causality_axis=self.causality_axis
        )

    def forward(self, sample):
        _, _, frames, mel_bins = sample.shape
        target_frames = max(frames * self.temporal_compression_ratio - (self.temporal_compression_ratio - 1), 1)
        target_channels = self.out_ch
        target_mel_bins = self.mel_bins if self.mel_bins is not None else mel_bins
        decoded = self.conv_in(sample)
        decoded = self.mid.block_1(decoded)
        decoded = self.mid.attn_1(decoded)
        decoded = self.mid.block_2(decoded)
        for level in reversed(range(self.num_resolutions)):
            stage = self.up[level]
            for block_idx, block in enumerate(stage.block):
                decoded = block(decoded)
                if stage.attn:
                    decoded = stage.attn[block_idx](decoded)
            if level != 0:
                decoded = stage.upsample(decoded)
        decoded = self.norm_out(decoded)
        decoded = self.non_linearity(decoded)
        decoded = self.conv_out(decoded)
        _, _, current_frames, current_mel_bins = decoded.shape
        decoded = decoded[
            :, :target_channels, : min(current_frames, target_frames), : min(current_mel_bins, target_mel_bins)
        ]
        time_padding_needed = target_frames - decoded.shape[2]
        freq_padding_needed = target_mel_bins - decoded.shape[3]
        if time_padding_needed > 0 or freq_padding_needed > 0:
            padding = (0, max(freq_padding_needed, 0), 0, max(time_padding_needed, 0))
            decoded = F.pad(decoded, padding)
        return decoded[:, :target_channels, :target_frames, :target_mel_bins]


class AudioVAE(nn.Module):
    """Rebuild audio spectrograms from latents (decoder-only)."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.decoder = AudioDecoder(
            base_channels=config.base_channels,
            output_channels=config.output_channels,
            num_res_blocks=config.num_res_blocks,
            attn_resolutions=config.attn_resolutions,
            resolution=config.resolution,
            latent_channels=config.latent_channels,
            ch_mult=config.ch_mult,
            norm_type=config.norm_type,
            causality_axis=config.causality_axis,
            dropout=config.dropout,
            mid_block_add_attention=config.mid_block_add_attention,
            mel_bins=config.mel_bins,
            temporal_compression_ratio=config.temporal_compression_ratio,
        )
        latents_std = torch.ones((config.base_channels,))
        latents_mean = torch.zeros((config.base_channels,))
        self.register_buffer("latents_mean", latents_mean, persistent=True)
        self.register_buffer("latents_std", latents_std, persistent=True)

    def decode(self, z):
        return self.decoder(z)
