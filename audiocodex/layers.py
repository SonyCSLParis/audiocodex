"""Causal convolutional building blocks.

Every layer runs on spectrogram-like tensors ``[batch, channels, freq, time]`` and is
causal along time. Layers take an optional ``state`` dictionary: with ``state=None``
the input is treated as a complete sequence, while passing the same dictionary to
consecutive calls processes a long sequence chunk by chunk, with results identical
to processing it in one go (the first chunk must contain at least 3 frames at every
resolution, so that the start of the sequence is padded the same way).
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _accumulator_dtype(device):
    # float64 keeps running statistics exact over arbitrarily long streams
    return torch.float32 if device.type == "mps" else torch.float64


def _pad_start(x, size):
    """Pad ``size`` frames before the first frame (reflection, or replication when too short)."""
    mode = "reflect" if x.shape[-1] > size else "replicate"
    return F.pad(x, (size, 0, 0, 0), mode=mode)


class CausalConv2d(nn.Conv2d):
    """2D convolution, zero-padded along frequency and causal along time."""

    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, bias=True):
        kernel_size, stride, padding = nn.modules.utils._pair(kernel_size), nn.modules.utils._pair(stride), nn.modules.utils._pair(padding)
        super().__init__(in_channels, out_channels, kernel_size, stride=stride, padding=(padding[0], 0), bias=bias)
        self.history = max(kernel_size[1] - stride[1], 0)

    def forward(self, x, state=None):
        if self.history:
            past = None if state is None else state.get(self)
            x = _pad_start(x, self.history) if past is None else torch.cat([past, x], dim=-1)
            if state is not None:
                state[self] = x[..., -self.history:]
        return super().forward(x)


class BlockCausalConv2d(nn.Conv2d):
    """2D convolution applied independently to consecutive blocks of ``block_size`` frames.

    Inside a block the convolution sees past and future frames (reflection-padded at the
    block borders), so a block can only be computed once all of its frames are available.
    """

    def __init__(self, in_channels, out_channels, kernel_size, block_size, padding=0, bias=True):
        super().__init__(in_channels, out_channels, kernel_size, padding=0, bias=bias)
        self.block_size = block_size
        self.freq_padding, self.time_padding = nn.modules.utils._pair(padding)

    def forward(self, x, state=None):
        b, c, f, t = x.shape
        n = t // self.block_size
        if n * self.block_size != t:
            raise ValueError(f"expected a multiple of {self.block_size} frames, got {t}")
        x = x.reshape(b, c, f, n, self.block_size).permute(0, 3, 1, 2, 4).reshape(b * n, c, f, self.block_size)
        x = F.pad(x, (self.time_padding, self.time_padding, self.freq_padding, self.freq_padding), mode="reflect")
        x = super().forward(x)
        x = x.reshape(b, n, x.shape[1], x.shape[2], x.shape[3]).permute(0, 2, 3, 1, 4)
        return x.reshape(b, x.shape[1], x.shape[2], n * x.shape[4])


class GroupNorm(nn.Module):
    """Causal group normalization: statistics are accumulated over all past frames.

    With ``cond_dim`` the output is modulated by a projected conditioning vector,
    otherwise it is scaled by a learned per-channel weight.
    """

    def __init__(self, dim, cond_dim=None, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.groups = max(1, min(dim // 4, 32))
        if cond_dim is not None:
            self.cond_proj = nn.Linear(cond_dim, dim)
        else:
            self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x, cond=None, state=None):
        b, c, f, t = x.shape
        acc = _accumulator_dtype(x.device)
        grouped = x.reshape(b, self.groups, -1, t)
        total = grouped.sum(dim=2, dtype=torch.float32).to(acc)
        squares = torch.linalg.vector_norm(grouped, dim=2, dtype=torch.float32).pow(2).to(acc)
        count = torch.arange(1, t + 1, device=x.device, dtype=acc) * grouped.shape[2]

        total, squares = total.cumsum(-1), squares.cumsum(-1)
        past = None if state is None else state.get(self)
        if past is not None:
            total, squares, count = total + past[0], squares + past[1], count + past[2]
        if state is not None:
            state[self] = (total[..., -1:], squares[..., -1:], count[-1:])

        mean = total / count
        var = (squares / count - mean.pow(2)).clamp_min(0.0)
        rstd = torch.rsqrt(var + self.eps)
        mean = mean.float().repeat_interleave(c // self.groups, dim=1)[:, :, None].to(x.dtype)
        rstd = rstd.float().repeat_interleave(c // self.groups, dim=1)[:, :, None].to(x.dtype)
        x = (x - mean) * rstd

        if cond is not None:
            return x * (1.0 + self.cond_proj(cond)[:, :, None, None])
        return x * self.weight[None, :, None, None].to(x.dtype)


class Pool(nn.Module):
    """Depthwise strided pooling by ``factor = (freq, time)``, causal along time.

    Windows end at the current frame; windows reaching before the first frame are
    renormalized by the kernel weight that covers real frames only.
    """

    def __init__(self, in_channels, out_channels, factor):
        super().__init__()
        self.factor = factor
        self.groups = in_channels
        weight = torch.full((out_channels, 1, *factor), 1.0 / (factor[0] * factor[1]))
        self.weight = nn.Parameter(weight, requires_grad=False)

    def forward(self, x, state=None):
        weight = self.weight.to(x.dtype)
        history = self.factor[1] - 1
        if history == 0:
            return F.conv2d(x, weight, stride=self.factor, groups=self.groups)
        past = None if state is None else state.get(self)
        start = past is None
        if start:
            past = torch.zeros_like(x[..., :history])
        x = torch.cat([past, x], dim=-1)
        if state is not None:
            state[self] = x[..., -history:]
        out = F.conv2d(x[..., : x.shape[-1] - history], weight, stride=self.factor, groups=self.groups)

        # normalize by the kernel weight over real frames (all frames but the start padding)
        coverage = weight.sum(dim=(1, 2))  # [out, time taps]
        norm = coverage.sum(-1).clamp_min(1e-6)[None, :, None, None].expand(1, -1, 1, out.shape[-1])
        if start:
            first = coverage[:, history:].sum(-1).clamp_min(1e-6)[None, :, None, None]
            norm = torch.cat([first, norm[..., 1:]], dim=-1)
        return out / norm


class FixedUpsample(nn.Module):
    """Fixed nearest-neighbour upsampling by ``factor = (freq, time)``."""

    def __init__(self, in_channels, out_channels, factor):
        super().__init__()
        groups = out_channels if in_channels % out_channels == 0 else 1
        self.conv = nn.ConvTranspose2d(in_channels, out_channels, factor, stride=factor, bias=False, groups=groups)
        self.conv.weight.requires_grad_(False)

    def forward(self, x, state=None):
        return self.conv(x)


class Downsample(nn.Module):
    """Residual downsampling: fixed average pooling plus a learned strided convolution."""

    def __init__(self, in_channels, out_channels, factor):
        super().__init__()
        self.down = Pool(in_channels, out_channels, factor)
        self.norm = GroupNorm(in_channels)
        self.c = CausalConv2d(in_channels, out_channels, factor, stride=factor, bias=False)

    def forward(self, x, state=None):
        return self.down(x, state) + self.c(self.norm(x, state=state), state)


class Upsample(nn.Module):
    """Residual upsampling: fixed nearest-neighbour upsampling plus a learned transposed convolution."""

    def __init__(self, in_channels, out_channels, factor):
        super().__init__()
        self.up = FixedUpsample(in_channels, out_channels, factor)
        self.norm = GroupNorm(in_channels)
        self.c = nn.ConvTranspose2d(in_channels, out_channels, factor, stride=factor, bias=False)

    def forward(self, x, state=None):
        return self.up(x) + self.c(self.norm(x, state=state))


class Feedforward(nn.Module):
    def __init__(self, dim, activation, block_size=1, final_activation=False):
        super().__init__()
        if block_size > 1:
            self.ff1 = BlockCausalConv2d(dim, dim, 3, block_size=block_size, padding=1, bias=False)
        else:
            self.ff1 = CausalConv2d(dim, dim, 3, padding=1, bias=False)
        self.activation = activation
        self.ff2 = CausalConv2d(dim, dim, 3, padding=1, bias=False)
        self.final_activation = final_activation

    def forward(self, x, state=None):
        x = self.ff2(self.activation(self.ff1(x, state)), state)
        return self.activation(x) if self.final_activation else x


class ConvBlock(nn.Module):
    """Pre-norm residual convolutional block."""

    def __init__(self, dim, activation, cond_dim=None, block_size=1, final_activation=False):
        super().__init__()
        self.ff = Feedforward(dim, activation, block_size=block_size, final_activation=final_activation)
        self.norm = GroupNorm(dim, cond_dim)

    def forward(self, x, cond=None, state=None):
        return x + self.ff(self.norm(x, cond, state), state)


# Resampling codes, from the highest to the lowest resolution:
#   0: halve frequency and time, 1: divide frequency by 4.
_FACTORS = {0: (2, 2), 1: (4, 1)}


def time_block_sizes(num_levels, codes):
    """Number of frames per latent at each resolution level (the block-causal block sizes)."""
    sizes, running = [1] * num_levels, 1
    for level in range(num_levels - 1, -1, -1):
        sizes[level] = running
        if level > 0:
            running *= _FACTORS[codes[level - 1]][1]
    return sizes


class _Frontend(nn.Module):
    """Settings shared by the convolutional down and up paths.

    Args:
        layers: number of residual blocks at each resolution level.
        multipliers: channel multiplier (of ``base_channels``) at each level.
        codes: resampling code between consecutive levels (see ``_FACTORS``).
        activation: activation module of the residual blocks.
        block_causal: use block-causal first convolutions (one block per latent frame).
        final_activation: apply the activation after the second convolution too.
    """

    def __init__(self, layers, multipliers, codes, base_channels, cond_dim, activation, block_causal, final_activation):
        super().__init__()
        self.layers = layers
        self.channels = [base_channels * m for m in multipliers]
        self.block_sizes = time_block_sizes(len(layers), codes) if block_causal else [1] * len(layers)
        self._block_kwargs = dict(activation=activation, cond_dim=cond_dim, final_activation=final_activation)

    def _blocks(self, level):
        return [
            ConvBlock(self.channels[level], block_size=self.block_sizes[level], **self._block_kwargs)
            for _ in range(self.layers[level])
        ]


class DownFrontend(_Frontend):
    """Convolutional U-Net down path. Returns the lowest-resolution output and the skip features."""

    def __init__(self, in_channels, layers, multipliers, codes, base_channels=64, cond_dim=None,
                 activation=None, block_causal=False, final_activation=False):
        super().__init__(layers, multipliers, codes, base_channels, cond_dim, activation, block_causal, final_activation)
        self.conv_inp = CausalConv2d(in_channels, self.channels[0], 3, padding=1)
        modules = []
        for level in range(len(layers)):
            modules += self._blocks(level)
            if level < len(layers) - 1:
                modules.append(Downsample(self.channels[level], self.channels[level + 1], _FACTORS[codes[level]]))
        self.down_layers = nn.ModuleList(modules)

    def forward(self, x, cond=None, skips=None, state=None):
        x = self.conv_inp(x, state)
        features, k = [], 0
        for level, num in enumerate(self.layers):
            for _ in range(num):
                if skips is not None:
                    x = (x + skips[len(features)]) / math.sqrt(2.0)
                x = self.down_layers[k](x, cond, state)
                features.append(x)
                k += 1
            if level < len(self.layers) - 1:
                x = self.down_layers[k](x, state)
                k += 1
        return x, features[::-1]


class UpFrontend(_Frontend):
    """Convolutional U-Net up path. Returns the output (if ``out_channels``) and the skip features."""

    def __init__(self, out_channels, layers, multipliers, codes, base_channels=64, cond_dim=None,
                 activation=None, block_causal=False, final_activation=False):
        super().__init__(layers, multipliers, codes, base_channels, cond_dim, activation, block_causal, final_activation)
        modules = []
        for level in reversed(range(len(layers))):
            modules += self._blocks(level)
            if level > 0:
                modules.append(Upsample(self.channels[level], self.channels[level - 1], _FACTORS[codes[level - 1]]))
        self.up_layers = nn.ModuleList(modules)
        if out_channels is not None:
            self.norm_out = GroupNorm(self.channels[0], cond_dim)
            self.conv_out = CausalConv2d(self.channels[0], out_channels, 3, padding=1)

    def forward(self, x, cond=None, skips=None, state=None):
        features, k = [], 0
        for level in reversed(range(len(self.layers))):
            for _ in range(self.layers[level]):
                if skips is not None:
                    x = (x + skips[len(features)]) / math.sqrt(2.0)
                x = self.up_layers[k](x, cond, state)
                features.append(x)
                k += 1
            if level > 0:
                x = self.up_layers[k](x, state)
                k += 1
        if hasattr(self, "conv_out"):
            x = self.conv_out(self.norm_out(x, cond, state), state)
        return x, features[::-1]
