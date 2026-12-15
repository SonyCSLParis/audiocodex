"""Tests of the signal processing and of the causal layers (random weights, no checkpoint needed)."""

import pytest
import torch

from audiocodex import audio as A
from audiocodex.layers import (
    BlockCausalConv2d, CausalConv2d, DownFrontend, GroupNorm, Pool, UpFrontend, time_block_sizes,
)
from audiocodex.models import Autoencoder, PhaseEstimator

torch.set_grad_enabled(False)


def chunked(fn, x, sizes, dim=-1):
    """Run ``fn(chunk, state)`` over consecutive chunks of ``x`` and concatenate the outputs."""
    state, outputs, start = {}, [], 0
    for size in sizes:
        outputs.append(fn(x.narrow(dim, start, size), state))
        start += size
    assert start == x.shape[dim]
    return outputs


def cat_outputs(outputs, dim=-1):
    if isinstance(outputs[0], (list, tuple)):
        return [cat_outputs([o[i] for o in outputs], dim) for i in range(len(outputs[0]))]
    return torch.cat(outputs, dim=dim)


def assert_close(a, b, atol=1e-5, rtol=1e-4):
    if isinstance(a, (list, tuple)):
        for x, y in zip(a, b):
            assert_close(x, y, atol, rtol)
        return
    assert a.shape == b.shape
    torch.testing.assert_close(a, b, atol=atol, rtol=rtol)


# ------------------------------------------------------------------------------- audio


def test_spectrogram_matches_reference_stft():
    audio = torch.randn(2, 2, 3 * A.HOP + A.WINDOW)
    spec = A.spectrogram(audio)
    reference = torch.stft(audio.reshape(4, -1), A.WINDOW, A.HOP, window=torch.hann_window(A.WINDOW),
                           center=False, return_complex=True)[:, : A.BINS]
    db = 10 * torch.log10(reference.abs().pow(2).clamp_min(1e-10))
    expected = ((db + 25) / 75).reshape(2, 2, A.BINS, -1)
    assert spec.shape == (2, 2, A.BINS, 4)
    assert_close(spec, expected, atol=1e-4)


def test_synthesis_reconstructs_signal():
    """Analysis with the true magnitude and phase, followed by synthesis, gives back the signal."""
    torch.manual_seed(0)
    # sum of sinusoids (the Nyquist bin is not modelled)
    t = torch.arange(40 * A.HOP) / 48000
    freqs, phases = 20 + 20000 * torch.rand(2, 16, 1), 6.3 * torch.rand(2, 16, 1)
    audio = 0.02 * torch.sin(2 * torch.pi * freqs * t + phases).sum(1)[None]
    frames = audio.unfold(-1, A.WINDOW, A.HOP) * torch.hann_window(A.WINDOW)
    spectrum = torch.fft.rfft(frames, dim=-1)[..., : A.BINS].transpose(-1, -2)
    magnitude = (20 * torch.log10(spectrum.abs() + A.MAGNITUDE_EPS) - A.DECODER_DB_MEAN) / A.DECODER_DB_STD
    out, _ = A.overlap_add(A.synthesize_frames(magnitude, spectrum.angle()))
    # output block k covers samples [HOP * k, HOP * (k + 1)): skip the incomplete first block
    assert_close(out[..., A.HOP:], audio[..., A.HOP: out.shape[-1]], atol=2e-4)


def test_overlap_add_streaming():
    frames = torch.randn(3, 2, 10, A.WINDOW)
    full, carry = A.overlap_add(frames)
    outputs, state = [], None
    for chunk in frames.split([1, 4, 2, 3], dim=-2):
        out, state = A.overlap_add(chunk, state)
        outputs.append(out)
    assert_close(torch.cat(outputs, -1), full)
    assert_close(state, carry)
    assert full.shape == (3, 2, 10 * A.HOP)


# ------------------------------------------------------------------------------ layers


def test_time_block_sizes():
    assert time_block_sizes(4, (0, 1, 0)) == [4, 2, 2, 1]
    assert time_block_sizes(5, (0, 1, 0, 1)) == [4, 2, 2, 1, 1]


@pytest.mark.parametrize("layer, x", [
    (CausalConv2d(4, 6, 3, padding=1), torch.randn(2, 4, 8, 12)),
    (CausalConv2d(4, 6, (2, 2), stride=(2, 2)), torch.randn(2, 4, 8, 12)),
    (BlockCausalConv2d(4, 6, 3, block_size=2, padding=1), torch.randn(2, 4, 8, 12)),
    (Pool(4, 8, (2, 2)), torch.randn(2, 4, 8, 12)),
    (Pool(4, 8, (4, 1)), torch.randn(2, 4, 8, 12)),
    (GroupNorm(16), torch.randn(2, 16, 8, 12) + 3),
])
def test_layer_streaming(layer, x):
    if isinstance(layer, Pool):
        layer.weight.data = torch.rand_like(layer.weight)  # trained pooling weights are not uniform
    full = layer(x)
    streamed = cat_outputs(chunked(lambda c, s: layer(c, state=s), x, [4, 2, 2, 4]))
    assert_close(streamed, full)


def test_group_norm_statistics_are_causal():
    norm = GroupNorm(8)
    x = torch.randn(1, 8, 4, 6)
    y = norm(x)
    # the first frame is normalized with its own statistics only
    first = x[..., :1].reshape(1, 2, -1)
    expected = (first - first.mean(-1, keepdim=True)) / torch.sqrt(first.var(-1, unbiased=False, keepdim=True) + 1e-5)
    assert_close(y[..., :1], expected.reshape(1, 8, 4, 1), atol=1e-4)


def frontends():
    silu, leaky = torch.nn.SiLU(), torch.nn.LeakyReLU(0.2)
    small = dict(multipliers=(1, 2, 4, 8), codes=(0, 1, 0), base_channels=4)
    return [
        (DownFrontend(2, layers=(2, 2, 2, 1), activation=silu, block_causal=True, **small), 16),
        (DownFrontend(2, layers=(1, 1, 1, 1), activation=silu, block_causal=True, cond_dim=8, **small), 16),
        (UpFrontend(2, layers=(1, 1, 1, 1), activation=silu, block_causal=True, cond_dim=8, **small), 32),
        (DownFrontend(6, layers=(1, 1, 1, 1, 1), multipliers=(1, 2, 4, 8, 8), codes=(0, 1, 0, 1), base_channels=4,
                      activation=leaky, final_activation=True), 64),
    ]


@pytest.mark.parametrize("frontend, freq", frontends())
def test_frontend_streaming_and_causality(frontend, freq):
    torch.manual_seed(0)
    for p in frontend.parameters():
        p.data = torch.randn_like(p) * 0.2
    is_up = isinstance(frontend, UpFrontend)
    channels = frontend.channels[-1] if is_up else frontend.conv_inp.in_channels
    frames = 7 if is_up else 28  # 7 latents
    x = torch.randn(2, channels, freq, frames)
    cond = torch.randn(2, 8) if any(hasattr(m, "cond_proj") for m in frontend.modules()) else None

    full = frontend(x, cond)
    per_latent = 1 if is_up else 4
    sizes = [3 * per_latent] + [per_latent] * 2 + [2 * per_latent]
    streamed = cat_outputs(chunked(lambda c, s: frontend(c, cond, state=s), x, sizes))
    assert_close(streamed[0], full[0], atol=1e-4, rtol=1e-3)
    assert_close(streamed[1], full[1], atol=1e-4, rtol=1e-3)

    # causality: changing the future does not change the past (at latent granularity)
    future = x.clone()
    future[..., 5 * per_latent:] = torch.randn_like(future[..., 5 * per_latent:])
    out = frontend(future, cond)[0]
    keep = out.shape[-1] * 5 // 7
    assert_close(out[..., :keep], full[0][..., :keep], atol=1e-4, rtol=1e-3)
    assert not torch.allclose(out[..., keep:], full[0][..., keep:])


@pytest.fixture(scope="module")
def autoencoder():
    torch.manual_seed(0)
    return Autoencoder().eval()


def test_autoencoder_streaming(autoencoder):
    spec = torch.randn(1, 2, A.BINS, 4 * 6)
    full = autoencoder.encode(spec, 64)
    assert full.shape == (1, 6, 64)
    assert_close(full.pow(2).mean(-1), torch.ones(1, 6), atol=1e-4)
    streamed = cat_outputs(chunked(lambda c, s: autoencoder.encode(c, 64, s), spec, [12, 4, 8]), dim=1)
    assert_close(streamed, full, atol=1e-4)

    latents = full
    features = autoencoder.condition(latents)
    noise = torch.randn(1, 2, A.BINS, 24)
    full_out = autoencoder.denoise(noise, latents, features, 1.0, 0.5)
    state_cond, state_step, outputs = {}, {}, []
    for a, b in [(0, 3), (3, 4), (4, 6)]:
        f = autoencoder.condition(latents[:, a:b], state_cond)
        outputs.append(autoencoder.denoise(noise[..., 4 * a:4 * b], latents[:, a:b], f, 1.0, 0.5, state_step))
    assert_close(torch.cat(outputs, -1), full_out, atol=1e-4)


def test_phase_estimator_streaming():
    torch.manual_seed(0)
    model = PhaseEstimator().eval()
    noise, magnitude = torch.randn(1, 4, A.BINS, 20), torch.randn(1, 2, A.BINS, 20)
    full = model(noise, magnitude)
    assert full.shape == (1, 2, A.BINS, 20)
    assert full.abs().max() <= torch.pi
    streamed = cat_outputs(chunked(lambda c, s: model(c[:, :4], c[:, 4:], s), torch.cat([noise, magnitude], 1), [12, 4, 4]))
    # phase is an angle: compare on the circle
    assert (torch.remainder(streamed - full + torch.pi, 2 * torch.pi) - torch.pi).abs().max() < 1e-3
