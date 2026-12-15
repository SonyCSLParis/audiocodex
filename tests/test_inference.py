"""End-to-end tests of the public API (require the AudioCodex weights)."""

import math

import numpy as np
import pytest
import soundfile as sf
import torch

from audiocodex import EncoderDecoder, StreamDecoder, StreamEncoder
from conftest import make_audio

BLOCK = EncoderDecoder.block_size


def band_distance(a, b, sample_rate=48000, n_fft=4096, bands=40):
    """Mean absolute difference (dB) between the energies of log-spaced frequency bands."""
    a, b = a.float(), b.to(a.device).float()
    window = torch.hann_window(n_fft, device=a.device)
    power = lambda x: torch.stft(x.reshape(-1, x.shape[-1]), n_fft, n_fft // 4, window=window, return_complex=True).abs().pow(2)
    freqs = torch.linspace(0, sample_rate / 2, n_fft // 2 + 1, device=a.device)
    edges = torch.logspace(math.log10(40), math.log10(20000), bands + 1, device=a.device)
    filters = ((freqs >= edges[:-1, None]) & (freqs < edges[1:, None])).float()
    pa, pb = filters @ power(a), filters @ power(b)
    floor = 1e-6 * pa.mean()
    return (10 * (torch.log10(pa + floor) - torch.log10(pb + floor))).abs().mean().item()


def assert_good_reconstruction(x, y):
    """Close to the input (a 1 s time shift scores ~9 dB, noise ~19 dB)."""
    assert band_distance(x, y) < 4.0


@pytest.fixture(scope="module")
def audio():
    return make_audio()


# ----------------------------------------------------------------------------- encode


@pytest.mark.parametrize("shape, expected", [
    ((10000,), (3, 256)),
    ((1, 10000), (3, 256)),
    ((2, 10000), (3, 256)),
    ((3, 2, 10000), (3, 3, 256)),
    ((3, 1, 10000), (3, 3, 256)),
    ((2, 4096), (1, 256)),
    ((2, 4097), (2, 256)),
])
def test_encode_shapes(codec, shape, expected):
    latents = codec.encode(torch.randn(shape) * 0.1)
    assert latents.shape == expected
    assert latents.dtype == torch.float32 and latents.device.type == codec.device.type


@pytest.mark.parametrize("dim", [64, 128, 256, 512])
def test_latents_lie_on_the_sphere(codec, audio, dim):
    latents = codec.encode(audio, latent_dim=dim)
    assert latents.shape == (math.ceil(audio.shape[-1] / BLOCK), dim)
    torch.testing.assert_close(latents.pow(2).mean(-1), torch.ones(latents.shape[0], device=latents.device), atol=1e-4, rtol=0)


def test_encode_accepts_numpy_mono_and_batches(codec, audio, full_precision):
    stereo = codec.encode(audio)
    torch.testing.assert_close(codec.encode(audio.numpy()), stereo)
    # mono is duplicated to stereo
    torch.testing.assert_close(codec.encode(audio[0]), codec.encode(audio[0].expand(2, -1)))
    # batch items are independent
    batch = torch.stack([audio, audio.flip(0)])
    latents = codec.encode(batch)
    torch.testing.assert_close(latents[0], stereo, atol=1e-5, rtol=0)
    torch.testing.assert_close(latents[1], codec.encode(audio.flip(0)), atol=1e-5, rtol=0)


@pytest.mark.parametrize("dtype, scale, offset", [(np.int16, 2 ** 15, 0), (np.int32, 2 ** 31, 0), (np.uint8, 128, 128)])
def test_encode_rescales_integer_pcm(codec, audio, dtype, scale, offset, full_precision):
    pcm = np.clip(np.round(audio.numpy() * scale + offset), np.iinfo(dtype).min, np.iinfo(dtype).max).astype(dtype)
    expected = codec.encode(torch.from_numpy((pcm.astype(np.float64) - offset) / scale))
    torch.testing.assert_close(codec.encode(pcm), expected)
    torch.testing.assert_close(codec.encode(torch.from_numpy(pcm)), expected)
    with pytest.raises(TypeError, match="PCM"):
        codec.encode(pcm.astype(np.int64))


def test_encode_accepts_numpy_views(codec, audio, full_precision):
    """Flipped (negative strides) and read-only arrays are accepted."""
    flipped = audio.numpy()[::-1]
    torch.testing.assert_close(codec.encode(flipped), codec.encode(audio.flip(0)))
    frozen = audio.numpy().copy()
    frozen.setflags(write=False)
    torch.testing.assert_close(codec.encode(frozen), codec.encode(audio))


def test_encode_file(codec, audio, tmp_path):
    path = tmp_path / "audio.wav"
    sf.write(path, audio.numpy().T, 48000, subtype="FLOAT")
    torch.testing.assert_close(codec.encode(str(path)), codec.encode(audio))
    torch.testing.assert_close(codec.encode(path), codec.encode(audio))
    sf.write(tmp_path / "low.wav", audio.numpy().T, 16000, subtype="FLOAT")
    with pytest.warns(UserWarning, match="sample rate"):
        codec.encode(tmp_path / "low.wav")


def test_encode_is_causal(codec, audio):
    """Changing the audio after a block does not change the latents up to that block."""
    latents = codec.encode(audio)
    changed = audio.clone()
    changed[:, 10 * BLOCK:] = torch.randn_like(changed[:, 10 * BLOCK:]) * 0.1
    other = codec.encode(changed)
    torch.testing.assert_close(other[:10], latents[:10])
    assert not torch.allclose(other[10:], latents[10:], atol=1e-2)


@pytest.mark.parametrize("bad", [torch.zeros(3, 8192), torch.zeros(1, 1, 2, 8192), "missing.wav", [0.0] * 8192])
def test_encode_rejects_invalid_audio(codec, bad):
    with pytest.raises((ValueError, TypeError, FileNotFoundError)):
        codec.encode(bad)


def test_encode_rejects_invalid_dim(codec):
    with pytest.raises(ValueError, match="latent_dim"):
        codec.encode(torch.zeros(2, 8192), latent_dim=100)


# ----------------------------------------------------------------------------- decode


def test_decode_shapes(codec):
    torch.manual_seed(0)
    latents = codec.encode(torch.randn(3, 2, 20000) * 0.1)
    audio = codec.decode(latents)
    assert audio.shape == (3, 2, latents.shape[1] * BLOCK)
    assert audio.abs().max() <= 1.0
    assert codec.decode(latents[0]).shape == (2, latents.shape[1] * BLOCK)
    assert codec.decode(latents[0, :0]).shape == (2, 0)
    assert codec.decode(latents[0].cpu().numpy()).shape == (2, latents.shape[1] * BLOCK)


@pytest.mark.parametrize("dim", [64, 256, 512])
@pytest.mark.parametrize("steps", [1, 2, 4])
def test_reconstruction_quality(codec, audio, dim, steps):
    torch.manual_seed(0)
    x = audio.to(codec.device)
    y = codec.decode(codec.encode(x, latent_dim=dim), steps=steps)[:, : x.shape[-1]]
    assert_good_reconstruction(x, y)
    # loudness and stereo image are preserved
    rms_x, rms_y = x.pow(2).mean(-1).sqrt(), y.pow(2).mean(-1).sqrt()
    assert (20 * torch.log10(rms_y / rms_x)).abs().max() < 2.0
    assert (rms_y[0] > rms_y[1]) == (rms_x[0] > rms_x[1])


def test_reconstruction_of_a_tone(codec):
    t = torch.arange(48000 * 2) / 48000
    x = 0.3 * torch.sin(2 * torch.pi * 440 * t).expand(2, -1)
    y = codec.decode(codec.encode(x))[:, 4096:-4096].cpu()
    spectrum = torch.fft.rfft(y.mean(0) * torch.hann_window(y.shape[-1]))
    peak = spectrum.abs().argmax().item() * 48000 / y.shape[-1]
    assert abs(peak - 440) < 5


def test_decode_randomness(codec, audio):
    latents = codec.encode(audio)
    torch.manual_seed(0)
    a = codec.decode(latents)
    torch.manual_seed(0)
    b = codec.decode(latents)
    c = codec.decode(latents)
    torch.testing.assert_close(a, b)
    assert not torch.allclose(a, c)


def test_decode_rejects_invalid_input(codec):
    with pytest.raises(ValueError):
        codec.decode(torch.zeros(4, 100))
    with pytest.raises(ValueError):
        codec.decode(torch.zeros(4, 256), steps=0)
    with pytest.raises(ValueError):
        codec.decode(torch.zeros(1, 1, 4, 256))


# -------------------------------------------------------------------------- streaming


def test_stream_encoder_matches_offline(codec, audio, full_precision):
    offline = codec.encode(audio)
    encoder = codec.stream_encoder()
    assert isinstance(encoder, StreamEncoder)
    rng = np.random.default_rng(0)
    latents, position = [], 0
    for size in [0, 1, 4095, 1] + list(rng.integers(0, 20000, 100)):
        chunk = audio[:, position: position + size]
        position += chunk.shape[-1]
        out = encoder(chunk)
        assert out.shape[0] == position // BLOCK - sum(z.shape[0] for z in latents)
        latents.append(out)
    latents.append(encoder.flush())
    torch.testing.assert_close(torch.cat(latents), offline, atol=1e-5, rtol=0)


def test_stream_encoder_latency(codec, audio):
    """A latent is returned as soon as its 4096 samples have been received."""
    encoder = codec.stream_encoder()
    assert encoder(audio[:, : BLOCK - 1]).shape == (0, 256)
    assert encoder(audio[:, BLOCK - 1: BLOCK]).shape == (1, 256)
    assert encoder(audio[:, BLOCK: 3 * BLOCK + 10]).shape == (2, 256)
    assert encoder.flush().shape == (1, 256)
    assert encoder(audio[:, :BLOCK]).shape == (1, 256)  # flush resets the stream
    assert encoder.flush().shape == (0, 256)


def test_stream_encoder_reset_and_layout(codec, audio):
    encoder = codec.stream_encoder(latent_dim=128)
    first = encoder(audio[:, :20000])
    encoder.reset()
    torch.testing.assert_close(encoder(audio[:, :20000]), first)
    with pytest.raises(ValueError, match="layout"):
        encoder(audio[None, :, :100])
    with pytest.raises(RuntimeError):
        codec.stream_encoder().flush()
    with pytest.raises(ValueError, match="latent_dim"):
        codec.stream_encoder(latent_dim=32)


def test_stream_encoder_batched(codec, audio, full_precision):
    batch = torch.stack([audio, audio.flip(0), 0.5 * audio])
    encoder = codec.stream_encoder()
    latents = torch.cat([encoder(batch[..., i: i + 6000]) for i in range(0, batch.shape[-1], 6000)] + [encoder.flush()], 1)
    torch.testing.assert_close(latents, codec.encode(batch), atol=1e-5, rtol=0)


def test_stream_decoder_matches_offline(codec, audio, full_precision):
    latents = codec.encode(audio)
    torch.manual_seed(0)
    offline = codec.decode(latents)

    torch.manual_seed(0)
    decoder = codec.stream_decoder()
    assert isinstance(decoder, StreamDecoder)
    chunks, position = [], 0
    for size in [0, 1, 3, 1, 0, 5] + [1] * latents.shape[0]:
        chunk = latents[position: position + size]
        out = decoder(chunk)
        expected = chunk.shape[0] * BLOCK - (1024 if position == 0 and chunk.shape[0] else 0)
        assert out.shape == (2, expected)
        chunks.append(out)
        position += chunk.shape[0]
    tail = decoder.flush()
    assert tail.shape == (2, 1024)
    streamed = torch.cat(chunks + [tail], -1)
    assert streamed.shape == offline.shape
    torch.testing.assert_close(streamed, offline, atol=1e-3, rtol=0)


def test_stream_decoder_batched_and_reset(codec, audio):
    latents = codec.encode(torch.stack([audio, audio.flip(0)]), latent_dim=64)
    decoder = codec.stream_decoder(steps=1)
    out = decoder(latents[:, :4])
    assert out.shape == (2, 2, 4 * BLOCK - 1024)
    with pytest.raises(ValueError, match="layout"):
        decoder(latents[0, 4:])
    decoder.reset()
    assert decoder(latents[0, :2]).shape == (2, 2 * BLOCK - 1024)
    assert decoder.flush().shape == (2, 1024)
    with pytest.raises(RuntimeError):
        decoder.flush()
    with pytest.raises(ValueError):
        codec.stream_decoder(steps=0)


def test_streaming_roundtrip(codec, audio):
    """Live audio -> latents -> audio, in small chunks."""
    encoder, decoder = codec.stream_encoder(), codec.stream_decoder()
    output = [decoder(encoder(audio[:, i: i + 512])) for i in range(0, audio.shape[-1], 512)]
    output = torch.cat(output + [decoder(encoder.flush()), decoder.flush()], -1)
    assert output.shape == (2, math.ceil(audio.shape[-1] / BLOCK) * BLOCK)
    assert_good_reconstruction(audio, output[:, : audio.shape[-1]])


# ------------------------------------------------------------------------------ devices


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_half_precision_matches_cpu(codec, audio):
    """Mixed precision on GPU gives the same latents as float32 on CPU (up to rounding)."""
    if codec.device.type != "cuda":
        pytest.skip("codec is not on CUDA")
    cpu = EncoderDecoder(codec.checkpoint, device="cpu")
    audio = audio[:, :96000]
    a, b = codec.encode(audio).cpu(), cpu.encode(audio)
    cosine = torch.nn.functional.cosine_similarity(a, b, dim=-1)
    assert cosine.min() > 0.99
    torch.manual_seed(0)
    assert_good_reconstruction(audio, cpu.decode(b)[:, : audio.shape[-1]])


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires 2 CUDA devices")
def test_streaming_on_a_non_current_cuda_device(codec, audio):
    """CUDA graphs are captured and replayed on the model's device, even if it is not the current one."""
    if codec.device.type != "cuda":
        pytest.skip("codec is not on CUDA")
    device = torch.device("cuda", 1 - torch.cuda.current_device() if torch.cuda.current_device() < 2 else 0)
    other = EncoderDecoder(codec.checkpoint, device=device)
    audio = audio[:, : 8 * BLOCK]
    encoder, decoder = other.stream_encoder(), other.stream_decoder()
    latents = torch.cat([encoder(audio[:, i: i + BLOCK]) for i in range(0, audio.shape[-1], BLOCK)])
    assert encoder._graphs and encoder._captured
    torch.testing.assert_close(latents, other.encode(audio)[: latents.shape[0]], atol=2e-2, rtol=0)
    output = torch.cat([decoder(latents[i: i + 1]) for i in range(latents.shape[0])] + [decoder.flush()], -1)
    assert decoder._graphs and decoder._captured
    assert output.device == device
    assert_good_reconstruction(audio, output[:, : audio.shape[-1]])
