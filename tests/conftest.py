import contextlib
import os
from pathlib import Path

import pytest
import torch

LOCAL_CHECKPOINT = Path(__file__).resolve().parents[1] / "weights" / "audiocodex.safetensors"


def pytest_configure(config):
    config.addinivalue_line("markers", "cuda: requires a CUDA device")


@pytest.fixture(scope="session")
def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@pytest.fixture(scope="session")
def codec(device):
    """Model loaded from $AUDIOCODEX_CHECKPOINT, ./weights/audiocodex.safetensors, or the Hub."""
    from audiocodex import EncoderDecoder

    path = os.environ.get("AUDIOCODEX_CHECKPOINT") or (str(LOCAL_CHECKPOINT) if LOCAL_CHECKPOINT.exists() else None)
    try:
        return EncoderDecoder(path, device=device)
    except Exception as error:  # e.g. no network access
        pytest.skip(f"AudioCodex weights unavailable: {error}")


@pytest.fixture
def full_precision(monkeypatch):
    """Run the model in float32 (no autocast, no TF32) for exact comparisons."""
    import audiocodex.inference

    monkeypatch.setattr(audiocodex.inference, "_autocast", lambda device, dtype: contextlib.nullcontext())
    flags = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    yield
    torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = flags


def make_audio(seconds=3.0, sample_rate=48000, seed=0):
    """Stereo test signal: a few decaying harmonic notes plus a little noise."""
    g = torch.Generator().manual_seed(seed)
    t = torch.arange(int(seconds * sample_rate)) / sample_rate
    audio = torch.zeros(2, t.numel())
    for i, f0 in enumerate([220.0, 330.0, 440.0, 277.2]):
        start = i * seconds / 4
        env = torch.where(t >= start, torch.exp(-3 * (t - start)), torch.zeros_like(t))
        note = sum(torch.sin(2 * torch.pi * f0 * k * t) / k for k in range(1, 6))
        pan = torch.tensor([[0.3 + 0.15 * i], [0.9 - 0.15 * i]])
        audio += 0.15 * pan * env * note
    return audio + 0.003 * torch.randn(audio.shape, generator=g)
