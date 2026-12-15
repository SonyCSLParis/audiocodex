"""Spectral analysis and synthesis.

AudioCodex works on 2048-sample Hann-windowed STFT frames with a hop of 1024
samples. Only the lowest 1024 frequency bins are modelled (the Nyquist bin is
dropped). The encoder reads a normalized dB *power* spectrogram, the decoder
predicts a normalized dB *magnitude* spectrogram, and the phase estimator
predicts the phase needed to invert it.
"""

import torch

HOP = 1024
WINDOW = 2 * HOP
BINS = HOP  # modelled frequency bins (Nyquist bin excluded)

# normalization constants (dB -> network range)
ENCODER_DB_MEAN, ENCODER_DB_STD = -25.0, 75.0
DECODER_DB_MEAN, DECODER_DB_STD = -35.0, 75.0
MAGNITUDE_EPS = 1e-5


def _hann(device):
    return torch.hann_window(WINDOW, device=device, dtype=torch.float32)


def _synthesis_window(device):
    """Hann window divided by the overlapping squared windows (perfect reconstruction)."""
    window = _hann(device)
    denominator = window.pow(2) + window.pow(2).roll(HOP)
    return window / denominator


def spectrogram(audio):
    """Encoder input features.

    Args:
        audio: waveform ``[batch, channels, samples]``.

    Returns:
        Normalized dB power spectrogram ``[batch, channels, BINS, frames]`` with
        ``frames = (samples - WINDOW) // HOP + 1``.
    """
    frames = audio.float().unfold(-1, WINDOW, HOP) * _hann(audio.device)
    power = torch.fft.rfft(frames, dim=-1)[..., :BINS].abs().pow(2)
    db = 10.0 * torch.log10(power.clamp_min(1e-10))
    return ((db - ENCODER_DB_MEAN) / ENCODER_DB_STD).transpose(-1, -2)


def synthesize_frames(magnitude, phase):
    """Turn decoder outputs into windowed time-domain frames.

    Args:
        magnitude: normalized dB magnitude ``[batch, channels, BINS, frames]``.
        phase: phase in radians ``[batch, channels, BINS, frames]``.

    Returns:
        Windowed frames ``[batch, channels, frames, WINDOW]``, ready for overlap-add.
    """
    magnitude = magnitude.float()
    phase = phase.float()
    db = magnitude * DECODER_DB_STD + DECODER_DB_MEAN
    linear = torch.pow(10.0, db / 20.0) - MAGNITUDE_EPS
    # restore the (unmodelled) Nyquist bin
    linear = torch.nn.functional.pad(linear, (0, 0, 0, 1), value=10.0 ** (DECODER_DB_MEAN / 20.0) - MAGNITUDE_EPS)
    phase = torch.nn.functional.pad(phase, (0, 0, 0, 1))
    spectrum = torch.complex(linear * torch.cos(phase), linear * torch.sin(phase)).transpose(-1, -2)
    return torch.fft.irfft(spectrum, n=WINDOW, dim=-1) * _synthesis_window(magnitude.device)


def overlap_add(frames, carry=None):
    """Overlap-add windowed frames with a 50% overlap.

    Each frame contributes its first half to its own hop-sized block and its second
    half to the next block, so ``T`` frames complete ``T`` blocks of ``HOP`` samples
    given the second half of the previous frame (``carry``).

    Args:
        frames: ``[..., frames, WINDOW]``.
        carry: second half of the previous frame ``[..., HOP]`` (zeros if ``None``).

    Returns:
        ``(audio, carry)`` with ``audio`` of shape ``[..., frames * HOP]`` and the
        new carry ``[..., HOP]``.
    """
    first, second = frames[..., :HOP], frames[..., HOP:]
    if carry is None:
        carry = torch.zeros_like(second[..., 0, :])
    previous = torch.cat([carry.unsqueeze(-2), second[..., :-1, :]], dim=-2)
    audio = (first + previous).flatten(-2)
    return audio, second[..., -1, :]
