"""Encoding and decoding, offline and streaming."""

import contextlib
import os
import warnings

import numpy as np
import torch

from .audio import HOP, overlap_add, spectrogram, synthesize_frames
from .models import FRAMES_PER_LATENT, LATENT_DIMS, Autoencoder, PhaseEstimator
from .weights import build, checkpoint_path, load_weights

SAMPLE_RATES = (44100, 48000)
BLOCK = FRAMES_PER_LATENT * HOP  # samples per latent vector
WARMUP = 3  # latents of silence used to initialize the causal state of every stream
CHUNK = 64  # latents per forward pass (per batch item) when processing long inputs
GRAPH_STEPS = 4  # on CUDA, up to this many new latents per call are processed by a CUDA graph


class EncoderDecoder:
    """AudioCodex: a streaming autoencoder for 44.1/48 kHz stereo audio.

    Every 4096 audio samples are encoded into one latent vector (256 channels by default,
    with unit RMS). Encoding is causal and decoding generates audio with a few steps of
    a flow-matching model, so both can run in real time on a stream (see
    :meth:`stream_encoder` and :meth:`stream_decoder`).

    Args:
        checkpoint: path to a ``.safetensors`` checkpoint. By default, the weights are
            downloaded from the Hugging Face Hub on first use.
        device: torch device (default: CUDA if available, else CPU).
    """

    block_size = BLOCK
    sample_rates = SAMPLE_RATES
    latent_dims = LATENT_DIMS

    def __init__(self, checkpoint=None, device=None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.autoencoder = build(Autoencoder, self.device)
        self.phase_estimator = build(PhaseEstimator, self.device)
        self.checkpoint = checkpoint_path(checkpoint)
        load_weights(
            self.checkpoint,
            {"autoencoder": self.autoencoder, "phase_estimator": self.phase_estimator},
            self.device,
        )
        self._silence = {}

    # ------------------------------------------------------------------ offline

    def encode(self, audio, latent_dim=256):
        """Encode audio into latents.

        Args:
            audio: path to an audio file, or waveform (numpy array or torch tensor) of shape
                ``[samples]``, ``[channels, samples]`` or ``[batch, channels, samples]``
                (mono is upmixed to stereo). Float samples are expected in [-1, 1];
                integer PCM (e.g. int16) is rescaled.
            latent_dim: number of latent channels: 64, 128, 256 or 512.

        Returns:
            Latents of shape ``[frames, latent_dim]`` (or ``[batch, frames, latent_dim]``),
            with ``frames = ceil(samples / 4096)``.
        """
        encoder = StreamEncoder(self, latent_dim, graphs=False)
        latents = encoder(audio)
        return torch.cat([latents, encoder.flush()], dim=-2)

    def decode(self, latents, steps=2):
        """Decode latents into stereo audio.

        Args:
            latents: ``[frames, latent_dim]`` or ``[batch, frames, latent_dim]``.
            steps: number of sampling steps (more steps: slightly higher quality, slower).

        Returns:
            Waveform of shape ``[2, frames * 4096]`` (or ``[batch, 2, frames * 4096]``).
        """
        decoder = StreamDecoder(self, steps, graphs=False)
        audio = decoder(latents)
        return torch.cat([audio, decoder.flush()], dim=-1)

    # ---------------------------------------------------------------- streaming

    def stream_encoder(self, latent_dim=256):
        """Create a :class:`StreamEncoder` turning audio chunks into latents as they arrive."""
        return StreamEncoder(self, latent_dim)

    def stream_decoder(self, steps=2):
        """Create a :class:`StreamDecoder` turning latents into audio chunks as they arrive."""
        return StreamDecoder(self, steps)

    # ---------------------------------------------------------------- internals

    def _chunk(self, batch_size):
        return max(1, CHUNK // batch_size)

    @torch.no_grad()
    def _encode(self, audio, latent_dim, state):
        """``[batch, 2, n * BLOCK + HOP]`` -> ``[batch, n, latent_dim]``, updating ``state``."""
        with _autocast(self.device, torch.float16):
            return self.autoencoder.encode(spectrogram(audio), latent_dim, state["encoder"]).float()

    @torch.no_grad()
    def _decode(self, latents, flow_noise, phase_noise, steps, state):
        """``[batch, n, latent_dim]`` -> ``[batch, 2, n * BLOCK]``, updating ``state``."""
        x = flow_noise
        with _autocast(self.device, torch.float16):
            features = self.autoencoder.condition(latents, state["condition"])
            for k in range(steps):
                x = self.autoencoder.denoise(x, latents, features, 1 - k / steps, 1 - (k + 1) / steps, state["steps"][k])
        x = x.float()
        with _autocast(self.device, torch.bfloat16):
            phase = self.phase_estimator(phase_noise, x, state["phase"])
        audio, state["carry"] = overlap_add(synthesize_frames(x, phase), state.get("carry"))
        return audio.clamp(-1.0, 1.0)

    def _noise(self, batch_size, frames):
        """Decoder noise, drawn latent by latent so that results do not depend on chunking."""
        flow, phase = [], []
        for _ in range(frames):
            flow.append(torch.randn(batch_size, 2, HOP, FRAMES_PER_LATENT, device=self.device))
            phase.append(torch.randn(batch_size, PhaseEstimator.noise_channels, HOP, FRAMES_PER_LATENT, device=self.device))
        return torch.cat(flow, -1), torch.cat(phase, -1)

    def _silent_latents(self, latent_dim):
        """Latents of the silent warm-up prefix (what the encoder sees before a stream starts)."""
        if latent_dim not in self._silence:
            audio = torch.zeros(1, 2, WARMUP * BLOCK + HOP, device=self.device)
            self._silence[latent_dim] = self._encode(audio, latent_dim, {"encoder": {}})
        return self._silence[latent_dim]


class _Stream:
    """Shared machinery of the streaming encoder and decoder."""

    def __init__(self, codec, graphs):
        self.codec = codec
        self._graphs = graphs and codec.device.type == "cuda"
        self._captured = {}  # CUDA graphs by input layout (reusable across streams)
        self.reset()

    def reset(self):
        """Start a new stream."""
        self._state = None
        self._unbatched = None
        self._layout = None

    def _check_layout(self, layout, unbatched):
        if self._layout is not None and (layout, unbatched) != self._layout:
            raise ValueError("the input layout cannot change during a stream; call reset() first")
        self._layout, self._unbatched = (layout, unbatched), unbatched

    def _step(self, fn, *inputs):
        """Run ``fn(*inputs, state)`` on a single latent frame, through a CUDA graph if possible."""
        if self._graphs and self._layout not in self._captured:
            try:
                self._captured[self._layout] = _CudaGraph(fn, inputs, self._state)
            except Exception as error:  # pragma: no cover - depends on the CUDA setup
                warnings.warn(f"CUDA graph capture failed ({error}); streaming without CUDA graphs")
                self._graphs = False
        if self._graphs:
            output, self._state = self._captured[self._layout](inputs, self._state)
            return output
        return fn(*inputs, self._state)


class StreamEncoder(_Stream):
    """Causal streaming encoder (create it with :meth:`EncoderDecoder.stream_encoder`).

    Feed audio chunks of any length; each call returns the latents of all the 4096-sample
    blocks completed so far (possibly none). A latent only depends on its own block and
    on the past, so it is available as soon as its block has been received. The result
    is identical to offline encoding.
    """

    def __init__(self, codec, latent_dim=256, graphs=True):
        if latent_dim not in LATENT_DIMS:
            raise ValueError(f"latent_dim must be one of {LATENT_DIMS}, got {latent_dim}")
        self.latent_dim = latent_dim
        super().__init__(codec, graphs)

    def reset(self):
        """Start a new stream."""
        super().reset()
        self._buffer = None

    def __call__(self, audio):
        """Encode a chunk of audio.

        Args:
            audio: waveform chunk (numpy array or torch tensor) of shape ``[samples]``,
                ``[channels, samples]`` or ``[batch, channels, samples]``, or the path of an
                audio file. The layout must stay the same during a stream. Float samples
                are expected in [-1, 1]; integer PCM (e.g. int16) is rescaled.

        Returns:
            Latents of the newly completed blocks, ``[frames, latent_dim]`` (or
            ``[batch, frames, latent_dim]``).
        """
        audio = self._prepare(audio)
        self._buffer = torch.cat([self._buffer, audio], dim=-1)
        return self._encode_blocks((self._buffer.shape[-1] - HOP) // BLOCK)

    def flush(self):
        """Encode the last incomplete block (zero-padded), then reset the stream.

        Returns:
            The remaining latents (zero or one frame).
        """
        if self._buffer is None:
            raise RuntimeError("flush() called before any audio was encoded")
        remainder = self._buffer.shape[-1] - HOP
        if remainder > 0:
            self._buffer = torch.nn.functional.pad(self._buffer, (0, BLOCK - remainder))
        latents = self._encode_blocks(self._buffer.shape[-1] // BLOCK)
        self.reset()
        return latents

    def _encode(self, audio, state):
        return self.codec._encode(audio, self.latent_dim, state)

    def _encode_blocks(self, n):
        chunks = [self._buffer.new_zeros(self._buffer.shape[0], 0, self.latent_dim)]
        while n > 0:
            if self._graphs and n <= GRAPH_STEPS:
                m, latents = 1, self._step(self._encode, self._buffer[..., : BLOCK + HOP])
            else:
                m = min(n, self.codec._chunk(self._buffer.shape[0]))
                latents = self._encode(self._buffer[..., : m * BLOCK + HOP], self._state)
            chunks.append(latents)
            self._buffer = self._buffer[..., m * BLOCK:]
            n -= m
        latents = torch.cat(chunks, dim=1)
        return latents[0] if self._unbatched else latents

    def _prepare(self, audio):
        if isinstance(audio, (str, os.PathLike)):
            audio = _load(audio)
        audio = _as_tensor(audio, self.codec.device, pcm=True)
        unbatched = audio.dim() < 3
        if audio.dim() == 1:
            audio = audio[None]
        if audio.dim() == 2:
            audio = audio[None]
        if audio.dim() != 3:
            raise ValueError(f"expected [samples], [channels, samples] or [batch, channels, samples], got {tuple(audio.shape)}")
        if audio.shape[1] == 1:
            audio = audio.expand(-1, 2, -1)
        if audio.shape[1] != 2:
            raise ValueError(f"expected mono or stereo audio, got {audio.shape[1]} channels")
        self._check_layout(audio.shape[0], unbatched)

        if self._state is None:  # start of a stream: warm up on silence
            self._state = {"encoder": {}}
            self._buffer = audio.new_zeros(audio.shape[0], 2, WARMUP * BLOCK + HOP)
            self._encode(self._buffer, self._state)
            self._buffer = self._buffer[..., WARMUP * BLOCK:]
        return audio


class StreamDecoder(_Stream):
    """Streaming decoder (create it with :meth:`EncoderDecoder.stream_decoder`).

    Feed latents as they arrive; each call returns the corresponding audio. Overlap-add
    synthesis delays the output by 1024 samples: the first call returns 1024 samples fewer
    than ``4096 * frames``, and :meth:`flush` returns the last 1024 samples. The
    concatenated output is identical to offline decoding (given the same random seed).
    """

    def __init__(self, codec, steps=2, graphs=True):
        if not isinstance(steps, int) or steps < 1:
            raise ValueError(f"steps must be a positive integer, got {steps}")
        self.steps = steps
        super().__init__(codec, graphs)

    def reset(self):
        """Start a new stream."""
        super().reset()
        self._trim = HOP  # the first HOP output samples precede the stream (overlap-add delay)

    def __call__(self, latents):
        """Decode latents.

        Args:
            latents: ``[frames, latent_dim]`` or ``[batch, frames, latent_dim]``.

        Returns:
            Audio ``[2, samples]`` (or ``[batch, 2, samples]``).
        """
        latents = self._prepare(latents)
        b, n, _ = latents.shape
        chunks = [latents.new_zeros(b, 2, 0)]
        i = 0
        while i < n:
            m = 1 if self._graphs and n <= GRAPH_STEPS else min(n - i, self.codec._chunk(b))
            flow, phase = self.codec._noise(b, m)
            if m == 1 and self._graphs:
                chunks.append(self._step(self._decode, latents[:, i:i + 1], flow, phase))
            else:
                chunks.append(self._decode(latents[:, i:i + m], flow, phase, self._state))
            i += m
        audio = self._trim_start(torch.cat(chunks, dim=-1))
        return audio[0] if self._unbatched else audio

    def flush(self):
        """Return the last 1024 samples of the stream, then reset it."""
        if self._state is None:
            raise RuntimeError("flush() called before any latents were decoded")
        audio = self._trim_start(self._state["carry"].clamp(-1.0, 1.0))
        audio = audio[0] if self._unbatched else audio
        self.reset()
        return audio

    def _decode(self, latents, flow, phase, state):
        return self.codec._decode(latents, flow, phase, self.steps, state)

    def _trim_start(self, audio):
        trim = min(self._trim, audio.shape[-1])
        self._trim -= trim
        return audio[..., trim:]

    def _prepare(self, latents):
        latents = _as_tensor(latents, self.codec.device)
        unbatched = latents.dim() == 2
        if unbatched:
            latents = latents[None]
        if latents.dim() != 3 or latents.shape[-1] not in LATENT_DIMS:
            raise ValueError(f"expected latents of shape [frames, dim] or [batch, frames, dim] with dim in {LATENT_DIMS}, got {tuple(latents.shape)}")
        b, _, dim = latents.shape
        self._check_layout((b, dim), unbatched)

        if self._state is None:  # start of a stream: warm up on the latents of silence
            self._state = {"condition": {}, "steps": [{} for _ in range(self.steps)], "phase": {}}
            silence = self.codec._silent_latents(dim).expand(b, -1, -1)
            self._decode(silence, *self.codec._noise(b, WARMUP), self._state)
        return latents


class _CudaGraph:
    """CUDA graph of a fixed-shape streaming step ``fn(*inputs, state) -> output``.

    Streaming processes one latent frame at a time: the many small kernels of a step make
    it launch-bound, and replaying a captured graph removes this overhead. ``state`` is a
    tree of dicts/lists/tuples of tensors that ``fn`` updates by replacing its entries.
    """

    def __init__(self, fn, inputs, state):
        # The model may live on a device other than the current one (e.g. cuda:1): capture
        # and replay on that device, with a capture stream of that device.
        self.device = inputs[0].device
        with torch.cuda.device(self.device):
            self.inputs = [x.clone() for x in inputs]
            self.state_in = _tree_map(state, torch.clone)
            side = torch.cuda.Stream(self.device)
            side.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(side):  # warm-up: lazy initializations must not be captured
                for _ in range(2):
                    fn(*self.inputs, _tree_map(self.state_in))
            torch.cuda.current_stream(self.device).wait_stream(side)
            self.graph = torch.cuda.CUDAGraph()
            self.state_out = _tree_map(self.state_in)
            with torch.cuda.graph(self.graph, stream=side):
                self.output = fn(*self.inputs, self.state_out)

    def __call__(self, inputs, state):
        with torch.cuda.device(self.device):
            for static, x in zip(self.inputs, inputs):
                static.copy_(x)
            torch._foreach_copy_(_leaves(self.state_in), _leaves(state, self.state_in))
            self.graph.replay()
            return self.output.clone(), _tree_map(self.state_out)


def _tree_map(tree, fn=None):
    """Copy the containers of a tree of tensors, applying ``fn`` to the tensors."""
    if isinstance(tree, dict):
        return {k: _tree_map(v, fn) for k, v in tree.items()}
    if isinstance(tree, (list, tuple)):
        return type(tree)(_tree_map(v, fn) for v in tree)
    return fn(tree) if fn is not None else tree


def _leaves(tree, like=None):
    """Tensors of a tree, in the order of the (identically structured) tree ``like``."""
    like = tree if like is None else like
    if isinstance(like, dict):
        return [x for k in like for x in _leaves(tree[k], like[k])]
    if isinstance(like, (list, tuple)):
        return [x for t, l in zip(tree, like) for x in _leaves(t, l)]
    return [tree]


def _autocast(device, dtype):
    if device.type == "cuda":
        return torch.autocast("cuda", dtype=dtype, cache_enabled=False)
    return contextlib.nullcontext()


def _as_tensor(x, device, pcm=False):
    """Float32 tensor on ``device``; with ``pcm``, integer PCM audio is rescaled to [-1, 1]."""
    if isinstance(x, np.ndarray):
        x = torch.from_numpy(np.require(x, requirements=["C", "W"]))  # copies flipped or read-only arrays
    if not torch.is_tensor(x):
        raise TypeError(f"expected a numpy array or torch tensor, got {type(x).__name__}")
    if pcm and not x.is_floating_point():
        if x.dtype == torch.uint8:  # 8-bit PCM is unsigned
            x = (x.to(torch.float32) - 128) / 128
        elif x.dtype in (torch.int8, torch.int16, torch.int32):
            x = x.to(torch.float32) / -torch.iinfo(x.dtype).min
        else:
            raise TypeError(f"expected float audio, or 8/16/32-bit integer PCM, got {x.dtype}")
    return x.to(device=device, dtype=torch.float32)


def _load(path):
    import soundfile as sf

    if not os.path.isfile(path):
        raise FileNotFoundError(f"audio file not found: {path}")
    audio, sample_rate = sf.read(path, dtype="float32", always_2d=True)
    if sample_rate not in SAMPLE_RATES:
        warnings.warn(f"{path} has a sample rate of {sample_rate} Hz: AudioCodex works at 44.1 or 48 kHz, consider resampling")
    return audio.T
