![AudioCodex](audiocodex.png)

# AudioCodex

**AudioCodex** is a streaming autoencoder for 44.1/48 kHz stereo audio (music, speech and general sounds).
Every **4096 samples** become **one latent vector** with 256 channels (32× compression, ~11.7 latents per second at 48 kHz).

* **Streaming**: the encoder is causal with no lookahead, and both encoder and decoder run faster than real time on a GPU.
* **Generative decoding**: a flow-matching decoder produces high-quality audio in 2 steps.
* **Well-behaved latents**: each latent vector has unit RMS, ideal for downstream generative models.

📄 Paper: [AudioCodex: Streaming Autoencoders for Live Audio](https://arxiv.org/abs/2611.12375) (ISMIR 2026)

## Installation

```bash
pip install git+https://github.com/SonyCSLParis/audiocodex
```

The weights are downloaded from Hugging Face on first use.

## Usage

```python
from audiocodex import EncoderDecoder

codec = EncoderDecoder()

latents = codec.encode("song.wav")   # [frames, 256]
audio = codec.decode(latents)        # [2, frames * 4096]
```

`encode` accepts a file path, or a NumPy array / PyTorch tensor of shape `[samples]`, `[channels, samples]` or `[batch, channels, samples]` (mono is upmixed to stereo), at 44.1 or 48 kHz.
Float samples should be in [-1, 1]; integer PCM (e.g. int16) is rescaled automatically.
It returns `ceil(samples / 4096)` latent frames, so crop the decoded audio to the original length if needed.

| Argument | Default | |
|:--|:--|:--|
| `encode(..., latent_dim)` | `256` | Latent channels: `64`, `128`, `256` or `512` (a single model with nested bottlenecks). |
| `decode(..., steps)` | `2` | Sampling steps: `1` is faster, more steps are slightly better. |

Decoding is generative: call `torch.manual_seed` first for reproducible outputs.

## Streaming

```python
encoder = codec.stream_encoder()
decoder = codec.stream_decoder()

for chunk in stream:              # audio chunks of any length, [2, samples]
    latents = encoder(chunk)      # latents of the completed 4096-sample blocks
    audio = decoder(latents)      # corresponding audio
```

* A latent is returned as soon as its 4096-sample block is complete.
* The decoder delays the audio by 1024 samples (overlap-add): its first output is 1024 samples shorter.
* At the end of a stream, `encoder.flush()` encodes the last partial block and `decoder.flush()` returns the last 1024 samples.
  Use `reset()` to start a new stream.

Streaming gives the same result as offline processing (up to floating-point rounding).
The first call of a stream is slower, as it initializes the model state.

## Citation

```bibtex
@inproceedings{pasini2026audiocodex,
  title     = {AudioCodex: Streaming Autoencoders for Live Audio},
  author    = {Marco Pasini and Javier Nistal and Cyran Aouameur and Stefan Lattner and Gy{\"o}rgy Fazekas},
  booktitle = {Proceedings of the 27th International Society for Music Information Retrieval Conference (ISMIR)},
  year      = {2026},
  address   = {Abu Dhabi, United Arab Emirates},
  publisher = {ISMIR},
}
```

## License

This library is released under the CC BY-NC 4.0 license. Please refer to the LICENSE file for more details.
To obtain a **commercial license**, please contact [music@csl.sony.fr](mailto:music@csl.sony.fr).
