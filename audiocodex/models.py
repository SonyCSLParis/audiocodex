"""AudioCodex networks: spectrogram autoencoder and phase estimator."""

import torch
import torch.nn as nn

from .audio import BINS
from .layers import DownFrontend, UpFrontend
from .transformer import Transformer

LATENT_DIMS = (64, 128, 256, 512)  # available bottleneck sizes (nested heads of one model)
FRAMES_PER_LATENT = 4  # STFT frames summarized by each latent vector


def _timestep_embedding(t, dim=512, max_positions=10000):
    freqs = (1.0 / max_positions) ** (torch.arange(dim // 2, device=t.device, dtype=torch.float32) / (dim // 2 - 1))
    x = t[:, None] * freqs.to(t.dtype)[None]
    return torch.cat([torch.sin(x), torch.cos(x)], dim=-1)


class Autoencoder(nn.Module):
    """Spectrogram autoencoder with a hyperspherical bottleneck and a flow-matching decoder.

    * Encoder: a causal convolutional frontend compresses each group of 4 STFT frames into
      64 tokens, and a transformer pools them into one latent vector of unit RMS.
    * Decoder: a transformer and a causal convolutional frontend expand each latent into
      multi-resolution conditioning features, which a conditional U-Net uses to turn noise
      into a magnitude spectrogram in a few sampling steps.
    """

    dim = 512
    summary_tokens = 8
    freq_tokens = BINS // 16
    layer_kwargs = dict(
        multipliers=(1, 2, 4, 8), codes=(0, 1, 0), activation=nn.SiLU(), block_causal=True
    )

    def __init__(self):
        super().__init__()
        dim, tokens = self.dim, self.summary_tokens + self.freq_tokens

        # encoder
        self.frontend_encoder_down = DownFrontend(2, layers=(2, 2, 2, 1), **self.layer_kwargs)
        self.linear_encoder = nn.Linear(dim, dim)
        self.summary_embeddings = nn.Parameter(torch.zeros(1, self.summary_tokens, dim))
        self.encoder = Transformer(tokens, dim)
        self.patch2lat_encoder = nn.ModuleDict({str(d): nn.Linear(dim * self.summary_tokens, d) for d in LATENT_DIMS})

        # decoder conditioning
        self.linear_pre_decoder_latent = nn.ModuleDict(
            {str(d): nn.Sequential(nn.Linear(d, dim * self.summary_tokens)) for d in LATENT_DIMS}
        )
        self.mask_embeddings = nn.Parameter(torch.zeros(1, self.freq_tokens, dim))
        self.pre_decoder = Transformer(tokens, dim)
        self.frontend_pre_decoder_up = UpFrontend(None, layers=(3, 3, 3, 1), **self.layer_kwargs)

        # flow-matching decoder
        self.emb_proj = nn.Sequential(
            nn.Linear(3 * dim, dim), nn.SiLU(), nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim), nn.SiLU()
        )
        self.emb_proj_for_latent = nn.Sequential(
            nn.Linear(3 * dim, dim), nn.SiLU(), nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim)
        )
        self.cond_emb = nn.Embedding(3, dim)
        self.linear_decoder_latent = nn.ModuleDict({str(d): nn.Linear(d, dim * self.summary_tokens) for d in LATENT_DIMS})
        self.frontend_decoder_down = DownFrontend(2, layers=(3, 3, 3, 1), cond_dim=dim, **self.layer_kwargs)
        self.decoder = Transformer(tokens, dim)
        self.frontend_decoder_up = UpFrontend(2, layers=(3, 3, 3, 1), cond_dim=dim, **self.layer_kwargs)

    def encode(self, spec, latent_dim=256, state=None):
        """``[batch, 2, BINS, 4 * frames]`` encoder spectrogram -> ``[batch, frames, latent_dim]``."""
        x = self.frontend_encoder_down(spec, state=state)[0]
        b, _, f, t = x.shape
        x = self.linear_encoder(x.permute(0, 3, 2, 1)).reshape(b * t, f, self.dim)
        x = self.encoder(x, self.summary_embeddings.expand(b * t, -1, -1))
        x = self.patch2lat_encoder[str(latent_dim)](x[:, -self.summary_tokens:].reshape(b * t, -1))
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5)
        return x.reshape(b, t, latent_dim)

    def condition(self, latents, state=None):
        """Decoder conditioning features of ``[batch, frames, latent_dim]`` latents."""
        b, t, d = latents.shape
        x = self.linear_pre_decoder_latent[str(d)](latents).reshape(b * t, self.summary_tokens, self.dim)
        x = self.pre_decoder(x, self.mask_embeddings.expand(b * t, -1, -1))[:, -self.freq_tokens:]
        x = x.reshape(b, t, self.freq_tokens, self.dim).permute(0, 3, 2, 1)
        return self.frontend_pre_decoder_up(x, state=state)[1]

    def denoise(self, x, latents, features, t, t_next, state=None):
        """One flow-matching step from noise level ``t`` to ``t_next`` (1 = noise, 0 = data)."""
        b, frames, d = latents.shape
        t_now = torch.full((b,), t, device=x.device, dtype=torch.float32)
        t_step = torch.full((b,), t - t_next, device=x.device, dtype=torch.float32)
        mode = self.cond_emb(torch.zeros(b, dtype=torch.long, device=x.device))  # CFG-distilled mode
        emb = torch.cat([_timestep_embedding(2.0 * t_now - 1.0), _timestep_embedding(2.0 * t_step - 1.0), mode], dim=-1)
        cond, cond_latent = self.emb_proj(emb), self.emb_proj_for_latent(emb)

        latents = self.linear_decoder_latent[str(d)](latents).reshape(b * frames, self.summary_tokens, self.dim)
        latents = latents + cond_latent.repeat_interleave(frames, dim=0)[:, None]

        h, skips = self.frontend_decoder_down(x, cond, features, state=state)
        h = self.decoder(h.permute(0, 3, 2, 1).reshape(b * frames, self.freq_tokens, self.dim), latents)
        h = h[:, : self.freq_tokens].reshape(b, frames, self.freq_tokens, self.dim).permute(0, 3, 2, 1)
        prediction = self.frontend_decoder_up(h, cond, skips, state=state)[0]

        velocity = (x - prediction) / max(t, 0.05)
        return x - (t - t_next) * velocity


class PhaseEstimator(nn.Module):
    """Causal U-Net predicting the STFT phase of a magnitude spectrogram (from noise)."""

    noise_channels = 4

    def __init__(self):
        super().__init__()
        kwargs = dict(
            layers=(3, 3, 3, 3, 3), multipliers=(1, 2, 4, 8, 8), codes=(0, 1, 0, 1),
            activation=nn.LeakyReLU(0.2), final_activation=True,
        )
        self.frontend_decoder_down = DownFrontend(self.noise_channels + 2, **kwargs)
        self.frontend_decoder_up = UpFrontend(4, **kwargs)

    def forward(self, noise, magnitude, state=None):
        """``[batch, 2, BINS, frames]`` normalized magnitude -> phase in radians, same shape."""
        x = torch.cat([noise, magnitude.to(noise.dtype)], dim=1)
        x, skips = self.frontend_decoder_down(x, state=state)
        x = self.frontend_decoder_up(x, skips=skips, state=state)[0].float()
        return torch.atan2(x[:, 1::2], x[:, 0::2])
