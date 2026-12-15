"""Transformer operating on the tokens of a single latent frame (no attention across time)."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class Norm(nn.Module):
    """Parameter-free LayerNorm (or RMSNorm) followed by a learned gain ``g``."""

    def __init__(self, dim, rms=False):
        super().__init__()
        self.rms = rms
        self.g = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        shape = (x.shape[-1],)
        y = F.rms_norm(x.float(), shape, eps=1e-4) if self.rms else F.layer_norm(x.float(), shape, eps=1e-4)
        return y.type_as(x) * self.g.type_as(x)


class PreNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.norm = Norm(dim)

    def forward(self, x):
        return self.norm(x)


class MultiHeadAttention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.to_qkv = nn.Linear(dim, dim * 3, bias=False)
        self.to_out = nn.Linear(dim, dim, bias=False)
        self.q_norm = Norm(dim // heads, rms=True)
        self.k_norm = Norm(dim // heads, rms=True)

    def forward(self, x):
        b, n, d = x.shape
        q, k, v = (t.view(b, n, self.heads, -1).transpose(1, 2) for t in self.to_qkv(x).chunk(3, dim=-1))
        out = F.scaled_dot_product_attention(self.q_norm(q), self.k_norm(k), v)
        return self.to_out(out.transpose(1, 2).reshape(b, n, d))


class Attention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.mha = MultiHeadAttention(dim, heads)
        self.norm_in = PreNorm(dim)

    def forward(self, x):
        return x + self.mha(self.norm_in(x))


class SwiGLU(nn.Module):
    def __init__(self, dim, mult):
        super().__init__()
        self.to_mlp = nn.Linear(dim, dim * mult, bias=False)
        self.to_out = nn.Linear(dim * mult // 2, dim, bias=False)

    def forward(self, x):
        gate, value = self.to_mlp(x).chunk(2, dim=-1)
        return self.to_out(F.silu(gate) * value)


class MLP(nn.Module):
    def __init__(self, dim, mult):
        super().__init__()
        self.ff = SwiGLU(dim, mult)
        self.norm_in = PreNorm(dim)

    def forward(self, x):
        return x + self.ff(self.norm_in(x))


class Block(nn.Module):
    def __init__(self, dim, heads, mlp_mult):
        super().__init__()
        self.attn = Attention(dim, heads)
        self.mlp = MLP(dim, mlp_mult)

    def forward(self, x):
        return self.mlp(self.attn(x))


class Transformer(nn.Module):
    """Pre-norm transformer with learned positional embeddings.

    The input tokens ``x`` and the extra tokens ``extra`` are concatenated along the
    sequence axis before being processed.
    """

    def __init__(self, length, dim=512, num_layers=12, heads=4, mlp_mult=4):
        super().__init__()
        self.pe = nn.Parameter(torch.zeros(1, length, dim))
        self.norm_input = PreNorm(dim)
        self.norm_output = PreNorm(dim)
        self.layers = nn.ModuleList([Block(dim, heads, mlp_mult) for _ in range(num_layers)])

    def forward(self, x, extra):
        x = torch.cat([x, extra], dim=-2)
        x = self.norm_input(x + self.pe[:, : x.shape[-2]])
        for layer in self.layers:
            x = layer(x)
        return self.norm_output(x)
