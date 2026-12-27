"""
Diffusion transformer over patches of a flat latent, conditioned on the diffusion
step with adaLN-Zero (Peebles & Xie, arXiv 2212.09748).

Attribute names of layers with weights are part of the checkpoint format.
"""
import math

import torch
from torch import nn


def sin_cos(position: torch.Tensor, frequency: torch.Tensor):
    """Sine and cosine of every position at every frequency, each [N, F]."""
    angle = position.unsqueeze(1) * frequency
    return angle.sin(), angle.cos()


def small_normal_(linear: nn.Linear) -> None:
    nn.init.normal_(linear.weight, std=0.02)


def zero_(linear: nn.Linear) -> None:
    nn.init.zeros_(linear.weight)
    nn.init.zeros_(linear.bias)


class StepEmbedding(nn.Module):
    """Diffusion step -> conditioning vector: sinusoidal features, then a 2-layer MLP."""

    def __init__(self, width: int, num_features: int = 256):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(num_features, width), nn.SiLU(), nn.Linear(width, width))
        k = torch.arange(num_features // 2)
        self.register_buffer("freqs", (-math.log(10000) * k / len(k)).exp())

    def forward(self, step: torch.Tensor) -> torch.Tensor:
        sin, cos = sin_cos(step.float(), self.freqs)
        return self.mlp(torch.cat((cos, sin), dim=1))


class AdaptiveNorm(nn.Module):
    """LayerNorm whose shift and scale are given per sample instead of learned."""

    def __init__(self, width: int):
        super().__init__()
        self.norm = nn.LayerNorm(width, eps=1e-6, elementwise_affine=False)

    def forward(self, tokens: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        return self.norm(tokens) * (scale + 1) + shift


def conditioning(width: int, num_outputs: int) -> nn.Sequential:
    """Maps the step embedding to `num_outputs` vectors (shifts, scales, gates)."""
    return nn.Sequential(nn.SiLU(), nn.Linear(width, num_outputs * width))


class Block(nn.Module):
    """Self-attention and MLP, each with adaptive norm and a gated residual."""

    def __init__(self, width: int, num_heads: int, mlp_ratio: float, dropout: float):
        super().__init__()
        inner = int(width * mlp_ratio)
        self.attn_norm, self.mlp_norm = AdaptiveNorm(width), AdaptiveNorm(width)
        self.attn = nn.MultiheadAttention(width, num_heads, dropout=dropout, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(width, inner), nn.GELU(), nn.Linear(inner, width))
        self.adaLN_modulation = conditioning(width, 6)

    def forward(self, tokens: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        # Six [B, 1, width] vectors: (shift, scale, gate) for attention, then for the MLP.
        a_shift, a_scale, a_gate, m_shift, m_scale, m_gate = self.adaLN_modulation(cond)[:, None].chunk(6, dim=-1)
        h = self.attn_norm(tokens, a_shift, a_scale)
        tokens = tokens + a_gate * self.attn(h, h, h)[0]
        return tokens + m_gate * self.mlp(self.mlp_norm(tokens, m_shift, m_scale))


class OutputHead(nn.Module):
    """Tokens -> patches, with a last adaptive norm."""

    def __init__(self, width: int, patch_size: int):
        super().__init__()
        self.norm = AdaptiveNorm(width)
        self.linear = nn.Linear(width, patch_size)
        self.adaLN_modulation = conditioning(width, 2)

    def forward(self, tokens: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        shift, scale = self.adaLN_modulation(cond)[:, None].chunk(2, dim=-1)
        return self.linear(self.norm(tokens, shift, scale))


class DiTDenoiser(nn.Module):
    """
    Denoiser for latents of length `input_len`: the latent is cut into tokens of
    `patch_size` values, which run through `num_layers` blocks and are projected
    back to the same flat shape.
    """

    def __init__(self, input_len: int, patch_size: int = 16, embed_dim: int = 1024, num_layers: int = 8,
                 num_heads: int = 8, mlp_ratio: float = 4.0, dropout: float = 0.0):
        super().__init__()
        if input_len % patch_size:
            raise ValueError(f"patch_size ({patch_size}) must divide input_len ({input_len}).")
        self.patch_size = patch_size
        self.time_embedder = StepEmbedding(embed_dim)
        self.input_proj = nn.Linear(patch_size, embed_dim)
        self.blocks = nn.ModuleList(Block(embed_dim, num_heads, mlp_ratio, dropout) for _ in range(num_layers))
        self.final_layer = OutputHead(embed_dim, patch_size)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Every block starts as the identity and the output as zero (adaLN-Zero)."""
        linears = [m for m in self.modules() if isinstance(m, nn.Linear)]
        # input_proj is drawn twice only so that a seed gives the same weights as in the paper's runs.
        for linear in [*linears, self.input_proj]:
            nn.init.xavier_uniform_(linear.weight)
            nn.init.zeros_(linear.bias)
        small_normal_(self.time_embedder.mlp[0])
        small_normal_(self.time_embedder.mlp[2])
        for layer in [*self.blocks, self.final_layer]:
            zero_(layer.adaLN_modulation[1])
        zero_(self.final_layer.linear)

    @staticmethod
    def token_positions(tokens: torch.Tensor) -> torch.Tensor:
        """Fixed sinusoidal position code [num_tokens, width]: sines at even, cosines at odd indices."""
        _, num_tokens, width = tokens.shape
        even = torch.arange(0, width, 2, device=tokens.device, dtype=tokens.dtype)
        index = torch.arange(num_tokens, device=tokens.device, dtype=tokens.dtype)
        code = torch.stack(sin_cos(index, (even * (-math.log(10000) / width)).exp()), dim=-1)
        return code.flatten(1).to(tokens.dtype)  # autocast computes it in fp32

    def forward(self, x: torch.Tensor, step: torch.Tensor) -> torch.Tensor:
        """x: noisy latents [B, input_len]; step: diffusion steps [B]."""
        cond = self.time_embedder(step)
        tokens = self.input_proj(x.unflatten(1, (-1, self.patch_size)))
        tokens = tokens + self.token_positions(tokens)
        for block in self.blocks:
            tokens = block(tokens, cond)
        return self.final_layer(tokens, cond).flatten(1)
