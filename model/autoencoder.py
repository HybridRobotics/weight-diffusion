"""Split-head linear autoencoder for flattened policy weights."""
from typing import Any, Dict, List

import torch
from torch import nn


class Autoencoder(nn.Module):
    """
    Deterministic, linear, split-head autoencoder (no KL term, no sampling).

    The flat weight vector is cut into `input_splits` chunks. Each chunk has its
    own encoder (chunk -> n_embd) and decoder (n_embd -> chunk), both a single
    bias-free Linear, so the latent is `[B, len(input_splits), n_embd]`.

    Small Gaussian noise is mixed into the input and the latent during training
    only (`input_noise_factor`, `latent_noise_factor`); `encode` / `decode`
    themselves are noise-free.
    """

    def __init__(
        self,
        input_splits: List[int],
        n_embd: int = 1024,
        input_noise_factor: float = 0.0,
        latent_noise_factor: float = 0.0,
    ):
        super().__init__()
        self.input_splits = [int(s) for s in input_splits]
        self.num_heads = len(self.input_splits)
        self.n_embd = n_embd
        self.input_noise_factor = input_noise_factor
        self.latent_noise_factor = latent_noise_factor
        # The one-element Sequential keeps the published key names (encoders.{i}.0.weight).
        self.encoders = nn.ModuleList([
            nn.Sequential(nn.Linear(chunk, n_embd, bias=False)) for chunk in self.input_splits
        ])
        self.decoders = nn.ModuleList([
            nn.Sequential(nn.Linear(n_embd, chunk, bias=False)) for chunk in self.input_splits
        ])

    @property
    def latent_dim(self) -> int:
        """Length of the flattened latent the diffusion model works on."""
        return self.num_heads * self.n_embd

    @property
    def arch(self) -> Dict[str, Any]:
        """Everything needed to rebuild this module; saved in every checkpoint."""
        return {"input_splits": list(self.input_splits), "n_embd": self.n_embd}

    @classmethod
    def from_arch(cls, arch: Dict[str, Any]) -> "Autoencoder":
        """Rebuild from an `arch` block (noise is training-only, so off)."""
        return cls(input_splits=arch["input_splits"], n_embd=arch["n_embd"])

    @staticmethod
    def _mix_noise(x: torch.Tensor, factor: float) -> torch.Tensor:
        return torch.randn_like(x) * factor + x * (1 - factor)

    def encode(self, parameters: torch.Tensor) -> torch.Tensor:
        """[B, sum(input_splits)] -> [B, num_heads, n_embd]"""
        chunks = torch.split(parameters, self.input_splits, dim=1)
        return torch.stack([enc(chunk) for chunk, enc in zip(chunks, self.encoders)], dim=1)

    def decode(self, features: torch.Tensor) -> torch.Tensor:
        """[B, num_heads, n_embd] -> [B, sum(input_splits)]"""
        return torch.cat([dec(features[:, i, :]) for i, dec in enumerate(self.decoders)], dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training and self.input_noise_factor > 0:
            x = self._mix_noise(x, self.input_noise_factor)
        z = self.encode(x)
        if self.training and self.latent_noise_factor > 0:
            z = self._mix_noise(z, self.latent_noise_factor)
        return self.decode(z)
