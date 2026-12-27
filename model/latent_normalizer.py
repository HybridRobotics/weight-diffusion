"""Per-dimension z-score normalization of the autoencoder latents."""
from typing import Dict, Iterable

import torch
from torch import nn


class LatentNormalizer(nn.Module):
    """
    Standardizes latents with training-set statistics: ``(z - mean) / std``.

    Build it with `fit` (streaming, one pass) or `from_state_dict`. The buffer
    names are part of the checkpoint format.
    """

    def __init__(self, latent_dim: int, eps: float = 1e-8):
        super().__init__()
        self.latent_dim = latent_dim
        self.eps = eps
        self.register_buffer("_mean", torch.zeros(latent_dim))
        self.register_buffer("_var", torch.ones(latent_dim))
        self.register_buffer("_count", torch.tensor(0, dtype=torch.long))

    @classmethod
    @torch.no_grad()
    def fit(cls, batches: Iterable[torch.Tensor], latent_dim: int) -> "LatentNormalizer":
        """Population mean / variance over ``[B, latent_dim]`` batches (Welford, merged per batch)."""
        self = cls(latent_dim)
        for z in batches:
            z = z.detach().to(self._mean.device)
            n = z.shape[0]
            delta = z.mean(dim=0) - self._mean
            total = self._count + n
            self._mean += delta * (n / total)
            m2 = (self._var * self._count + z.var(dim=0, unbiased=False) * n
                  + delta ** 2 * self._count * n / total)
            self._var = m2 / total
            self._count = total
        if self._count == 0:
            raise ValueError("LatentNormalizer.fit got no data")
        self._var = torch.clamp(self._var, min=self.eps)
        return self

    @classmethod
    def from_state_dict(cls, state_dict: Dict[str, torch.Tensor]) -> "LatentNormalizer":
        """Rebuild from a checkpoint. Published files also hold min/max buffers, which are unused."""
        self = cls(latent_dim=state_dict["_mean"].numel())
        self.load_state_dict({k: state_dict[k] for k in self.state_dict()})
        return self

    def normalize(self, z: torch.Tensor) -> torch.Tensor:
        return (z - self._mean) / (torch.sqrt(self._var) + self.eps)

    def denormalize(self, z: torch.Tensor) -> torch.Tensor:
        return z * (torch.sqrt(self._var) + self.eps) + self._mean
