"""Latent diffusion model: DiT denoiser + Gaussian diffusion."""
from typing import Any, Dict, Tuple

import torch
from torch import nn

from .denoiser import DiTDenoiser
from .diffusion import GaussianDiffusion


class WDiff(nn.Module):
    """
    Diffusion over flat AE latents of length `model_dim`.

    `forward(x)` returns the training loss (plain MSE on the `prediction_type`
    target: `"sample"` = x_0, `"epsilon"` = noise). `sample(n)` draws `n`
    latents in the (normalized) latent space.

    The submodule name `net` is part of the checkpoint format: keep it stable.
    """

    def __init__(
        self,
        model_dim: int,
        denoiser: Dict[str, Any],
        T: int = 1000,
        beta: Tuple[float, float] = (1e-4, 2e-2),
        prediction_type: str = "sample",
    ):
        super().__init__()
        if prediction_type not in ("sample", "epsilon"):
            raise ValueError(f"prediction_type must be 'sample' or 'epsilon', got {prediction_type!r}")
        patch_size = denoiser["patch_size"]
        if model_dim % patch_size != 0:
            raise ValueError(f"model_dim ({model_dim}) must be divisible by patch_size ({patch_size}).")

        self.model_dim = model_dim
        self.denoiser_config = dict(denoiser)
        self.T = T
        self.beta = tuple(beta)
        self.prediction_type = prediction_type

        self.net = DiTDenoiser(input_len=model_dim, **denoiser)
        self.diffusion = GaussianDiffusion(T, self.beta, prediction_type)

    @property
    def config(self) -> Dict[str, Any]:
        """Constructor kwargs; saved in every checkpoint so it can be rebuilt."""
        return {
            "model_dim": self.model_dim,
            "denoiser": dict(self.denoiser_config),
            "T": self.T,
            "beta": list(self.beta),
            "prediction_type": self.prediction_type,
        }

    @property
    def device(self) -> torch.device:
        return self.net.input_proj.weight.device

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Diffusion training loss for a batch of flat latents `[B, model_dim]`."""
        return self.diffusion.loss(self.net, x)

    @torch.no_grad()
    def sample(self, num_samples: int = 1) -> torch.Tensor:
        """Draw `num_samples` latents, `[num_samples, model_dim]`."""
        x_T = torch.randn((num_samples, self.model_dim), device=self.device)
        return self.diffusion.sample(self.net, x_T)

    def load_weights(self, state_dict: Dict[str, torch.Tensor]) -> None:
        """
        Load denoiser weights from a checkpoint.

        Only `net.*` is used. Published files also hold the noise schedule, which
        is recomputed from (T, beta).
        """
        net_sd = {k[len("net."):]: v for k, v in state_dict.items() if k.startswith("net.")}
        if not net_sd:
            raise KeyError("No 'net.*' weights found in the diffusion state_dict.")
        self.net.load_state_dict(net_sd)
