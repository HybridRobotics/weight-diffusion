"""
Gaussian diffusion over flat latents (DDPM, Ho et al., arXiv 2006.11239).

Notation, for steps t = 0 .. T-1:
    alpha_t = 1 - beta_t        abar_t = alpha_0 * ... * alpha_t
    forward:  x_t = sqrt(abar_t) * x_0 + sqrt(1 - abar_t) * eps
    reverse:  x_{t-1} ~ N( (x_t - beta_t / sqrt(1 - abar_t) * eps) / sqrt(alpha_t),
                           beta_t * (1 - abar_{t-1}) / (1 - abar_t) )

The network predicts x_0 (``prediction_type="sample"``) or eps (``"epsilon"``).
"""
from typing import Callable, Tuple

import torch
from torch import nn

Denoiser = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]  # (x_t [B, D], t [B]) -> [B, D]


class GaussianDiffusion(nn.Module):
    """Linear noise schedule with the training loss and the ancestral sampler. Has no weights."""

    def __init__(self, T: int, beta: Tuple[float, float], prediction_type: str):
        super().__init__()
        self.T = T
        self.predicts_x0 = prediction_type == "sample"

        betas = torch.linspace(beta[0], beta[1], T)
        alphas = 1 - betas
        abar = alphas.cumprod(0)
        abar_prev = torch.cat([torch.ones(1), abar[:-1]])
        inv_sqrt_alpha = (1 / alphas).sqrt()
        tables = {
            "signal": abar.sqrt(),                  # weight of x_0 in x_t
            "noise": (1 - abar).sqrt(),             # weight of eps in x_t
            "mean_x": inv_sqrt_alpha,               # weight of x_t in the reverse mean
            "mean_eps": inv_sqrt_alpha * (1 - alphas) / (1 - abar).sqrt(),
            "variance": betas * (1 - abar_prev) / (1 - abar),
        }
        # Recomputed from (T, beta), so not stored in checkpoints.
        for name, table in tables.items():
            self.register_buffer(name, table, persistent=False)

    def loss(self, net: Denoiser, x0: torch.Tensor) -> torch.Tensor:
        """MSE of the network's prediction at one random step per latent."""
        steps = torch.randint(self.T, (len(x0),), device=x0.device)
        eps = torch.randn_like(x0)
        noisy = self.signal[steps, None] * x0 + self.noise[steps, None] * eps
        return nn.functional.mse_loss(net(noisy, steps), x0 if self.predicts_x0 else eps)

    @torch.no_grad()
    def sample(self, net: Denoiser, x: torch.Tensor) -> torch.Tensor:
        """Denoise Gaussian noise `x` ([B, D]) through all T steps."""
        for step in range(self.T - 1, -1, -1):
            pred = net(x, torch.full((len(x),), step, device=x.device))
            eps = (x - self.signal[step] * pred) / self.noise[step] if self.predicts_x0 else pred
            x = self.mean_x[step] * x - self.mean_eps[step] * eps
            if step > 0:  # the last step is deterministic
                x = x + self.variance[step].sqrt() * torch.randn_like(x)
        if not x.isfinite().all():
            raise ValueError("sampling diverged: the generated latents are not finite")
        return x
