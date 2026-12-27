"""Exponential moving average of model parameters."""
from contextlib import contextmanager
from typing import Dict

import torch


class EMA:
    """
    Keeps a shadow copy of every trainable parameter:
        shadow = decay * shadow + (1 - decay) * param
    Call `update()` after each optimizer step; use `average_parameters()` to
    temporarily swap the shadow weights in for validation / sampling.
    """

    def __init__(self, model: torch.nn.Module, decay: float = 0.9999):
        self.model = model
        self.decay = decay
        self.shadow: Dict[str, torch.Tensor] = {}
        self.backup: Dict[str, torch.Tensor] = {}
        # Start from the current weights (no cold start from zeros).
        self.register()

    def register(self) -> None:
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone().detach()

    def update(self) -> None:
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                assert name in self.shadow, f"Parameter {name} is not registered in EMA"
                new_average = (1.0 - self.decay) * param.data + self.decay * self.shadow[name]
                self.shadow[name] = new_average.clone()

    @contextmanager
    def average_parameters(self):
        """Swap the EMA weights into the model for the duration of the block."""
        self.backup = {n: p.data.clone() for n, p in self.model.named_parameters() if p.requires_grad}
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                param.data.copy_(self.shadow[name])
        try:
            yield
        finally:
            for name, param in self.model.named_parameters():
                if param.requires_grad:
                    param.data.copy_(self.backup[name])

    def to(self, device) -> "EMA":
        for name in self.shadow:
            self.shadow[name] = self.shadow[name].to(device)
        return self

    def state_dict(self) -> Dict[str, torch.Tensor]:
        return self.shadow

    def load_state_dict(self, state_dict: Dict[str, torch.Tensor]) -> None:
        device = next(self.model.parameters()).device
        self.shadow = {k: v.to(device) for k, v in state_dict.items()}
