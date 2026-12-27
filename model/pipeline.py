"""
Checkpoint I/O shared by train_ae.py, train.py and sample.py.

AE checkpoint (written by train_ae.py):
    {"format": "wdiff-ae-v1", "dataset", "arch", "state_dict", "step", "val_mse", "args"}

DiT checkpoint (written by train.py):
    {"format": "wdiff-dit-v1", "dataset", "step",
     "config": {"autoencoder": <AE arch>, "diffusion": <WDiff.config>},
     "diffusion", "autoencoder", "ema", "latent_normalizer",   # weights
     "policy_template",                                        # layout + std, to write policy files
     "optimizer", "scheduler", "rng", "args"}                  # resume state (not in published files)

A DiT checkpoint is self-contained: it rebuilds the AE, the diffusion model and
the latent normalizer with no other file or flag.

Checkpoints hold only tensors and plain Python containers, so they are always
read with ``weights_only=True``: a downloaded file cannot execute code. Keep it
that way when adding fields.

Per task, everything lives in one folder (default outputs/{dataset}/):
    ae.pt  dit.pt  samples/
"""
import os
import random
from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np
import torch

from .autoencoder import Autoencoder
from .latent_normalizer import LatentNormalizer
from .wdiff import WDiff

AE_FORMAT = "wdiff-ae-v1"
DIT_FORMAT = "wdiff-dit-v1"
AE_FILE = "ae.pt"
DIT_FILE = "dit.pt"


def task_dir(out_dir: Optional[str], dataset: str) -> str:
    """The run folder: --out-dir if given, else outputs/{dataset}."""
    return out_dir or os.path.join("outputs", dataset)


def save_atomic(obj: Any, path: str) -> None:
    """torch.save to a temp file, then rename: a run killed mid-save never
    leaves a truncated checkpoint in place of the previous one."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = f"{path}.tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def load_checkpoint(path: str, expected_format: str) -> Dict[str, Any]:
    """Safely read a checkpoint and check that it is of the expected kind."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    found = ckpt.get("format") if isinstance(ckpt, dict) else None
    if found != expected_format:
        raise ValueError(f"{path} is not a '{expected_format}' checkpoint (format: {found!r}).")
    return ckpt


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def training_device() -> torch.device:
    """The device to train on. Training is single-GPU: refuse multi-process launches."""
    if int(os.environ.get("WORLD_SIZE", "1")) > 1:
        raise SystemExit("Training is single-GPU only: run it with plain `python`, "
                         "not torchrun / accelerate launch.")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@dataclass
class DiTBundle:
    autoencoder: Autoencoder
    wdiff: WDiff
    latent_normalizer: LatentNormalizer
    config: Dict[str, Any]
    dataset: str
    step: int
    policy_template: Dict[str, Any]

    @torch.no_grad()
    def sample_params(self, num_samples: int) -> tuple:
        """Draw policies. Returns ``(latents_in_diffusion_space, flat_params)``."""
        z = self.wdiff.sample(num_samples)
        features = self.latent_normalizer.denormalize(z)
        features = features.view(-1, self.autoencoder.num_heads, self.autoencoder.n_embd)
        return z, self.autoencoder.decode(features)


def load_dit_checkpoint(path: str, device: str = "cpu", use_ema: bool = True) -> DiTBundle:
    """Rebuild AE + diffusion model + latent normalizer from one DiT checkpoint."""
    ckpt = load_checkpoint(path, DIT_FORMAT)
    config = ckpt["config"]

    ae = Autoencoder.from_arch(config["autoencoder"])
    ae.load_state_dict(ckpt["autoencoder"])

    # Published files also record `sampler: ddpm`, the only sampler there is.
    wdiff = WDiff(**{k: v for k, v in config["diffusion"].items() if k != "sampler"})
    wdiff.load_weights(ckpt["diffusion"])
    if use_ema and ckpt["ema"]:
        for name, param in wdiff.named_parameters():
            param.data.copy_(ckpt["ema"][name])

    return DiTBundle(
        autoencoder=ae.eval().to(device),
        wdiff=wdiff.eval().to(device),
        latent_normalizer=LatentNormalizer.from_state_dict(ckpt["latent_normalizer"]).to(device),
        config=config,
        dataset=ckpt["dataset"],
        step=ckpt["step"],
        policy_template=ckpt["policy_template"],
    )
