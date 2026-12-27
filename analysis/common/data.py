"""The analysis dataset.

These are not the DiT training data. The analysis networks were trained with
observation normalization, so every input column of the first layer reaches
the network on the same scale and first-layer weights are comparable across
inputs. (The 6000 networks per motion that the DiT is trained on were trained
without observation normalization.)

Layout, as written by `download.py analysis`:

    data/analysis/<motion>/rl/seed_<k>.pt      50 PPO actors, final iteration
    data/analysis/<motion>/il/seed_<k>.pt      50 students distilled from rl/seed_<k>.pt

Each file is an RSL-RL checkpoint holding only the actor (`actor_state_dict`:
`mlp.{0,2,4}.{weight,bias}`, `std`, `obs_normalizer.*`). Teacher k and student k
start from the same initialization.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import torch

DATA_ROOT = Path("data/analysis")


def seed_of(path: Path) -> int:
    return int(re.search(r"seed_(\d+)\.pt$", path.name).group(1))


def checkpoints(motion: str, kind: str = "rl", root: Path = DATA_ROOT) -> list[Path]:
    """All checkpoints of one kind (rl / il) for a motion, by seed number."""
    paths = sorted((Path(root) / motion / kind).glob("seed_*.pt"), key=seed_of)
    if not paths:
        raise SystemExit(f"no checkpoints in {Path(root) / motion / kind}; "
                         f"run `uv run python scripts/download.py analysis` first")
    return paths


def checkpoint(motion: str, kind: str = "rl", seed: int = 0, root: Path = DATA_ROOT) -> Path:
    path = Path(root) / motion / kind / f"seed_{seed}.pt"
    if not path.is_file():
        raise SystemExit(f"{path} not found; run `uv run python scripts/download.py analysis` first")
    return path


def first_layer(path: Path) -> np.ndarray:
    """First-layer weight `mlp.0.weight`, shape [128 hidden, input dim]."""
    sd = torch.load(path, map_location="cpu", weights_only=True)["actor_state_dict"]
    return sd["mlp.0.weight"].double().numpy()
