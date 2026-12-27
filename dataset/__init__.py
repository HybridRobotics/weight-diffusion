"""
Policy-weight datasets.

Each task is a set of mjlab / RSL-RL checkpoints, one per saved policy, packed
into a single file of actor weights (``data/{name}.pt``). A full checkpoint is
a dict with keys
``actor_state_dict, critic_state_dict, optimizer_state_dict, iter, infos``;
only the actor MLP weights are modelled. The actor's ``std`` (the stochastic
policy's action-noise parameter) is not part of the MLP: it is left out of the
vector and restored from a template checkpoint when a policy is saved.

A sample is the plain concatenation of the actor tensors, in state_dict order,
with no normalization (the latent normalizer handles scaling later).
"""
import os
import re
from typing import Dict, List, Tuple

import torch
from torch.utils.data import Dataset

DATA_ROOT = "data"


def _actor_tensors(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Actor MLP tensors in state_dict order (drops `std` and non-float entries)."""
    return {
        k: v for k, v in state_dict.items()
        if not k.startswith("std") and torch.is_floating_point(v)
    }


def _load_actor(path: str) -> Dict[str, torch.Tensor]:
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(ckpt, dict) or "actor_state_dict" not in ckpt:
        got = list(ckpt.keys()) if isinstance(ckpt, dict) else type(ckpt).__name__
        raise TypeError(f"{path}: expected a dict with 'actor_state_dict', got {got}")
    return _actor_tensors(ckpt["actor_state_dict"])


def actor_state_dict_from_params(params: torch.Tensor, template: Dict) -> Dict[str, torch.Tensor]:
    """
    Flat vector -> actor state_dict, using a policy template
    (``{"layout": [(key, shape), ...], "std": tensor}``, see
    `PolicyDataset.policy_template`). `std` is copied from the template.
    """
    params = params.detach().reshape(-1).to("cpu", torch.float32)
    expected = sum(int(torch.Size(shape).numel()) for _, shape in template["layout"])
    if params.numel() != expected:
        raise ValueError(f"Expected {expected} parameters, got {params.numel()}")
    out, cursor = {}, 0
    for key, shape in template["layout"]:
        numel = int(torch.Size(shape).numel())
        out[key] = params[cursor:cursor + numel].view(*shape).clone()
        cursor += numel
    out["std"] = template["std"].to(torch.float32).clone()
    return out


def save_policy(params: torch.Tensor, template: Dict, path: str) -> None:
    """
    Save a generated policy in the same layout as the training checkpoints, so
    the usual mjlab / RSL-RL loaders (e.g. ``evaluate.py --checkpoint-file``)
    accept it unchanged.
    """
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save({
        "actor_state_dict": actor_state_dict_from_params(params, template),
        "critic_state_dict": {},
        "optimizer_state_dict": {},
        "iter": 0,
        "infos": None,
    }, path)


def pack_checkpoints(folder: str, files: List[str]) -> Dict:
    """Extract the actors of full RSL-RL checkpoints into one packed blob (see `PolicyDataset`)."""
    layout, rows = None, []
    for i, name in enumerate(files):
        actor = _load_actor(os.path.join(folder, name))
        got = [(k, list(v.shape)) for k, v in actor.items()]
        if layout is None:
            layout = got
        elif got != layout:
            raise ValueError(f"{name}: actor layout {got} differs from {layout}")
        rows.append(torch.cat([v.flatten() for v in actor.values()]).to(torch.float32))
        if (i + 1) % 500 == 0:
            print(f"   {i + 1}/{len(files)}")
    first = torch.load(os.path.join(folder, files[0]), map_location="cpu", weights_only=True)
    return {"files": list(files), "layout": layout,
            "std": first["actor_state_dict"]["std"].to(torch.float32).clone(), "data": torch.stack(rows)}


class PolicyDataset(Dataset):
    """
    All policies of one task, served as flat actor-weight vectors.

    The data is one packed file, ``{data_root}/{name}.pt`` (what ``download.py
    data`` fetches):
        {"files": [N checkpoint names], "layout": [(key, shape), ...],
         "std": tensor, "data": [N, L] float32 tensor}
    If it is missing, it is packed once from the full checkpoints in
    ``{data_root}/{name}/``. Rows follow the sorted file names, so the seeded
    train/val split is the same on every machine.

    Subclasses set ``name``: the CLI name and the folder name, locally and on HF.
    """

    name: str = ""

    def __init__(self, data_root: str = DATA_ROOT):
        pack_path = os.path.join(data_root, f"{self.name}.pt")
        raw_dir = os.path.join(data_root, self.name)
        raw = sorted(f for f in os.listdir(raw_dir) if f.endswith(".pt")) if os.path.isdir(raw_dir) else []

        if os.path.exists(pack_path):
            pack = torch.load(pack_path, map_location="cpu", weights_only=True)
            if raw and raw != pack["files"]:
                raise ValueError(f"{pack_path} was not packed from the checkpoints now in {raw_dir}. "
                                 f"Delete it to repack, or remove the folder to keep using it.")
        elif raw:
            print(f"[data] packing {len(raw)} checkpoints from {raw_dir} (one-time) -> {pack_path}")
            pack = pack_checkpoints(raw_dir, raw)
            tmp = f"{pack_path}.tmp"
            torch.save(pack, tmp)
            os.replace(tmp, pack_path)
        else:
            raise FileNotFoundError(f"No data for '{self.name}' in '{data_root}'. "
                                    f"Download it with:  uv run python scripts/download.py data {self.name}")

        self.files: List[str] = pack["files"]
        self.layout: List[Tuple[str, List[int]]] = pack["layout"]
        self.std: torch.Tensor = pack["std"]
        self.data: torch.Tensor = pack["data"]
        self.flattened_length = self.data.shape[1]
        print(f"[data] {self.name}: {len(self)} policies x {self.flattened_length} actor parameters")

    def __len__(self) -> int:
        return self.data.shape[0]

    def __getitem__(self, index: int):
        return self.data[index], index

    # ------------------------------------------------------------------
    # structure
    # ------------------------------------------------------------------
    def layer_spans(self) -> List[Tuple[str, int, int]]:
        """
        ``(label, start, end)`` slices of the flat vector, one per MLP layer
        (weight + bias grouped), labelled l1, l2, ... in order.
        """
        groups: Dict[str, List[int]] = {}
        cursor = 0
        for key, shape in self.layout:
            numel = int(torch.Size(shape).numel())
            m = re.search(r"mlp\.(\d+)\.", key)
            gid = m.group(1) if m else key
            if gid in groups:
                groups[gid][1] = cursor + numel
            else:
                groups[gid] = [cursor, cursor + numel]
            cursor += numel
        return [(f"l{i}", s, e) for i, (s, e) in enumerate(groups.values(), start=1)]

    def default_input_splits(self) -> List[int]:
        """
        Autoencoder head split: [first MLP layer, everything else].

        The first layer is the only one whose size depends on the observation
        dimension, so it gets a head of its own.
        """
        first_end = self.layer_spans()[0][2]
        return [first_end, self.flattened_length - first_end]

    def policy_template(self) -> Dict:
        """Everything needed to turn a flat vector back into a policy file."""
        return {"layout": self.layout, "std": self.std}


class Walking(PolicyDataset):
    """G1 flat-terrain velocity tracking."""
    name = "walking"


class Spinkick(PolicyDataset):
    """G1 motion tracking: spin kick."""
    name = "spinkick"


class Dancing(PolicyDataset):
    """G1 motion tracking: dance (hold)."""
    name = "dancing"


DATASETS = {cls.name: cls for cls in (Walking, Spinkick, Dancing)}


def get_dataset_class(name: str):
    try:
        return DATASETS[name.lower()]
    except KeyError:
        raise ValueError(f"Unknown dataset '{name}'. Choices: {sorted(DATASETS)}") from None
