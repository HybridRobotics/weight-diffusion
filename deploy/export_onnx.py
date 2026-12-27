#!/usr/bin/env python3
"""
Export policies (sample.py output or any checkpoint in the same layout) to ONNX
for the robot controllers; see deploy/README.md.

    uv run python -m deploy.export_onnx --dataset walking                # outputs/walking/samples/*.pt
    uv run python -m deploy.export_onnx --dataset dancing --motion-file dancing.npz
    uv run python -m deploy.export_onnx --dataset walking path/to/policy.pt

Writes policy.onnx next to policy.pt, in the format mjlab exports:
    walking             obs -> actions
    spinkick, dancing   (obs, time_step) -> actions + the reference motion at that
                        frame; the motion is stored inside the ONNX file
plus the metadata the controllers read (joint order, gains, default pose, action
scale, observation order), taken from g1.json.
"""
import argparse
import json
import re
import warnings
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import onnx
import torch
import torch.nn as nn

from model.pipeline import task_dir

G1 = json.loads((Path(__file__).parent / "g1.json").read_text())
MOTION_KEYS = ["joint_pos", "joint_vel", "body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w"]


class TrackingPolicy(nn.Module):
    """Policy plus its reference motion; frames past the end return the last one."""

    def __init__(self, policy: nn.Module, motion: Dict[str, torch.Tensor]):
        super().__init__()
        self.policy = policy
        self.last_frame = len(motion["joint_pos"]) - 1
        for key in MOTION_KEYS:
            self.register_buffer(key, motion[key])

    def forward(self, obs, time_step):
        t = torch.clamp(time_step.long().squeeze(-1), max=self.last_frame)
        return (self.policy(obs), *(getattr(self, key)[t] for key in MOTION_KEYS))


def build_policy(state_dict: Dict[str, torch.Tensor]) -> nn.Sequential:
    """RSL-RL actor MLP (ELU, as in the G1 tasks) from its state_dict; `std` is not needed to act."""
    unknown = [k for k in state_dict if k != "std" and not re.fullmatch(r"mlp\.\d+\.(weight|bias)", k)]
    if unknown:  # e.g. an observation normalizer, which would be silently lost
        raise ValueError(f"unsupported actor entries: {unknown}")
    layers = []
    for i in sorted({int(k.split(".")[1]) for k in state_dict if k != "std"}):
        weight, bias = state_dict[f"mlp.{i}.weight"], state_dict[f"mlp.{i}.bias"]
        linear = nn.Linear(weight.shape[1], weight.shape[0])
        linear.load_state_dict({"weight": weight, "bias": bias})
        layers += [linear, nn.ELU()]
    return nn.Sequential(*layers[:-1]).eval()


def load_motion(path: str, body_names: List[str]) -> Dict[str, torch.Tensor]:
    """mjlab motion .npz, reduced to the bodies the task tracks."""
    all_bodies, num_joints = G1["motion"]["body_names"], len(G1["robot"]["joint_names"])
    with np.load(path) as f:
        motion = {key: f[key] for key in MOTION_KEYS}
        fps = float(np.asarray(f["fps"]).item())
    if fps != G1["motion"]["fps"]:
        raise ValueError(f"{path}: {fps:g} fps, expected {G1['motion']['fps']}")
    if motion["joint_pos"].shape[1] != num_joints or motion["body_pos_w"].shape[1] != len(all_bodies):
        raise ValueError(f"{path}: not a G1 motion with {num_joints} joints and {len(all_bodies)} bodies")
    ids = [all_bodies.index(name) for name in body_names]
    return {k: torch.from_numpy(v[:, ids] if k.startswith("body_") else v).float() for k, v in motion.items()}


def add_metadata(path: Path, metadata: Dict) -> None:
    def text(v):
        return ",".join(f"{x:.3f}" if isinstance(x, float) else str(x) for x in v) if isinstance(v, list) else str(v)

    model = onnx.load(str(path))
    onnx.helper.set_model_props(model, {k: text(v) for k, v in metadata.items()})
    onnx.checker.check_model(model)
    onnx.save(model, str(path))


def export_policies(dataset: str, files: List[Path], motion_file: Optional[str] = None) -> None:
    """policy.pt -> policy.onnx for every file. Raises ValueError if they cannot be exported."""
    task = G1["tasks"][dataset]
    motion = None
    if "body_names" in task["metadata"]:
        if motion_file is None:
            raise ValueError(f"{dataset} needs its reference motion: pass --motion-file <motion.npz> "
                             f"(analysis/README.md says how to build it)")
        if not Path(motion_file).is_file():
            raise ValueError(f"motion file {motion_file} not found")
        motion = load_motion(motion_file, task["metadata"]["body_names"])

    for file in files:
        policy = build_policy(torch.load(file, map_location="cpu", weights_only=True)["actor_state_dict"])
        got, expected = (policy[0].in_features, policy[-1].out_features), (task["obs_dim"], len(G1["robot"]["joint_names"]))
        if got != expected:
            raise ValueError(f"{file}: (observation, action) size {got}, a G1 {dataset} policy has {expected}")
        model, inputs, input_names, output_names = policy, (torch.zeros(1, got[0]),), ["obs"], ["actions"]
        if motion is not None:
            model = TrackingPolicy(policy, motion).eval()
            inputs, input_names, output_names = (*inputs, torch.zeros(1, 1)), ["obs", "time_step"], ["actions", *MOTION_KEYS]
        out = file.with_suffix(".onnx")
        tmp = out.with_suffix(".onnx.tmp")  # renamed when complete, so a partial file never looks usable
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            torch.onnx.export(model, inputs, str(tmp), input_names=input_names, output_names=output_names,
                              opset_version=18, dynamo=False)
        add_metadata(tmp, {"run_path": file.stem, **G1["robot"], **task["metadata"]})
        tmp.replace(out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("policies", nargs="*", type=Path, help="Policy .pt files. Default: outputs/{dataset}/samples/*.pt")
    p.add_argument("--dataset", required=True, choices=sorted(G1["tasks"]))
    p.add_argument("--motion-file", default=None, help="Reference motion .npz (spinkick, dancing).")
    args = p.parse_args()
    folder = Path(task_dir(None, args.dataset)) / "samples"
    files = args.policies or sorted(folder.glob("*.pt"))
    if not files:
        raise SystemExit(f"No policies in {folder}: run sample.py first or pass .pt files.")
    try:
        export_policies(args.dataset, files, args.motion_file)
    except ValueError as e:
        raise SystemExit(f"[onnx] {e}")
    print(f"[onnx] exported {len(files)} policies -> {files[0].parent}")


if __name__ == "__main__":
    main()
