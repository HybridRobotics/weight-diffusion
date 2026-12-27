r"""Distill an RL teacher into a freshly initialized actor by behaviour cloning
(paper Sec. IV-B, Table X).

The student has the teacher's architecture (MLP 128-128, ELU) and starts from
the same initialization: its init seed is the teacher's training seed. It is
trained with MSE on the teacher's buffer (from collect_buffer.py), in the
teacher's normalized observation space, and saved in the same checkpoint
format as the teacher, with the teacher's `std` and observation normalizer.

Settings (shared by all motions): AdamW, lr 3e-4 -> 1e-5 cosine, weight decay
1e-5, batch 4096, 300 epochs, 90/10 train/val split (seed 42).

    python -m analysis.distillation.distill --motion walking \
        --teacher data/analysis/walking/rl/seed_0.pt --buffer buffers/walking/seed_0.pt
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, TensorDataset, random_split


def build_actor(in_dim: int, hidden: int, out_dim: int) -> nn.Sequential:
    # Same module indices as RSL-RL's actor: mlp.0 / mlp.2 / mlp.4 are Linear.
    return nn.Sequential(nn.Linear(in_dim, hidden), nn.ELU(), nn.Linear(hidden, hidden),
                         nn.ELU(), nn.Linear(hidden, out_dim))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--motion", required=True)
    p.add_argument("--teacher", required=True)
    p.add_argument("--buffer", required=True)
    p.add_argument("--out", default=None, help="Default: outputs/analysis/il/<motion>/<teacher file name>.")
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--batch-size", type=int, default=4096)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-5)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    device = torch.device(args.device)

    teacher = torch.load(args.teacher, map_location="cpu", weights_only=True)["actor_state_dict"]
    hidden, in_dim = teacher["mlp.0.weight"].shape
    out_dim = teacher["mlp.4.weight"].shape[0]
    norm = {k: v for k, v in teacher.items() if k.startswith("obs_normalizer.")}
    seed = int(re.search(r"seed_(\d+)", Path(args.teacher).name).group(1))

    buf = torch.load(args.buffer, map_location="cpu", weights_only=True)
    obs, action = buf["obs"].float(), buf["action"].float()
    if norm:  # train on the inputs the teacher's MLP actually sees
        std = norm["obs_normalizer._std"].float()
        obs = (obs - norm["obs_normalizer._mean"].float()) / torch.where(std.abs() < 1e-8, 1.0, std)

    n_val = round(0.1 * len(obs))
    train_ds, val_ds = random_split(TensorDataset(obs, action), [len(obs) - n_val, n_val],
                                    generator=torch.Generator().manual_seed(42))
    train = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True, pin_memory=True)
    val = DataLoader(val_ds, batch_size=8192, pin_memory=True)

    torch.manual_seed(seed)
    student = build_actor(in_dim, hidden, out_dim).to(device)
    opt = AdamW(student.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = CosineAnnealingLR(opt, T_max=args.epochs * len(train), eta_min=1e-5)
    mse = nn.MSELoss()

    for epoch in range(1, args.epochs + 1):
        student.train()
        for ob, ac in train:
            loss = mse(student(ob.to(device)), ac.to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
        if epoch == 1 or epoch % 25 == 0 or epoch == args.epochs:
            student.eval()
            with torch.no_grad():
                err = sum(((student(o.to(device)) - a.to(device)) ** 2).sum().item() for o, a in val)
            print(f"[distill] epoch {epoch:>3}/{args.epochs}  val mse {err / (n_val * out_dim):.6f}")

    actor = {f"mlp.{k}": v.cpu() for k, v in student.state_dict().items()}
    actor["std"] = teacher["std"]
    actor.update(norm)
    out = Path(args.out or f"outputs/analysis/il/{args.motion}/{Path(args.teacher).name}")
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"actor_state_dict": actor, "critic_state_dict": {}, "optimizer_state_dict": {},
                "iter": 0, "infos": {"distilled_from": Path(args.teacher).name, "seed": seed,
                                     "epochs": args.epochs}}, out)
    print(f"[distill] saved -> {out}")


if __name__ == "__main__":
    main()
