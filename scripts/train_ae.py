#!/usr/bin/env python3
"""
Stage 1: train the split-head autoencoder on one task's policy weights.

    uv run python scripts/train_ae.py --dataset walking

Defaults are the final recipe. Writes outputs/{dataset}/ae.pt (overwritten every
--save-every steps and at the end), which train.py picks up by default.

Training is single-GPU; pick the GPU with CUDA_VISIBLE_DEVICES.
"""
import argparse
import os
import sys

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root

from dataset import DATASETS, get_dataset_class  # noqa: E402
from model.autoencoder import Autoencoder  # noqa: E402
from model.pipeline import (AE_FILE, AE_FORMAT, save_atomic, seed_everything,  # noqa: E402
                            task_dir, training_device)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True, choices=sorted(DATASETS))
    p.add_argument("--data-root", default="data")
    p.add_argument("--out-dir", default=None,
                   help="Run folder. Default: outputs/{dataset}. Use another folder to keep runs apart.")
    p.add_argument("--seed", type=int, default=42, help="Global seed and 90/10 train/val split seed.")

    g = p.add_argument_group("optimization")
    g.add_argument("--steps", type=int, default=1000)
    g.add_argument("--batch-size", type=int, default=512)
    g.add_argument("--lr", type=float, default=1e-3)
    g.add_argument("--weight-decay", type=float, default=5e-3)
    g.add_argument("--num-workers", type=int, default=0)

    g = p.add_argument_group("architecture")
    g.add_argument("--n-embd", type=int, default=1024, help="Latent size per head.")
    g.add_argument("--input-noise", type=float, default=1e-4, help="Train-time input noise factor.")
    g.add_argument("--latent-noise", type=float, default=1e-3, help="Train-time latent noise factor.")

    g = p.add_argument_group("logging")
    g.add_argument("--print-every", type=int, default=50)
    g.add_argument("--valid-every", type=int, default=50)
    g.add_argument("--save-every", type=int, default=500)
    g.add_argument("--wandb", action="store_true")
    g.add_argument("--wandb-project", default=None, help="Default: wdiff-{dataset}")
    g.add_argument("--wandb-entity", default=None)
    g.add_argument("--wandb-run-name", default=None)
    return p.parse_args()


@torch.no_grad()
def validate(model, val_loader, layer_spans, device):
    """Flat val MSE plus the MSE of each actor layer's slice."""
    model.eval()
    total = torch.tensor(0.0, device=device)
    per_layer = {label: torch.tensor(0.0, device=device) for label, _, _ in layer_spans}
    for x, _ in val_loader:
        x = x.to(device)
        diff_sq = (model(x) - x).pow(2)
        total += diff_sq.mean()
        for label, s, e in layer_spans:
            per_layer[label] += diff_sq[:, s:e].mean()
    model.train()
    batches = len(val_loader)
    metrics = {"val_mse": (total / batches).item()}
    for label, t in per_layer.items():
        metrics[f"val_mse_{label}"] = (t / batches).item()
    return metrics


def main():
    args = parse_args()
    device = training_device()
    seed_everything(args.seed)

    # ---------------- data ----------------
    full = get_dataset_class(args.dataset)(data_root=args.data_root)
    n_train = int(0.9 * len(full))
    train_set, val_set = random_split(
        full, [n_train, len(full) - n_train], generator=torch.Generator().manual_seed(args.seed)
    )
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, drop_last=True,
                              num_workers=args.num_workers, pin_memory=True)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, drop_last=False,
                            num_workers=args.num_workers, pin_memory=True)

    # ---------------- model ----------------
    input_splits = full.default_input_splits()  # two heads: [first actor layer, the rest]
    layer_spans = full.layer_spans()
    model = Autoencoder(
        input_splits=input_splits,
        n_embd=args.n_embd,
        input_noise_factor=args.input_noise,
        latent_noise_factor=args.latent_noise,
    ).to(device)
    arch = model.arch
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    out_path = os.path.join(task_dir(args.out_dir, args.dataset), AE_FILE)
    print(f"[AE] {args.dataset}: train {len(train_set)} / val {len(val_set)} | "
          f"input_splits={input_splits} | n_embd={args.n_embd} -> {out_path}")

    if args.wandb:
        import wandb
        wandb.init(project=args.wandb_project or f"wdiff-{args.dataset}", entity=args.wandb_entity,
                   name=args.wandb_run_name or f"ae_n{args.n_embd}",
                   config={**vars(args), "arch": arch, "train_size": len(train_set)})

    # ---------------- train ----------------
    model.train()
    loss_fn = nn.MSELoss()
    data_iter = iter(train_loader)
    for step in range(1, args.steps + 1):
        try:
            x, _ = next(data_iter)
        except StopIteration:
            data_iter = iter(train_loader)
            x, _ = next(data_iter)

        x = x.to(device)
        optimizer.zero_grad()
        loss = loss_fn(model(x), x)
        loss.backward()
        optimizer.step()

        log = {"train_loss": loss.item(), "lr": optimizer.param_groups[0]["lr"], "train_step": step}
        is_last = step == args.steps
        if step % args.valid_every == 0 or is_last:
            metrics = validate(model, val_loader, layer_spans, device)
            log.update(metrics)
            per_layer = " | ".join(f"{k[len('val_mse_'):]}: {v:.6f}"
                                   for k, v in metrics.items() if k != "val_mse")
            print(f"[AE] step {step} | train {loss.item():.6f} | val {metrics['val_mse']:.6f} | {per_layer}")
            if step % args.save_every == 0 or is_last:
                payload = {
                    "format": AE_FORMAT,
                    "dataset": args.dataset,
                    "arch": arch,
                    "state_dict": model.state_dict(),
                    "step": step,
                    "val_mse": metrics["val_mse"],
                    "args": vars(args),
                }
                save_atomic(payload, out_path)
                print(f"[AE] saved {out_path} (step {step})")
        elif step % args.print_every == 0:
            print(f"[AE] step {step} | train {loss.item():.6f}")

        if args.wandb:
            wandb.log(log)

    if args.wandb:
        wandb.finish()


if __name__ == "__main__":
    main()
