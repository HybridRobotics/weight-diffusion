#!/usr/bin/env python3
"""
Stage 2: train the latent diffusion model (DiT) on a pre-trained autoencoder.

    uv run python scripts/train.py --dataset walking

Defaults are the final recipe. In the run folder (default outputs/{dataset}/) it
reads ae.pt and writes
    dit.pt    overwritten every --save-every steps and at the end
dit.pt is self-contained (see model/pipeline.py): sample.py needs nothing else.
--resume also restores the random state and the position in the data, so a
resumed run matches an uninterrupted one.

Training is single-GPU; pick the GPU with CUDA_VISIBLE_DEVICES.
"""
import argparse
import math
import os
import sys
from contextlib import nullcontext
from functools import partial
from itertools import islice

import torch
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, random_split

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root

from dataset import DATASETS, get_dataset_class  # noqa: E402
from model.autoencoder import Autoencoder  # noqa: E402
from model.ema import EMA  # noqa: E402
from model.latent_normalizer import LatentNormalizer  # noqa: E402
from model.pipeline import (AE_FILE, AE_FORMAT, DIT_FILE, DIT_FORMAT, load_checkpoint,  # noqa: E402
                            save_atomic, seed_everything, task_dir, training_device)
from model.wdiff import WDiff  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True, choices=sorted(DATASETS))
    p.add_argument("--out-dir", default=None,
                   help="Run folder. Default: outputs/{dataset}. Use another folder to keep runs apart.")
    p.add_argument("--ae", default=None, help="Pre-trained AE. Default: {out-dir}/ae.pt")
    p.add_argument("--data-root", default="data")
    p.add_argument("--resume", nargs="?", const="", default=None, metavar="CKPT",
                   help="Resume training. Bare --resume continues {out-dir}/dit.pt; "
                        "or give a checkpoint path.")
    p.add_argument("--seed", type=int, default=42, help="Global seed and 90/10 train/val split seed.")

    g = p.add_argument_group("optimization")
    g.add_argument("--steps", type=int, default=100_000)
    g.add_argument("--batch-size", type=int, default=256)
    g.add_argument("--val-batch-size", type=int, default=64)
    g.add_argument("--lr", type=float, default=2e-4, help="Peak learning rate.")
    g.add_argument("--min-lr", type=float, default=0.0, help="Final learning rate of the cosine decay.")
    g.add_argument("--warmup-steps", type=int, default=10_000)
    g.add_argument("--weight-decay", type=float, default=0.0)
    g.add_argument("--grad-clip", type=float, default=1.0, help="Max grad norm; <= 0 disables.")
    g.add_argument("--ema-decay", type=float, default=0.9999, help="0 disables EMA.")
    g.add_argument("--num-workers", type=int, default=4)

    g = p.add_argument_group("DiT denoiser")
    g.add_argument("--num-layers", type=int, default=8)
    g.add_argument("--embed-dim", type=int, default=1024)
    g.add_argument("--num-heads", type=int, default=8)
    g.add_argument("--mlp-ratio", type=float, default=4.0)
    g.add_argument("--dropout", type=float, default=0.0)
    g.add_argument("--patch-size", type=int, default=16, help="Must divide the latent length.")

    g = p.add_argument_group("diffusion process")
    g.add_argument("--T", type=int, default=1000)
    g.add_argument("--beta-start", type=float, default=1e-4)
    g.add_argument("--beta-end", type=float, default=2e-2)
    g.add_argument("--prediction-type", choices=["sample", "epsilon"], default="sample",
                   help="'sample' predicts x_0, 'epsilon' predicts the noise.")

    g = p.add_argument_group("logging")
    g.add_argument("--print-every", type=int, default=50)
    g.add_argument("--validate-every", type=int, default=50)
    g.add_argument("--save-every", type=int, default=10_000,
                   help="Save dit.pt every N steps.")
    g.add_argument("--wandb", action="store_true")
    g.add_argument("--wandb-project", default=None, help="Default: wdiff-{dataset}")
    g.add_argument("--wandb-entity", default=None)
    g.add_argument("--wandb-run-name", default=None, help="Default: built from the hyperparameters.")
    return p.parse_args()


def wandb_run_name(args) -> str:
    lr = f"{args.lr:.0e}".replace(".", "").replace("e-", "E")
    ema = "on" if args.ema_decay > 0 else "off"
    return (f"NL{args.num_layers}_EMBED{args.embed_dim}_PATCH{args.patch_size}_"
            f"PRED{args.prediction_type}_BS{args.batch_size}_LR{lr}_EMA{ema}")


def cosine_schedule_with_warmup(optimizer, warmup_steps: int, total_steps: int, min_lr: float) -> LambdaLR:
    """Linear warmup to the peak LR, then cosine decay to `min_lr`."""
    base_lr = optimizer.param_groups[0]["lr"]
    min_factor = max(0.0, min(1.0, min_lr / base_lr)) if base_lr > 0 else 0.0

    def lr_lambda(step: int) -> float:
        if step <= 0:
            return 0.0 if warmup_steps > 0 else 1.0
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return min_factor + (1.0 - min_factor) * 0.5 * (1.0 + math.cos(math.pi * progress))

    return LambdaLR(optimizer, lr_lambda)


def encode(autoencoder, latent_normalizer, x):
    return latent_normalizer.normalize(autoencoder.encode(x).flatten(start_dim=1))


def main():
    args = parse_args()
    device = training_device()
    seed_everything(args.seed)
    out_dir = task_dir(args.out_dir, args.dataset)
    dit_path = os.path.join(out_dir, DIT_FILE)
    if args.resume == "":
        args.resume = dit_path

    # ---------------- data ----------------
    full = get_dataset_class(args.dataset)(data_root=args.data_root)
    n_train = int(0.9 * len(full))
    train_set, val_set = random_split(
        full, [n_train, len(full) - n_train], generator=torch.Generator().manual_seed(args.seed)
    )
    workers = dict(num_workers=args.num_workers, persistent_workers=args.num_workers > 0)
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, **workers)
    val_loader = DataLoader(val_set, batch_size=args.val_batch_size, shuffle=False, **workers)

    # ---------------- autoencoder checkpoint ----------------
    resume = None
    if args.resume:
        source = args.resume
        resume = load_checkpoint(source, DIT_FORMAT)
        if resume.get("optimizer") is None or resume.get("rng") is None:
            raise ValueError(f"{source} has no resume state (published checkpoints drop it); "
                             f"it can be sampled from but not resumed.")
        ae_arch, ae_state, source_dataset = resume["config"]["autoencoder"], resume["autoencoder"], resume["dataset"]
    else:
        if os.path.exists(dit_path):
            raise FileExistsError(f"{dit_path} already exists. Continue it with --resume, "
                                  f"or pick another --out-dir.")
        source = args.ae or os.path.join(out_dir, AE_FILE)
        if not os.path.exists(source):
            raise FileNotFoundError(
                f"No autoencoder at {source}. Train one with `train_ae.py --dataset {args.dataset}`, "
                f"download one with `download.py ae {args.dataset}`, or pass --ae."
            )
        ae_ckpt = load_checkpoint(source, AE_FORMAT)
        ae_arch, ae_state, source_dataset = ae_ckpt["arch"], ae_ckpt["state_dict"], ae_ckpt["dataset"]
    if source_dataset != args.dataset:
        raise ValueError(f"{source} was trained on '{source_dataset}', not '{args.dataset}'.")
    if sum(ae_arch["input_splits"]) != full.flattened_length:
        raise ValueError(f"AE input_splits {ae_arch['input_splits']} sum to {sum(ae_arch['input_splits'])}, "
                         f"but '{args.dataset}' policies have {full.flattened_length} parameters.")

    # ---------------- models ----------------
    # Built in this order (diffusion, then AE): it fixes which random numbers
    # initialize the DiT, and therefore what a given seed produces.
    model = WDiff(
        model_dim=len(ae_arch["input_splits"]) * ae_arch["n_embd"],
        denoiser=dict(patch_size=args.patch_size, embed_dim=args.embed_dim, num_layers=args.num_layers,
                      num_heads=args.num_heads, mlp_ratio=args.mlp_ratio, dropout=args.dropout),
        T=args.T,
        beta=(args.beta_start, args.beta_end),
        prediction_type=args.prediction_type,
    ).to(device)
    autoencoder = Autoencoder.from_arch(ae_arch).to(device).eval().requires_grad_(False)
    autoencoder.load_state_dict(ae_state)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = cosine_schedule_with_warmup(optimizer, args.warmup_steps, args.steps, args.min_lr)
    ema = EMA(model, decay=args.ema_decay) if args.ema_decay > 0 else None
    print(f"[DiT] autoencoder from {source}: {ae_arch} -> latent length {model.model_dim}")

    # ---------------- latent statistics ----------------
    if resume is not None:
        latent_normalizer = LatentNormalizer.from_state_dict(resume["latent_normalizer"])
    else:
        with torch.no_grad():
            latent_normalizer = LatentNormalizer.fit(
                (autoencoder.encode(x.to(device)).flatten(start_dim=1) for x, _ in train_loader),
                latent_dim=model.model_dim)
    latent_normalizer = latent_normalizer.to(device)
    with torch.no_grad():
        z = torch.cat([encode(autoencoder, latent_normalizer, x.to(device))
                       for x, _ in islice(train_loader, 5)])
    print(f"[DiT] normalized latents: mean {z.mean():.4f} std {z.std():.4f} (expected ~0 and ~1)")

    # ---------------- helpers ----------------
    config = {"autoencoder": ae_arch, "diffusion": model.config}
    autocast = partial(torch.autocast, device_type=device.type, dtype=torch.bfloat16)

    @torch.no_grad()
    def validate() -> float:
        model.eval()
        total = torch.tensor(0.0, device=device)
        with ema.average_parameters() if ema is not None else nullcontext():
            for x, _ in val_loader:
                with autocast():
                    total += model(encode(autoencoder, latent_normalizer, x.to(device)))
        model.train()
        return (total / len(val_loader)).item()

    def save_checkpoint() -> None:
        save_atomic({
            "format": DIT_FORMAT,
            "dataset": args.dataset,
            "step": step,
            "config": config,
            "diffusion": model.state_dict(),
            "autoencoder": autoencoder.state_dict(),
            "ema": ema.state_dict() if ema is not None else None,
            "latent_normalizer": latent_normalizer.state_dict(),
            "policy_template": full.policy_template(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "rng": {
                "epoch_start": epoch_start_rng,  # CPU state that produced this epoch's shuffle
                "epoch_batches": epoch_batches,  # batches of it already used
                "cpu": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
            },
            "args": vars(args),
        }, dit_path)
        print(f"[DiT] saved {dit_path} (step {step})")

    # ---------------- resume ----------------
    step = 0
    epoch_start_rng, epoch_batches = torch.get_rng_state(), 0
    if resume is not None:
        model.load_weights(resume["diffusion"])
        optimizer.load_state_dict(resume["optimizer"])
        scheduler.load_state_dict(resume["scheduler"])
        if ema is not None and resume["ema"]:
            ema.load_state_dict(resume["ema"])
        step = int(resume["step"])
        # A loader with workers draws one extra random number the first time it is
        # iterated. The train loader was iterated above; do the same for validation.
        iter(val_loader)
        epoch_start_rng, epoch_batches = resume["rng"]["epoch_start"], resume["rng"]["epoch_batches"]
        torch.set_rng_state(epoch_start_rng)
    data_iter = iter(train_loader)
    if resume is not None:
        for _ in range(epoch_batches):  # replay this epoch's shuffle up to where the run stopped
            next(data_iter)
        torch.set_rng_state(resume["rng"]["cpu"])
        if device.type == "cuda" and resume["rng"]["cuda"] is not None:
            torch.cuda.set_rng_state(resume["rng"]["cuda"], device)
        print(f"[DiT] resumed from {source} at step {step}")
        del resume

    if args.wandb:
        import wandb
        wandb.init(project=args.wandb_project or f"wdiff-{args.dataset}", entity=args.wandb_entity,
                   name=args.wandb_run_name or wandb_run_name(args),
                   config={**vars(args), "out_dir": out_dir, "model_config": config,
                           "train_size": len(train_set)})

    # ---------------- train ----------------
    print(f"[DiT] {args.dataset}: train {len(train_set)} / val {len(val_set)} | "
          f"steps {step} -> {args.steps} | {dit_path}")
    model.train()
    running = 0.0
    while step < args.steps:
        if epoch_batches == len(train_loader):
            epoch_start_rng, epoch_batches = torch.get_rng_state(), 0
            data_iter = iter(train_loader)
        x, _ = next(data_iter)
        epoch_batches += 1

        optimizer.zero_grad()
        with autocast():
            with torch.no_grad():
                z = encode(autoencoder, latent_normalizer, x.to(device))
            loss = model(z)
        loss.backward()
        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()
        if ema is not None:
            ema.update()
        scheduler.step()

        step += 1
        running += loss.item()
        lr = optimizer.param_groups[0]["lr"]
        if step % args.print_every == 0:
            print(f"[DiT] step {step} | loss {running / args.print_every:.6f} | lr {lr:.3e}")
            running = 0.0
        if args.wandb:
            wandb.log({"train_loss": loss.item(), "lr": lr}, step=step)

        if step % args.validate_every == 0:
            val_loss = validate()
            print(f"[DiT] step {step} | val_loss {val_loss:.6f}")
            if args.wandb:
                wandb.log({"val_loss": val_loss}, step=step)

        if step % args.save_every == 0 or step == args.steps:
            save_checkpoint()

    if args.wandb:
        wandb.finish()


if __name__ == "__main__":
    main()
