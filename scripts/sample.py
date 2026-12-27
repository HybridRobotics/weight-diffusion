#!/usr/bin/env python3
"""
Stage 3: sample policies from a trained DiT checkpoint.

    uv run python scripts/sample.py --dataset walking            # reads outputs/walking/dit.pt
    uv run python scripts/sample.py --ckpt path/to/dit.pt         # any other checkpoint

Everything (AE, diffusion model, latent normalizer, policy layout) is rebuilt
from the checkpoint. EMA weights are used when present. Writes
    {out}/sample_000.pt ...   policies in the training-checkpoint layout
                              (load with mjlab / RSL-RL as usual)
    {out}/sample_000.onnx ... the same policies for the robot (deploy/README.md);
                              flagged samples are skipped, and spinkick / dancing
                              need --motion-file
    {out}/summary.json        mode-collapse check + per-sample latent stats
where {out} defaults to samples/ next to the checkpoint.

Mode-collapse check (meaningful with the default z-score latent normalization,
where training latents have unit std): per-sample latent std should stay near
1, the per-dimension std across samples near 1, and the mean pairwise cosine
between samples near 0.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root

from dataset import DATASETS, save_policy  # noqa: E402
from deploy.export_onnx import export_policies  # noqa: E402
from model.pipeline import DIT_FILE, load_dit_checkpoint, seed_everything, task_dir  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", choices=sorted(DATASETS), default=None,
                   help="Sample from outputs/{dataset}/dit.pt.")
    p.add_argument("--ckpt", default=None, help="DiT checkpoint path; overrides --dataset's default.")
    p.add_argument("--num-samples", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=50, help="Policies denoised in parallel.")
    p.add_argument("--output-dir", default=None,
                   help="Default: samples/ next to the checkpoint (overwrites earlier samples).")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-ema", action="store_true", help="Use the raw weights even if EMA weights exist.")
    p.add_argument("--collapse-threshold", type=float, default=0.3,
                   help="A sample is flagged collapsed if |latent std - 1| exceeds this.")
    p.add_argument("--motion-file", default=None,
                   help="Reference motion .npz stored in the exported ONNX files (spinkick, dancing).")
    p.add_argument("--device", default=None, help="Default: cuda if available.")
    return p.parse_args()


def collapse_summary(z: torch.Tensor, threshold: float) -> dict:
    """z: [N, latent_dim] samples in the diffusion (normalized) latent space."""
    stds = z.std(dim=1)
    per_sample = [
        {"idx": i, "std": float(z[i].std()), "mean": float(z[i].mean()),
         "abs_mean": float(z[i].abs().mean()), "min": float(z[i].min()), "max": float(z[i].max()),
         "collapsed": bool(abs(float(stds[i]) - 1.0) > threshold)}
        for i in range(z.shape[0])
    ]
    n = z.shape[0]
    unit = z / (z.norm(dim=1, keepdim=True) + 1e-8)
    cos = unit @ unit.T
    avg_cos = float((cos.sum() - cos.diagonal().sum()) / (n * (n - 1))) if n > 1 else float("nan")
    cross_dim_std = float(z.std(dim=0).mean()) if n > 1 else float("nan")
    deviation = abs(float(stds.mean()) - 1.0)
    if deviation > 0.3 or cross_dim_std < 0.1 or avg_cos > 0.9:
        verdict = "collapsed"
    elif deviation > 0.15 or cross_dim_std < 0.5 or avg_cos > 0.5:
        verdict = "suspect"
    else:
        verdict = "ok"
    return {
        "num_samples": n,
        "num_collapsed": sum(s["collapsed"] for s in per_sample),
        "collapse_threshold": threshold,
        "per_sample_std_mean": float(stds.mean()),
        "per_sample_std_std": float(stds.std()) if n > 1 else 0.0,
        "deviation_from_unit_std": deviation,
        "cross_sample_dim_std": cross_dim_std,
        "avg_pairwise_cosine": avg_cos,
        "verdict": verdict,
        "per_sample": per_sample,
    }


def main():
    args = parse_args()
    seed_everything(args.seed)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    if args.ckpt is None:
        if args.dataset is None:
            raise SystemExit("Pass --dataset (uses outputs/{dataset}/dit.pt) or --ckpt.")
        args.ckpt = os.path.join(task_dir(None, args.dataset), DIT_FILE)
    bundle = load_dit_checkpoint(args.ckpt, device=device, use_ema=not args.no_ema)
    dataset = bundle.dataset
    if args.dataset and args.dataset != dataset:
        raise SystemExit(f"{args.ckpt} is a '{dataset}' checkpoint, not '{args.dataset}'.")
    out_dir = Path(args.output_dir) if args.output_dir else Path(args.ckpt).parent / "samples"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[sample] {args.ckpt} (dataset={dataset}, step={bundle.step}, "
          f"ema={'off' if args.no_ema else 'on'}) -> {out_dir}")

    latents = []
    done = 0
    while done < args.num_samples:
        n = min(args.batch_size, args.num_samples - done)
        z, params = bundle.sample_params(n)
        for j in range(n):
            path = out_dir / f"sample_{done + j:03d}.pt"
            path.with_suffix(".onnx").unlink(missing_ok=True)  # never leave an older policy's ONNX next to it
            save_policy(params[j], bundle.policy_template, str(path))
        latents.append(z.float().cpu())
        done += n
        print(f"[sample] {done}/{args.num_samples}")

    summary = collapse_summary(torch.cat(latents), args.collapse_threshold)
    summary.update({"ckpt": str(args.ckpt), "dataset": dataset, "step": bundle.step,
                    "ema": not args.no_ema, "config": bundle.config})
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[sample] per-sample latent std {summary['per_sample_std_mean']:.4f} (healthy ~1) | "
          f"cross-sample dim std {summary['cross_sample_dim_std']:.4f} (healthy ~1) | "
          f"pairwise cosine {summary['avg_pairwise_cosine']:.4f} (healthy ~0) | "
          f"flagged {summary['num_collapsed']}/{summary['num_samples']} | verdict: {summary['verdict']}")

    healthy = [out_dir / f"sample_{s['idx']:03d}.pt" for s in summary["per_sample"] if not s["collapsed"]]
    try:
        export_policies(dataset, healthy, args.motion_file)
        print(f"[sample] exported {len(healthy)}/{summary['num_samples']} policies to ONNX (flagged ones skipped)")
    except ValueError as e:
        print(f"[sample] no ONNX export: {e}\n"
              f"[sample] the .pt policies are saved; export later with `python -m deploy.export_onnx`")


if __name__ == "__main__":
    main()
