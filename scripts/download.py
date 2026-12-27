#!/usr/bin/env python3
"""
Download training data and pre-trained checkpoints from the HuggingFace Hub.

    uv run python scripts/download.py data walking     # packed actor weights    -> data/walking.pt  (<1 GB)
    uv run python scripts/download.py ae   walking     # pre-trained AE          -> outputs/walking/ae.pt
    uv run python scripts/download.py dit  walking     # pre-trained DiT         -> outputs/walking/dit.pt
    uv run python scripts/download.py all  walking     # data + ae + dit
    uv run python scripts/download.py analysis         # weight-analysis networks -> data/analysis/ (~46 MB, all tasks)
    uv run python scripts/download.py list             # show what the repo holds

Training only uses the actor weights, packed into one file per dataset. The HF
repo holds, per dataset: actors.pt (`data`), ae.pt and dit.pt; the separate
weight-analysis networks (analysis/README.md) are under analysis/. The released
dit.pt is self-contained, so `download.py dit` followed by
`sample.py --dataset walking` needs no training data. Existing
files are kept unless --force.
"""
import argparse
import os
import sys
import tempfile
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download, snapshot_download

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root

from dataset import DATASETS  # noqa: E402
from model.pipeline import AE_FILE, DIT_FILE  # noqa: E402

DEFAULT_REPO = "huixuanc/weight-diffusion"
ACTORS_FILE = "actors.pt"
ANALYSIS_FOLDER = "analysis"


def download_file(repo: str, name: str, filename: str, target: Path, force: bool) -> None:
    remote = f"{name}/{filename}"
    if target.exists() and not force:
        print(f"[{filename}] {target} exists, skipping (pass --force to replace it)")
        return
    print(f"[{filename}] {repo}/{remote} -> {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        path = hf_hub_download(repo_id=repo, repo_type="dataset", filename=remote, local_dir=tmp)
        os.replace(path, target)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=["data", "ae", "dit", "all", "list", "analysis"])
    p.add_argument("dataset", nargs="?", choices=sorted(DATASETS))
    p.add_argument("--repo", default=DEFAULT_REPO, help="HuggingFace dataset repo id.")
    p.add_argument("--data-root", default="data")
    p.add_argument("--output-dir", default="outputs")
    p.add_argument("--max-workers", type=int, default=16, help="Parallel downloads for `analysis`.")
    p.add_argument("--force", action="store_true", help="Replace existing files (data, ae, dit).")
    args = p.parse_args()

    api = HfApi()
    if args.what == "list":
        files = set(api.list_repo_files(args.repo, repo_type="dataset"))
        for name in sorted(DATASETS):
            print(f"{name:9s} data: {'yes' if f'{name}/{ACTORS_FILE}' in files else 'MISSING'}   "
                  f"ae: {'yes' if f'{name}/{AE_FILE}' in files else 'MISSING'}   "
                  f"dit: {'yes' if f'{name}/{DIT_FILE}' in files else 'MISSING'}")
        n_analysis = sum(f.startswith(f"{ANALYSIS_FOLDER}/") and f.endswith(".pt") for f in files)
        print(f"analysis  {n_analysis} networks")
        return
    if args.what == "analysis":
        snapshot_download(repo_id=args.repo, repo_type="dataset", allow_patterns=[f"{ANALYSIS_FOLDER}/*"],
                          local_dir=args.data_root, max_workers=args.max_workers)
        print(f"[analysis] -> {Path(args.data_root) / ANALYSIS_FOLDER}")
        return
    if args.dataset is None:
        p.error("dataset is required")

    run_dir = Path(args.output_dir) / args.dataset
    if args.what in ("data", "all"):
        download_file(args.repo, args.dataset, ACTORS_FILE, Path(args.data_root) / f"{args.dataset}.pt", args.force)
    if args.what in ("ae", "all"):
        download_file(args.repo, args.dataset, AE_FILE, run_dir / AE_FILE, args.force)
    if args.what in ("dit", "all"):
        download_file(args.repo, args.dataset, DIT_FILE, run_dir / DIT_FILE, args.force)


if __name__ == "__main__":
    main()
