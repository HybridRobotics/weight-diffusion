#!/usr/bin/env bash
# Full pipeline for one task with the final recipe: AE -> DiT -> 100 sampled policies,
# all in outputs/<dataset>/ (ae.pt, dit.pt, samples/).
#   GPU=<gpu_id> bash scripts/run_all.sh <walking|spinkick|dancing>
# Extra arguments go to train.py (e.g. --wandb).
set -euo pipefail
cd "$(dirname "$0")/.."
DATASET="${1:?usage: GPU=<gpu_id> bash scripts/run_all.sh <walking|spinkick|dancing> [train.py args...]}"
shift
if [ -e "outputs/$DATASET/dit.pt" ]; then
    echo "outputs/$DATASET/dit.pt already exists; move outputs/$DATASET away to train from scratch." >&2
    exit 1
fi
export CUDA_VISIBLE_DEVICES="${GPU:-0}"

uv run python scripts/train_ae.py --dataset "$DATASET"
uv run python scripts/train.py --dataset "$DATASET" "$@"
uv run python scripts/sample.py --dataset "$DATASET" --num-samples 100
