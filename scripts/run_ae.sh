#!/usr/bin/env bash
# Stage 1: train the autoencoder with the final recipe -> outputs/<dataset>/ae.pt.
#   GPU=<gpu_id> bash scripts/run_ae.sh <walking|spinkick|dancing> [extra train_ae.py args...]
set -euo pipefail
cd "$(dirname "$0")/.."
DATASET="${1:?usage: GPU=<gpu_id> bash scripts/run_ae.sh <walking|spinkick|dancing> [train_ae.py args...]}"
shift
CUDA_VISIBLE_DEVICES="${GPU:-0}" uv run python scripts/train_ae.py --dataset "$DATASET" "$@"
