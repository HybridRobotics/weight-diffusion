#!/usr/bin/env bash
# Stage 2: train the latent DiT with the final recipe (reads outputs/<dataset>/ae.pt, writes outputs/<dataset>/dit.pt).
#   GPU=<gpu_id> bash scripts/run_dit.sh <walking|spinkick|dancing> [extra train.py args...]
set -euo pipefail
cd "$(dirname "$0")/.."
DATASET="${1:?usage: GPU=<gpu_id> bash scripts/run_dit.sh <walking|spinkick|dancing> [train.py args...]}"
shift
CUDA_VISIBLE_DEVICES="${GPU:-0}" uv run python scripts/train.py --dataset "$DATASET" "$@"
