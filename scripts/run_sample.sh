#!/usr/bin/env bash
# Stage 3: sample policies from outputs/<dataset>/dit.pt -> outputs/<dataset>/samples/.
#   GPU=<gpu_id> bash scripts/run_sample.sh <walking|spinkick|dancing> [extra sample.py args, e.g. --num-samples 100]
# For any other checkpoint: uv run python scripts/sample.py --ckpt path/to/dit.pt
set -euo pipefail
cd "$(dirname "$0")/.."
DATASET="${1:?usage: GPU=<gpu_id> bash scripts/run_sample.sh <walking|spinkick|dancing> [sample.py args...]}"
shift
CUDA_VISIBLE_DEVICES="${GPU:-0}" uv run python scripts/sample.py --dataset "$DATASET" "$@"
