#!/usr/bin/env bash
# Regenerate every weight-analysis figure of the paper into outputs/analysis/.
# Needs data/analysis/ (uv run python scripts/download.py analysis). Run from the repo root.
set -euo pipefail
run() { echo "+ python -m $*"; python -m "$@"; }

# Sec. IV-A  Kinematic prior
run analysis.kinematic_prior.first_layer_heatmap        # walking, dancing, spinkick
run analysis.kinematic_prior.joint_importance

# Sec. IV-B  RL vs IL
run analysis.rl_vs_il.rl_vs_il_heatmap                  # walking, dancing, spinkick
run analysis.rl_vs_il.rl_vs_il_joint_importance

# App. XI-B  Subspace similarity
run analysis.subspace_similarity.cka
