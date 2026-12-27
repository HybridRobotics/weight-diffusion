"""First-layer weight heatmap of one RL actor (paper Fig. 4a walking, Fig. 10
dancing and spin kick).

Top: the whole first layer (input blocks x 128 hidden units, pooled; see
analysis/common/heatmap.py). Bottom: the real weights of the joint_vel (left)
and joint_pos (right) inputs over 60 hidden units. Writes one figure per motion.

    python -m analysis.kinematic_prior.first_layer_heatmap                    # all three motions
    python -m analysis.kinematic_prior.first_layer_heatmap --motion walking
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt

from analysis.common.data import checkpoint, first_layer
from analysis.common.g1 import MOTIONS
from analysis.common.heatmap import Fonts, draw_t_block, t_geometry, vrange, zoom_vranges
from analysis.common.style import apply_style


def plot(motion: str, seed: int, out_dir: Path) -> None:
    w = first_layer(checkpoint(motion, "rl", seed))
    vmax = vrange(w)
    vmax_jp, vmax_jv = zoom_vranges(w, motion)
    fonts = Fonts()
    g = t_geometry(motion)

    top_margin, title_block, bottom_margin = 0.02, 0.20, 0.10
    fig_h = top_margin + title_block + g.overview_h + g.overview_to_zoom + g.zoom_h + bottom_margin
    fig = plt.figure(figsize=(g.fig_w, fig_h))
    fig.text(0.04, (fig_h - top_margin) / fig_h, MOTIONS[motion]["display"],
             fontsize=fonts.title, fontweight="bold", ha="left", va="top")
    draw_t_block(fig, fig_h, g, w, fig_h - top_margin - title_block, vmax, vmax_jp, vmax_jv, fonts)

    out = out_dir / f"first_layer_{motion}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    print(f"[saved] {out}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--motion", choices=["all", *MOTIONS], default="all")
    p.add_argument("--seed", type=int, default=0, help="Which RL actor (default: seed 0, as in the paper).")
    p.add_argument("--out-dir", default="outputs/analysis")
    args = p.parse_args()
    apply_style()
    for motion in (MOTIONS if args.motion == "all" else [args.motion]):
        plot(motion, args.seed, Path(args.out_dir))


if __name__ == "__main__":
    main()
