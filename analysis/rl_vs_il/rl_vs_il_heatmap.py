"""First layer of an RL teacher (top) and its distilled IL student (bottom)
(paper Fig. 5 for walking, Fig. 11 for dancing and spin kick).

Both halves use the teacher's colour ranges, so differences in magnitude after
distillation are visible directly. Student k was distilled from teacher k and
starts from the same initialization.

Writes one figure per motion.

    python -m analysis.rl_vs_il.rl_vs_il_heatmap                              # all three motions
    python -m analysis.rl_vs_il.rl_vs_il_heatmap --motion walking --compact   # Fig. 5 layout
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt

from analysis.common.data import checkpoint, first_layer
from analysis.common.g1 import MOTIONS
from analysis.common.heatmap import Fonts, draw_t_block, t_geometry, vrange, zoom_vranges
from analysis.common.style import apply_style

PT = 1 / 72


def plot(motion: str, seed: int, compact: bool, out_dir: Path) -> None:
    w_rl = first_layer(checkpoint(motion, "rl", seed))
    w_il = first_layer(checkpoint(motion, "il", seed))
    vmax = vrange(w_rl)
    vmax_jp, vmax_jv = zoom_vranges(w_rl, motion)

    fonts = Fonts().smaller(1) if compact else Fonts()
    overview_to_zoom = (0.05 + (0.05 - 2.5 * PT) + 10 * PT + 0.02) if compact else 0.30
    inter_half_gap = (0.30 - 2.5 * PT) if compact else 0.30
    g = t_geometry(motion, overview_to_zoom=overview_to_zoom)

    top_margin, first_gap, header, header_gap, bottom_margin = 0.02, 0.10, 0.22, 0.06, 0.10
    half_h = header + header_gap + g.overview_h + g.overview_to_zoom + g.zoom_h
    fig_h = top_margin + first_gap + 2 * half_h + inter_half_gap + bottom_margin
    fig = plt.figure(figsize=(g.fig_w, fig_h))

    rl_top = fig_h - top_margin - first_gap - header - header_gap
    il_top = rl_top - half_h - inter_half_gap + header + header_gap
    for w, top, label in ((w_rl, rl_top, "Reinforcement\nLearning"), (w_il, il_top, "Imitation\nLearning")):
        fig.text(0.04, (top - 0.05) / fig_h, label, fontsize=fonts.title, fontweight="bold",
                 ha="left", va="top")
        draw_t_block(fig, fig_h, g, w, top, vmax, vmax_jp, vmax_jv, fonts)
    if compact:
        fig.text(0.5, (rl_top + 0.04) / fig_h, f"Hidden dim ({w_rl.shape[0]})",
                 fontsize=fonts.label - 1, ha="center", va="bottom")

    out = out_dir / f"rl_vs_il_{motion}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    print(f"[saved] {out}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--motion", choices=["all", *MOTIONS], default="all")
    p.add_argument("--seed", type=int, default=0, help="Teacher/student pair (default: seed 0, as in the paper).")
    p.add_argument("--compact", action="store_true",
                   help="Main-text layout of Fig. 5: 1 pt smaller labels, tighter spacing, "
                        "'Hidden dim' caption on top.")
    p.add_argument("--out-dir", default="outputs/analysis")
    args = p.parse_args()
    apply_style()
    for motion in (MOTIONS if args.motion == "all" else [args.motion]):
        plot(motion, args.seed, args.compact, Path(args.out_dir))


if __name__ == "__main__":
    main()
