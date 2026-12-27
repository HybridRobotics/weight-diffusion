"""Kinematic prior in RL teachers and their distilled IL students (paper Fig. 6).

For each network, the importance of joint j in input block B (joint_pos or
joint_vel) is the L2 norm of the first-layer column that reads that joint,
normalized so the 29 values have mean 1. Curves are the mean over the 50
teacher/student pairs of each motion; RL is the light solid line, IL the
dashed line drawn on top.

    python -m analysis.rl_vs_il.rl_vs_il_joint_importance

Writes the figure and the plotted means (results JSON).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from analysis.common.data import checkpoint, checkpoints, first_layer, seed_of
from analysis.common.g1 import (JOINT_GROUP_COLORS, JOINT_GROUP_ORDER, JOINT_GROUPS,
                                MOTION_COLORS, MOTIONS, obs_slice)
from analysis.common.style import TEXTWIDTH_IN, apply_style

FS = 12
BLOCKS = ("joint_pos", "joint_vel")
ORDER = ["walking", "dancing", "spinkick"]
RL_STYLE = dict(ls="-", lw=2.7, alpha=0.4)
IL_STYLE = dict(ls=(0, (2.4, 1.5)), lw=3.9, alpha=1.0)


def darken(hex_color: str, factor: float = 1.15) -> str:
    r, g, b = (int(hex_color[i:i + 2], 16) for i in (1, 3, 5))
    return "#%02x%02x%02x" % tuple(max(0, round(c / factor)) for c in (r, g, b))


def tint(hex_color: str, frac: float = 0.10) -> str:
    """Blend toward white (opaque, so the shading looks the same on any background)."""
    r, g, b = (int(hex_color[i:i + 2], 16) for i in (1, 3, 5))
    return "#%02x%02x%02x" % tuple(round(c + (255 - c) * (1 - frac)) for c in (r, g, b))


def profile(w: np.ndarray, motion: str, block: str) -> np.ndarray:
    v = np.linalg.norm(w[:, obs_slice(motion, block)], axis=0)
    return v / v.mean()


def collect(motion: str) -> dict[str, dict[str, np.ndarray]]:
    """{block: {"rl": [n, 29], "il": [n, 29]}} over all teacher/student pairs."""
    out = {b: {"rl": [], "il": []} for b in BLOCKS}
    for path in checkpoints(motion, "rl"):
        w_rl = first_layer(path)
        w_il = first_layer(checkpoint(motion, "il", seed_of(path)))
        for b in BLOCKS:
            out[b]["rl"].append(profile(w_rl, motion, b))
            out[b]["il"].append(profile(w_il, motion, b))
    return {b: {k: np.stack(v) for k, v in d.items()} for b, d in out.items()}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="outputs/analysis/rl_vs_il_joint_importance.png")
    p.add_argument("--results", default="outputs/analysis/rl_vs_il_joint_importance.json")
    args = p.parse_args()
    apply_style()

    data = {m: collect(m) for m in ORDER}
    x = np.arange(29)
    fig = plt.figure(figsize=(TEXTWIDTH_IN, 2.75))
    gs = fig.add_gridspec(2, 1, hspace=0.06, left=0.075, right=0.995, top=0.99, bottom=0.10)
    for row, block in enumerate(BLOCKS):
        ax = fig.add_subplot(gs[row, 0])
        for g in JOINT_GROUP_ORDER:
            ax.axvspan(min(JOINT_GROUPS[g]) - 0.5, max(JOINT_GROUPS[g]) + 0.5,
                       color=tint(JOINT_GROUP_COLORS[g]), zorder=0)
        for g in JOINT_GROUP_ORDER[:-1]:
            ax.axvline(max(JOINT_GROUPS[g]) + 0.5, color="black", linestyle="--",
                       linewidth=0.4, alpha=0.55, zorder=1)
        for m in ORDER:
            c = MOTION_COLORS[m]
            ax.plot(x, data[m][block]["rl"].mean(0), color=c, marker="o", markersize=3.2,
                    zorder=3, **RL_STYLE)
            ax.plot(x, data[m][block]["il"].mean(0), color=darken(c), marker="o", markersize=3.2,
                    zorder=4, **IL_STYLE)
        ax.set_xlim(-0.5, 28.5)
        ax.grid(axis="y", linestyle=":", alpha=0.35, linewidth=0.3, zorder=0)
        ax.tick_params(axis="y", labelsize=FS)
        ticks = [0, 6, 12, 15, 22, 28]   # region boundaries and the two hip-pitch joints
        if row == len(BLOCKS) - 1:
            ax.set_xticks(ticks)
            ax.set_xticklabels([str(t + 1) for t in ticks], fontsize=FS)
        else:
            ax.set_xticks([])
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, lo + (hi - lo) * 1.30)
        for g in JOINT_GROUP_ORDER:
            xp = (min(JOINT_GROUPS[g]) + max(JOINT_GROUPS[g])) / 2 - (3 if g == "arms" else 0)
            ax.text(xp, 0.99, g.capitalize(), ha="center", va="top", fontsize=FS, fontweight="bold",
                    color=JOINT_GROUP_COLORS[g], transform=ax.get_xaxis_transform())
        ax.text(0.012, 0.99, block.replace("_", " "), transform=ax.transAxes, ha="left", va="top",
                fontsize=FS, fontweight="bold")
        if row == 0:
            handles = [Line2D([], [], color=col(MOTION_COLORS[m]), marker="o", ms=3.2,
                              label=f"{MOTIONS[m]['legend']} {name}", **style)
                       for name, style, col in (("RL", RL_STYLE, lambda z: z), ("IL", IL_STYLE, darken))
                       for m in ORDER]
            ax.legend(handles=handles, loc="upper right", bbox_to_anchor=(1.0, 0.88), fontsize=FS - 3,
                      frameon=True, framealpha=0.92, handlelength=1.6, borderpad=0.25, ncol=2,
                      columnspacing=0.9, labelspacing=0.2)
    fig.supylabel("Normalized per-joint average $|W|$", fontsize=FS, x=0.012)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=400, bbox_inches="tight")
    print(f"[saved] {out}")

    results = {m: {"n_pairs": int(len(data[m]["joint_pos"]["rl"])),
                   **{b: {k: data[m][b][k].mean(0).round(4).tolist() for k in ("rl", "il")} for b in BLOCKS}}
               for m in ORDER}
    Path(args.results).write_text(json.dumps(results, indent=1))
    print(f"[saved] {args.results}")


if __name__ == "__main__":
    main()
