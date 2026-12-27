"""Joint-wise first-layer weight distribution across motions (paper Fig. 4b).

For each RL actor, the importance of joint j in input block B (joint_pos or
joint_vel) is the mean |W| over the 128 hidden units of the column that reads
that joint:  attn[j] = mean_i |W1[i, B_j]|.  Each 29-vector is normalized to
mean 1, then the median and inter-quartile range over the 50 actors of each
motion are plotted. The narrow left panel averages the joints of each body
region (legs / waist / arms).

    python -m analysis.kinematic_prior.joint_importance

Writes the figure and the plotted medians (results JSON).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from analysis.common.data import checkpoints, first_layer
from analysis.common.g1 import (JOINT_GROUP_COLORS, JOINT_GROUP_ORDER, JOINT_GROUPS,
                                MOTION_COLORS, MOTIONS, obs_slice)
from analysis.common.style import TEXTWIDTH_IN, apply_style

FS = 8
BLOCKS = ("joint_pos", "joint_vel")
DRAW_ORDER = ["dancing", "spinkick", "walking"]      # walking on top
LEGEND_ORDER = ["walking", "dancing", "spinkick"]


def importance(motion: str) -> dict[str, np.ndarray]:
    """{block: [n_actors, 29]} per-joint mean |W|, each row normalized to mean 1."""
    rows = {b: [] for b in BLOCKS}
    for path in checkpoints(motion, "rl"):
        col = np.abs(first_layer(path)).mean(axis=0)
        for b in BLOCKS:
            v = col[obs_slice(motion, b)]
            rows[b].append(v / v.mean())
    return {b: np.stack(r) for b, r in rows.items()}


def _shade(ax, spans):
    for g, (lo, hi) in spans.items():
        ax.axvspan(lo, hi, color=JOINT_GROUP_COLORS[g], alpha=0.06, zorder=0)


def draw_joints(ax, data, show_xticks, region_labels):
    x = np.arange(29)
    _shade(ax, {g: (min(JOINT_GROUPS[g]) - 0.5, max(JOINT_GROUPS[g]) + 0.5) for g in JOINT_GROUP_ORDER})
    for g in JOINT_GROUP_ORDER[:-1]:
        ax.axvline(max(JOINT_GROUPS[g]) + 0.5, color="black", linestyle="--",
                   linewidth=0.4, alpha=0.55, zorder=1)
    for m in DRAW_ORDER:
        d, c = data[m], MOTION_COLORS[m]
        lo, hi = np.percentile(d, [25, 75], axis=0)
        ax.fill_between(x, lo, hi, color=c, alpha=0.18, linewidth=0, zorder=2)
        ax.plot(x, np.median(d, axis=0), color=c, linewidth=0.9, marker="o", markersize=2.2,
                zorder=3, label=f"{MOTIONS[m]['legend']} (n={len(d)})")
    ax.set_xlim(-0.5, 28.5)
    if show_xticks:
        ax.set_xticks(x)
        ax.set_xticklabels([str(i + 1) for i in x], fontsize=FS)
    else:
        ax.set_xticks([])
    ax.tick_params(axis="y", labelleft=False)
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, lo + (hi - lo) * (1.10 if region_labels else 1.30))
    if region_labels:
        for g in JOINT_GROUP_ORDER:
            xp = (min(JOINT_GROUPS[g]) + max(JOINT_GROUPS[g])) / 2 - (3 if g == "arms" else 0)
            ax.text(xp, 0.95, g.capitalize(), ha="center", va="top", fontsize=FS,
                    fontweight="bold", color=JOINT_GROUP_COLORS[g], transform=ax.get_xaxis_transform())
    ax.grid(axis="y", linestyle=":", alpha=0.35, linewidth=0.3, zorder=0)
    handles, labels = ax.get_legend_handles_labels()
    rank = {MOTIONS[m]["legend"]: i for i, m in enumerate(LEGEND_ORDER)}
    idx = sorted(range(len(labels)), key=lambda i: rank[labels[i].split(" (")[0]])
    ax.legend([handles[i] for i in idx], [labels[i] for i in idx], loc="upper right",
              fontsize=FS, frameon=True, framealpha=0.92, handlelength=1.2, borderpad=0.25)


def draw_regions(ax, data, show_xticks, region_labels):
    x = np.arange(3)
    _shade(ax, {g: (i - 0.5, i + 0.5) for i, g in enumerate(JOINT_GROUP_ORDER)})
    for m in DRAW_ORDER:
        r = np.stack([data[m][:, JOINT_GROUPS[g]].mean(axis=1) for g in JOINT_GROUP_ORDER], axis=1)
        lo, hi = np.percentile(r, [25, 75], axis=0)
        ax.fill_between(x, lo, hi, color=MOTION_COLORS[m], alpha=0.18, linewidth=0, zorder=2)
        ax.plot(x, np.median(r, axis=0), color=MOTION_COLORS[m], linewidth=0.9, marker="o",
                markersize=3.0, zorder=3)
    ax.set_xlim(-0.5, 2.5)
    if show_xticks:
        ax.set_xticks(x)
        ax.set_xticklabels([g.capitalize() for g in JOINT_GROUP_ORDER], rotation=90, fontsize=FS)
    else:
        ax.set_xticks([])
    ax.tick_params(axis="y", labelsize=FS)
    ax.grid(axis="y", linestyle=":", alpha=0.35, linewidth=0.3, zorder=0)
    if region_labels:
        for i, g in enumerate(JOINT_GROUP_ORDER):
            ax.text(i, 0.95, g[0].upper(), ha="center", va="top", fontsize=FS, fontweight="bold",
                    color=JOINT_GROUP_COLORS[g], transform=ax.get_xaxis_transform())


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="outputs/analysis/joint_importance.png")
    p.add_argument("--results", default="outputs/analysis/joint_importance.json")
    args = p.parse_args()
    apply_style()

    data = {m: importance(m) for m in MOTIONS}

    fig = plt.figure(figsize=(TEXTWIDTH_IN, 3.1))
    gs = fig.add_gridspec(2, 2, width_ratios=[0.7, 6.5], left=0.10, right=0.99,
                          top=0.97, bottom=0.20, hspace=0.16, wspace=0.04)
    for row, block in enumerate(BLOCKS):
        last = row == len(BLOCKS) - 1
        per_motion = {m: data[m][block] for m in MOTIONS}
        ax = fig.add_subplot(gs[row, 1])
        draw_joints(ax, per_motion, show_xticks=last, region_labels=not last)
        ax_r = fig.add_subplot(gs[row, 0], sharey=ax)
        draw_regions(ax_r, per_motion, show_xticks=last, region_labels=not last)
    fig.supylabel(r"Normalized per-joint average $|W|$  (mean = 1)", fontsize=FS, x=0.028)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=1200, bbox_inches="tight")
    print(f"[saved] {out}")

    results = {m: {"n": int(len(data[m]["joint_pos"])),
                   **{b: {"median": np.median(data[m][b], axis=0).round(4).tolist(),
                          "region_median": {g: float(np.median(data[m][b][:, JOINT_GROUPS[g]].mean(axis=1)).round(4))
                                            for g in JOINT_GROUP_ORDER}}
                      for b in BLOCKS}}
               for m in MOTIONS}
    Path(args.results).write_text(json.dumps(results, indent=1))
    print(f"[saved] {args.results}")


if __name__ == "__main__":
    main()
