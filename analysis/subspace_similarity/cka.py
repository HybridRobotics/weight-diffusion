"""First-layer subspace similarity within and across motions (paper Fig. 9, App. XI-B).

The three motions share only the joint_pos (29) and joint_vel (29) inputs, so
each first layer is restricted to those 58 columns, W in R^{128 x 58}. Two
networks are compared with linear CKA on the input Gram matrices K = W^T W:

    CKA(A, B) = <K_A, K_B>_F / (||K_A||_F ||K_B||_F)

The hidden units are not matched, and need not be: K is invariant to permuting
them. Bars are the median over 200 random network pairs per condition (within
a motion: pairs of different seeds; across motions: one network from each);
whiskers are the 5th / 95th percentiles.

    python -m analysis.subspace_similarity.cka
"""
from __future__ import annotations

import argparse
import json
from itertools import combinations, product
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from analysis.common.data import checkpoints, first_layer
from analysis.common.g1 import MOTIONS, obs_slice
from analysis.common.style import apply_style

ORDER = ["dancing", "spinkick", "walking"]
WITHIN_COLORS = {"dancing": "#F4B07F", "spinkick": "#F5E195", "walking": "#ED9A9A"}
CROSS_COLORS = {frozenset(["dancing", "spinkick"]): "#8DB5DC",
                frozenset(["dancing", "walking"]): "#86CFA4",
                frozenset(["spinkick", "walking"]): "#B6A0DA"}


def shared_columns(w: np.ndarray, motion: str) -> np.ndarray:
    return np.concatenate([w[:, obs_slice(motion, "joint_pos")],
                           w[:, obs_slice(motion, "joint_vel")]], axis=1)   # [128, 58]


def linear_cka(a: np.ndarray, b: np.ndarray) -> float:
    ka, kb = a.T @ a, b.T @ b
    return float(np.sum(ka * kb) / (np.linalg.norm(ka) * np.linalg.norm(kb)))


def pair_ckas(xs, ys, pairs):
    return np.array([linear_cka(xs[i], ys[j]) for i, j in pairs])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n-pairs", type=int, default=200)
    p.add_argument("--rng-seed", type=int, default=0)
    p.add_argument("--out", default="outputs/analysis/cka.png")
    p.add_argument("--results", default="outputs/analysis/cka.json")
    args = p.parse_args()

    rng = np.random.default_rng(args.rng_seed)

    def sample(pairs):
        if len(pairs) <= args.n_pairs:
            return pairs
        return [pairs[i] for i in rng.choice(len(pairs), args.n_pairs, replace=False)]

    nets = {m: [shared_columns(first_layer(q), m) for q in checkpoints(m, "rl")] for m in ORDER}

    conditions, results = [], {"n_pairs": args.n_pairs, "conditions": {}}
    for m in ORDER:
        pairs = sample(list(combinations(range(len(nets[m])), 2)))
        conditions.append((f"within {MOTIONS[m]['display']}", WITHIN_COLORS[m], pair_ckas(nets[m], nets[m], pairs)))
    for a, b in combinations(ORDER, 2):
        pairs = sample(list(product(range(len(nets[a])), range(len(nets[b])))))
        label = f"{MOTIONS[a]['display']}  ×  {MOTIONS[b]['display']}"
        conditions.append((label, CROSS_COLORS[frozenset([a, b])], pair_ckas(nets[a], nets[b], pairs)))

    for label, _, c in conditions:
        results["conditions"][label] = {"median": float(np.median(c)), "p5": float(np.percentile(c, 5)),
                                        "p95": float(np.percentile(c, 95)), "n": int(len(c))}
        print(f"  {label:<24} CKA median {np.median(c):.3f}")

    apply_style()
    mpl.rcParams.update({"font.size": 7, "axes.labelsize": 6, "xtick.labelsize": 5, "ytick.labelsize": 5})
    fig = plt.figure(figsize=(2.4, 1.45))
    ax = fig.add_subplot(fig.add_gridspec(1, 1, left=0.16, right=0.97, top=0.95, bottom=0.40)[0, 0])
    for x, (label, color, c) in enumerate(conditions):
        med, lo, hi = np.median(c), np.percentile(c, 5), np.percentile(c, 95)
        ax.bar(x, med, width=0.55, color=color, alpha=0.85, edgecolor="white", linewidth=0.4, zorder=2)
        ax.plot([x, x], [lo, hi], color="#444444", linewidth=0.6, zorder=3)
        for y in (lo, hi):
            ax.plot([x - 0.05, x + 0.05], [y, y], color="#444444", linewidth=0.6, zorder=3)
        offset = (0.060 if med > 0.85 else 0.025) + (0.020 if x == 0 else 0.0)
        ax.text(x, med + offset, f"{med:.2f}", ha="center", va="bottom", fontsize=3.5)
    ax.axhline(1.0, color="#5FA46B", linestyle="--", linewidth=0.6, alpha=0.8)
    ax.text(len(conditions) - 0.55, 1.018, "perfect alignment (CKA = 1)", ha="right",
            va="bottom", fontsize=4, color="#5FA46B")
    ax.set_xticks(range(len(conditions)))
    ax.set_xticklabels([c[0] for c in conditions], rotation=18, ha="right")
    ax.set_ylim(0.0, 1.12)
    ax.set_ylabel("Linear CKA")
    ax.grid(axis="y", linestyle=":", alpha=0.35)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    Path(args.results).write_text(json.dumps(results, indent=1))
    print(f"[saved] {out}\n[saved] {args.results}")


if __name__ == "__main__":
    main()
