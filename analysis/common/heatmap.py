"""First-layer weight heatmaps (Figs. 4a, 5, 7, 10, 11).

The overview panel is a schematic of the whole first layer: input rows are
grouped by observation block, wide blocks (>= 10 dims) are downsampled 2x along
the input axis and the 128 hidden units are binned along the other axis. Both
reductions use signed max-abs pooling (each bin keeps its largest-magnitude
value, sign included), so strong weights stay visible and positive/negative
values cannot cancel. The zoom panels show the real, un-pooled weights of the
29 `joint_pos` / `joint_vel` input columns over 60 hidden units.
"""
from __future__ import annotations

from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import ConnectionPatch, Rectangle

from analysis.common.g1 import JOINT_GROUPS, MOTIONS, obs_slice
from analysis.common.style import heatmap_axes

DISPLAY_LABEL = {
    "base_lin_vel": "lin_vel",
    "base_ang_vel": "ang_vel",
    "projected_gravity": "gravity",
}
ROWS_PER_GROUP = 3      # display rows for a narrow observation block
NARROW = 10             # blocks with fewer dims are "narrow"
WIDE_Y_UNITS = 2.0      # vertical units for a wide block in the overview
PERCENTILE = 99.5       # colour range = this percentile of |w|
ZOOM_WIDTH = 60         # hidden units shown in each zoom panel
ZOOM_START_JP = 68      # joint_pos zoom: hidden units 68..127
ZOOM_START_JV = 0       # joint_vel zoom: hidden units 0..59


@dataclass
class Fonts:
    group: float = 12     # observation-block / body-region labels, "Input dim"
    label: float = 12     # axis labels
    title: float = 12     # bold figure / half titles
    tick: float = 10
    cbar_tick: float = 10
    cbar_label: float = 12

    def smaller(self, d: float) -> "Fonts":
        return Fonts(self.group - d, self.label, self.title - d, self.tick,
                     self.cbar_tick - d, self.cbar_label)


def vrange(w: np.ndarray) -> float:
    return float(np.percentile(np.abs(w), PERCENTILE))


def _pool(arr: np.ndarray, axis: int, target: int) -> np.ndarray:
    """Signed max-abs pooling of `arr` along `axis` down to `target` bins."""
    if arr.shape[axis] <= target:
        return arr
    out = []
    for idx in np.array_split(np.arange(arr.shape[axis]), target):
        sub = np.take(arr, idx, axis=axis)
        arg = np.expand_dims(np.argmax(np.abs(sub), axis=axis), axis)
        out.append(np.take_along_axis(sub, arg, axis=axis).squeeze(axis))
    return np.stack(out, axis=axis)


def group_units(motion: str) -> list[float]:
    return [WIDE_Y_UNITS if d >= NARROW else 1.0 for _, d in MOTIONS[motion]["obs"]]


def group_y_range(motion: str, name: str) -> tuple[float, float]:
    """Vertical extent of observation block `name` in overview coordinates."""
    y = 0.0
    for (group, _), units in zip(MOTIONS[motion]["obs"], group_units(motion)):
        if group == name:
            return y, y + units
        y += units
    raise KeyError(name)


def draw_overview(ax, w: np.ndarray, motion: str, vmax: float, target_cols: int,
                  fonts: Fonts, input_dim_xy=(-0.38, 0.50), labels: bool = True,
                  hidden_axis: bool = False) -> None:
    out_dim, in_dim = w.shape
    groups = MOTIONS[motion]["obs"]
    units = group_units(motion)

    slabs, start = [], 0
    for _, dim in groups:
        slab = w.T[start:start + dim]
        if dim >= NARROW:
            slab = _pool(slab, axis=0, target=(dim + 1) // 2)
        slabs.append(slab)
        start += dim
    cells = _pool(np.vstack(slabs), axis=1, target=target_cols)

    y_edges = [0.0]
    for slab, u in zip(slabs, units):
        y0 = y_edges[-1]
        y_edges += [y0 + i * u / slab.shape[0] for i in range(1, slab.shape[0] + 1)]
    x_edges = np.linspace(0, out_dim, target_cols + 1)

    ax.pcolormesh(x_edges, np.array(y_edges), cells, vmin=-vmax, vmax=vmax,
                  shading="flat", cmap="RdBu_r", rasterized=True)
    ax.set_xlim(0, out_dim)
    ax.set_ylim(sum(units), 0)
    heatmap_axes(ax)
    ax.set_yticks([])
    ax.tick_params(axis="y", left=False)
    if hidden_axis:
        ax.set_xlabel(f"Hidden dim ({out_dim})", fontsize=fonts.label, labelpad=-2)
        ax.set_xticks([0, out_dim - 1])
        ax.tick_params(axis="x", labelsize=fonts.tick, pad=1.5, length=2, width=0.5)
    else:
        ax.set_xticks([])
        ax.tick_params(axis="x", bottom=False)

    y = 0.0
    for u in units[:-1]:
        y += u
        ax.axhline(y, color="black", linestyle="--", linewidth=0.4, alpha=0.85)
    if not labels:
        return
    y = 0.0
    for (name, dim), u in zip(groups, units):
        ax.annotate(f"{DISPLAY_LABEL.get(name, name)} [{dim}]",
                    xy=(-0.015, y + u / 2), xycoords=("axes fraction", "data"),
                    ha="right", va="center", fontsize=fonts.group, annotation_clip=False)
        y += u
    ax.annotate(f"Input dim ({in_dim})", xy=input_dim_xy, xycoords="axes fraction",
                ha="center", va="center", rotation=90, fontsize=fonts.group,
                annotation_clip=False)


def draw_zoom(ax, w: np.ndarray, cols: slice, start: int, vmax: float,
              fonts: Fonts, region_labels: bool) -> None:
    """Un-pooled weights of one 29-joint block over hidden units [start, start+60)."""
    sub = w.T[cols, start:start + ZOOM_WIDTH]
    ax.imshow(sub, vmin=-vmax, vmax=vmax, aspect="auto", cmap="RdBu_r",
              interpolation="nearest", extent=(start, start + ZOOM_WIDTH, sub.shape[0], 0))
    heatmap_axes(ax)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.tick_params(axis="both", bottom=False, left=False)
    b = 0
    for name in ("legs", "waist"):
        b += len(JOINT_GROUPS[name])
        ax.axhline(b, color="black", linestyle="--", linewidth=0.4, alpha=0.85)
    if region_labels:
        y = 0
        for name in ("legs", "waist", "arms"):
            n = len(JOINT_GROUPS[name])
            ax.annotate(f"{name} [{n}]", xy=(-0.015, y + n / 2),
                        xycoords=("axes fraction", "data"), ha="right", va="center",
                        fontsize=fonts.group, annotation_clip=False)
            y += n


def _colorbar(fig, rect, vmin, vmax, fonts, cmap="RdBu_r"):
    cax = fig.add_axes(rect)
    sm = plt.cm.ScalarMappable(norm=plt.Normalize(vmin=vmin, vmax=vmax), cmap=cmap)
    cb = fig.colorbar(sm, cax=cax)
    cb.ax.tick_params(labelsize=fonts.cbar_tick, width=0.5, length=2, pad=1.5)
    cb.outline.set_linewidth(0.5)
    return cb


# ---------------------------------------------------------------------------
# T-shaped block: overview on top, joint_vel zoom (left) and joint_pos zoom
# (right) below it, boxes + dashed guide lines linking them. All sizes in inches.
# ---------------------------------------------------------------------------

@dataclass
class TGeometry:
    motion: str
    overview_w: float
    overview_h: float
    target_cols: int
    zoom_w: float
    zoom_h: float
    fig_w: float
    c_left: float           # joint_vel zoom
    b_left: float           # joint_pos zoom
    overview_left: float
    cbar_gap: float = 0.12
    cbar_thick: float = 0.10
    overview_to_zoom: float = 0.30   # vertical gap overview bottom -> zoom top


def t_geometry(motion: str, panel_w: float = 3.4, panel_h: float = 1.60,
               overview_to_zoom: float = 0.30) -> TGeometry:
    n_groups = len(MOTIONS[motion]["obs"])
    total_units = sum(group_units(motion))
    cell = panel_h / (ROWS_PER_GROUP * n_groups)
    target_cols = max(1, round(panel_w / cell))
    overview_w = target_cols * cell
    overview_h = total_units * panel_h / n_groups
    zoom_h = panel_h
    zoom_w = ZOOM_WIDTH * zoom_h / 29
    labels_pad, cbar_gap, cbar_thick, cbar_label, mid_gap, right = 0.50, 0.12, 0.10, 0.25, 0.13, 0.05
    fig_w = (labels_pad + 2 * (zoom_w + cbar_gap + cbar_thick + cbar_label) + mid_gap + right)
    c_left = labels_pad
    b_left = c_left + zoom_w + cbar_gap + cbar_thick + cbar_label + mid_gap
    return TGeometry(motion, overview_w, overview_h, target_cols, zoom_w, zoom_h, fig_w,
                     c_left, b_left, (fig_w - overview_w) / 2, cbar_gap, cbar_thick,
                     overview_to_zoom)


def draw_t_block(fig, fig_h: float, g: TGeometry, w: np.ndarray, top: float,
                 vmax: float, vmax_jp: float, vmax_jv: float, fonts: Fonts):
    """Draw one T block whose overview top edge is at `top` (inches from the
    figure bottom). Returns (joint_vel zoom axes, joint_pos zoom axes, zoom bottom)."""
    fw, fh = g.fig_w, fig_h
    o_bot = top - g.overview_h
    z_top = o_bot - g.overview_to_zoom
    z_bot = z_top - g.zoom_h
    jp, jv = obs_slice(g.motion, "joint_pos"), obs_slice(g.motion, "joint_vel")

    ax_o = fig.add_axes([g.overview_left / fw, o_bot / fh, g.overview_w / fw, g.overview_h / fh])
    draw_overview(ax_o, w, g.motion, vmax, g.target_cols, fonts)
    jp_y0, jp_y1 = group_y_range(g.motion, "joint_pos")
    jv_y0, jv_y1 = group_y_range(g.motion, "joint_vel")
    for x0, y0, y1 in ((ZOOM_START_JP, jp_y0, jp_y1), (ZOOM_START_JV, jv_y0, jv_y1)):
        ax_o.add_patch(Rectangle((x0, y0), ZOOM_WIDTH, y1 - y0, fill=False,
                                 edgecolor="black", linewidth=2.0, zorder=10))

    ax_b = fig.add_axes([g.b_left / fw, z_bot / fh, g.zoom_w / fw, g.zoom_h / fh])
    draw_zoom(ax_b, w, jp, ZOOM_START_JP, vmax_jp, fonts, region_labels=False)
    ax_c = fig.add_axes([g.c_left / fw, z_bot / fh, g.zoom_w / fw, g.zoom_h / fh])
    draw_zoom(ax_c, w, jv, ZOOM_START_JV, vmax_jv, fonts, region_labels=True)

    for ax_z, x0, y1 in ((ax_b, ZOOM_START_JP, jp_y1), (ax_c, ZOOM_START_JV, jv_y1)):
        for x in (x0, x0 + ZOOM_WIDTH):
            fig.add_artist(ConnectionPatch(
                xyA=(x, y1), coordsA=ax_o.transData, xyB=(x, 0), coordsB=ax_z.transData,
                color="black", linestyle=(0, (6, 4)), linewidth=1.6, alpha=0.95, zorder=5))

    cw = g.cbar_thick / fw
    _colorbar(fig, [(g.overview_left + g.overview_w + g.cbar_gap) / fw, o_bot / fh,
                    cw, g.overview_h / fh], -vmax, vmax, fonts)
    _colorbar(fig, [(g.c_left + g.zoom_w + g.cbar_gap) / fw, z_bot / fh, cw, g.zoom_h / fh],
              -vmax_jv, vmax_jv, fonts)
    _colorbar(fig, [(g.b_left + g.zoom_w + g.cbar_gap) / fw, z_bot / fh, cw, g.zoom_h / fh],
              -vmax_jp, vmax_jp, fonts)
    return ax_c, ax_b, z_bot


def zoom_vranges(w: np.ndarray, motion: str) -> tuple[float, float]:
    """(joint_pos, joint_vel) colour ranges, each from its own 29 input columns."""
    return (vrange(w[:, obs_slice(motion, "joint_pos")]),
            vrange(w[:, obs_slice(motion, "joint_vel")]))
