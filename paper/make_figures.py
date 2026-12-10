"""Generate all publication figures for the Afterimage paper (zero PyTorch).

Data-to-figure mapping:
  * figures/fig1_task.pdf
      Simulator-derived top-down junction map + 4x nearest-neighbor 48x64 rendered frames
      for development layout seed 1997000 (dir_a=0 East [front], dir_b=1 South [side]),
      rendered directly via afterimage.environment (pure NumPy, zero PyTorch).
      Asserts bit-for-bit pixel identity of the two right-hand glimpse frames.
  * figures/fig2_reversal.pdf
      Cohort C & D locked summaries:
        docs/evidence/confirmatory-r3-cd/cohortC_summary.json
        docs/evidence/confirmatory-r3-cd/cohortD_summary.json
  * figures/fig3_mechanism.pdf
      Schematic + archived real gate trace (dev30 idx=10, seed 1729):
        paper/data/gate_trace_dev30_s1729_idx10.json
      + archived pooled & post hoc common-start hidden-answer loss counts:
        paper/data/transition_audit_cd.json
  * figures/fig4_failures_stress.pdf
      Cohort C & D locked summaries:
        docs/evidence/confirmatory-r3-cd/cohortC_summary.json
        docs/evidence/confirmatory-r3-cd/cohortD_summary.json

Run from the repository root (or standalone bundle with paper/data and docs/evidence):
  python paper/make_figures.py
"""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_UP
import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

# Guarantee zero-PyTorch execution even in environments where torch is installed
sys.modules.setdefault("torch", None)

PAPER_DIR = Path(__file__).resolve().parent
ROOT = PAPER_DIR.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from afterimage.environment import DEFAULT_SHAPE, World, build_map
from afterimage._vendor import world_gen

# ---------------------------------------------------------------------------
# Consistent colorblind-accessible visual system (color = model, shape = cohort)
# ---------------------------------------------------------------------------
COL_SEL = "#0F766E"      # Deep teal       — Selective (r3-selective)
COL_ENC = "#C2410C"      # Vermilion       — Learned whole-frame (r3-enc-conf)
COL_V2  = "#475569"      # Dark slate      — Frozen v2
COL_V2R = "#B45309"      # Warm amber      — Recalibrated v2
COL_NOM = "#2563EB"      # Royal blue      — Ablation: Without movement
COL_NOC = "#7C3AED"      # Violet          — Ablation: Without content
COL_INK = "#0F172A"
COL_MUT = "#64748B"
COL_GRD = "#E2E8F0"

CARDINAL_DIRS = (
    (1, 0, 0.0),
    (0, 1, math.pi / 2.0),
    (-1, 0, math.pi),
    (0, -1, 3.0 * math.pi / 2.0),
)


def _r1(val: float) -> str:
    """Standard half-up rounding to 1 decimal place (matches prose rounding convention)."""
    return str(Decimal(str(val)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def _r2(val: float) -> str:
    """Standard half-up rounding to 2 decimal places."""
    return str(Decimal(str(val)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def _setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 8.5,
            "axes.titlesize": 9.0,
            "axes.labelsize": 8.5,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "legend.fontsize": 7.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.8,
            "xtick.color": "#334155",
            "ytick.color": "#334155",
            "text.color": COL_INK,
        }
    )


def _make_two_fact_world_notorch(seed: int, dir_a: int, dir_b: int, f_a: int, f_b: int, heading_dir: int) -> World:
    """Pure-NumPy mirror of afterimage.selective_update.make_two_fact_world."""
    base_grid, color = build_map(seed)
    g = base_grid.copy()
    g.flags.writeable = True
    c0, r0 = world_gen.MAP_SIZE // 2, world_gen.MAP_SIZE // 2
    dxa, dya, _ = CARDINAL_DIRS[dir_a]
    dxb, dyb, _ = CARDINAL_DIRS[dir_b]
    for d in (1, 2, 3, 4):
        g[r0 + d * dya, c0 + d * dxa] = 0
        g[r0 + d * dyb, c0 + d * dxb] = 0
    g[r0 + 2 * dya, c0 + 2 * dxa] = int(f_a)
    g[r0 + 2 * dyb, c0 + 2 * dxb] = int(f_b)
    g.flags.writeable = False
    w = World.__new__(World)
    w.seed = seed
    w.shape = tuple(DEFAULT_SHAPE)
    w.variant = "standard"
    w.grid = g
    w.color = color
    _, _, ang = CARDINAL_DIRS[heading_dir]
    w.pose = (world_gen.MAP_SIZE / 2 + 0.5, world_gen.MAP_SIZE / 2 + 0.5, ang % math.tau)
    return w


def _upscale_nn(frame: np.ndarray, factor: int = 4) -> np.ndarray:
    """Integer nearest-neighbor upscale so PDF viewers keep crisp simulator pixels."""
    return np.repeat(np.repeat(frame, factor, axis=0), factor, axis=1)


def _save_both(fig: plt.Figure, out_dir: Path, stem: str, save_png: bool = True) -> None:
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight")
    if save_png:
        fig.savefig(out_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


# ===========================================================================
# FIGURE 1: Self-explanatory Counterfactual Junction Task (7.2 x 4.35 in)
# ===========================================================================
def make_fig1_task(out_dir: Path, save_png: bool = True) -> None:
    seed = 1997000
    w_hist = {h: _make_two_fact_world_notorch(seed, 0, 1, 1, h, heading_dir=1) for h in (1, 0)}
    w_hist_front = {h: _make_two_fact_world_notorch(seed, 0, 1, 1, h, heading_dir=0) for h in (1, 0)}
    w_glimpse = {h: _make_two_fact_world_notorch(seed, 0, 1, 0, h, heading_dir=0) for h in (1, 0)}

    img_glimpse_1 = w_glimpse[1].observe()
    img_glimpse_0 = w_glimpse[0].observe()
    assert np.array_equal(img_glimpse_1, img_glimpse_0), "Glimpse frames must be bit-for-bit identical!"
    n_bytes = int(img_glimpse_1.size)

    fig = plt.figure(figsize=(7.25, 4.35))
    fig.patch.set_facecolor("#FFFFFF")
    gs = GridSpec(
        2, 5, figure=fig,
        width_ratios=[1.16, 1.0, 1.0, 1.0, 1.24],
        wspace=0.16, hspace=0.34,
        left=0.055, right=0.985, top=0.80, bottom=0.06,
    )

    # Top grouping headers positioned cleanly above their respective columns
    fig.text(0.145, 0.945, "World Truth (Reader Only)", ha="center", va="center",
             fontsize=7.9, fontweight="bold", color="#334155",
             bbox=dict(boxstyle="round,pad=0.28", facecolor="#F1F5F9", edgecolor="#CBD5E1", lw=0.8))
    fig.text(0.515, 0.945, "Agent Observations (Actual 48×64 Simulator Frames)", ha="center", va="center",
             fontsize=7.9, fontweight="bold", color=COL_SEL,
             bbox=dict(boxstyle="round,pad=0.28", facecolor="#F0FDFA", edgecolor="#99F6E4", lw=0.8))
    fig.text(0.875, 0.945, "Camera Off Again", ha="center", va="center",
             fontsize=7.9, fontweight="bold", color="#7C2D12",
             bbox=dict(boxstyle="round,pad=0.28", facecolor="#FFF7ED", edgecolor="#FDBA74", lw=0.8))

    col_titles = [
        "Target map\n(simulator grid)",
        "1. Earlier side\n(camera ON, t=0)",
        "2. Earlier front\n(camera ON, t=6)",
        "3. New glimpse\n(camera ON, t=9)",
        "4. Required dark answers\n(camera OFF)",
    ]

    row_meta = [
        (1, "Row A:\nSide BLOCKED", "WALL", "#DC2626", "#FEF2F2"),
        (0, "Row B:\nSide OPEN",    "OPEN", COL_SEL,   "#F0FDFA"),
    ]

    glimpse_axes = []
    for row_idx, (hidden_val, row_lbl, side_word, side_col, side_bg) in enumerate(row_meta):
        # --- Col 0: Simulator-derived top-down map cropped around junction (6,6) ---
        ax_m = fig.add_subplot(gs[row_idx, 0])
        grid = w_glimpse[hidden_val].grid
        r_min, r_max = 4, 11
        c_min, c_max = 4, 11
        sub = grid[r_min:r_max, c_min:c_max]

        for rr in range(sub.shape[0]):
            for cc in range(sub.shape[1]):
                gx, gy = c_min + cc, r_min + rr
                is_wall = int(sub[rr, cc]) == 1
                fc = "#334155" if is_wall else "#F8FAFC"
                ec = "#CBD5E1"
                if (gx, gy) == (8, 6):
                    fc = "#CCFBF1"
                    ec = COL_SEL
                elif (gx, gy) == (6, 8):
                    fc = "#FCA5A5" if hidden_val == 1 else "#CCFBF1"
                    ec = side_col
                ax_m.add_patch(patches.Rectangle((gx, gy), 1.0, 1.0, facecolor=fc, edgecolor=ec, lw=0.6))

        # Exact 60-degree camera FOV wedge at (6.5, 6.5) facing East
        wedge = patches.Wedge((6.5, 6.5), 4.1, -30, 30, facecolor="#0EA5E9", alpha=0.22,
                              edgecolor="#0284C7", lw=0.9, zorder=4)
        ax_m.add_patch(wedge)

        ax_m.scatter([6.5], [6.5], s=26, color=COL_INK, zorder=6)
        ax_m.annotate("", xy=(7.65, 6.5), xytext=(6.5, 6.5),
                      arrowprops=dict(arrowstyle="-|>", color=COL_INK, lw=1.1, mutation_scale=8), zorder=7)
        arc = patches.FancyArrowPatch((6.5, 7.35), (7.35, 6.5), connectionstyle="arc3,rad=-0.35",
                                      arrowstyle="-|>", color="#64748B", lw=0.85, ls="--", mutation_scale=7, zorder=5)
        ax_m.add_patch(arc)

        ax_m.text(8.5, 6.5, "F", ha="center", va="center", fontsize=7.6, fontweight="bold", color=COL_SEL, zorder=8)
        ax_m.text(6.5, 8.5, "S", ha="center", va="center", fontsize=7.6, fontweight="bold",
                  color="#991B1B" if hidden_val == 1 else COL_SEL, zorder=8)
        ax_m.text(8.75, 4.95, "Front: open\n(in FOV)", ha="center", va="center", fontsize=6.1,
                  color="#0369A1", fontweight="bold", zorder=8,
                  bbox=dict(boxstyle="round,pad=0.14", facecolor="#FFFFFF", edgecolor="none", alpha=0.88))
        ax_m.text(8.95, 8.65, f"Side: {side_word.lower()}\n(outside FOV)", ha="center", va="center",
                  fontsize=6.1, color=side_col, fontweight="bold", zorder=8,
                  bbox=dict(boxstyle="round,pad=0.14", facecolor="#FFFFFF", edgecolor="none", alpha=0.88))

        ax_m.set_xlim(c_min, c_max)
        ax_m.set_ylim(r_max, r_min)
        ax_m.set_aspect("equal")
        ax_m.set_xticks([])
        ax_m.set_yticks([])
        for sp in ax_m.spines.values():
            sp.set_edgecolor("#94A3B8")
            sp.set_linewidth(0.8)
        ax_m.set_ylabel(row_lbl, fontsize=8.0, fontweight="bold", color=side_col, labelpad=6)
        if row_idx == 0:
            ax_m.set_title(col_titles[0], fontsize=7.7, fontweight="bold", pad=7)

        # --- Cols 1, 2, 3: Actual 48x64 simulator frames ---
        frames = [
            (w_hist[hidden_val].observe(),       f"Side: {side_word}", side_col),
            (w_hist_front[hidden_val].observe(), "Front: WALL (wrong)", "#B91C1C"),
            (w_glimpse[hidden_val].observe(),    "Front: OPEN (true)", COL_SEL),
        ]
        for c_off, (fr, pill, pcol) in enumerate(frames, start=1):
            ax_f = fig.add_subplot(gs[row_idx, c_off])
            ax_f.imshow(_upscale_nn(fr, 4), interpolation="nearest")
            ax_f.set_xticks([])
            ax_f.set_yticks([])
            for sp in ax_f.spines.values():
                sp.set_edgecolor(COL_SEL if c_off == 3 else "#94A3B8")
                sp.set_linewidth(1.5 if c_off == 3 else 0.8)
            ax_f.text(0.5, -0.10, pill, transform=ax_f.transAxes, ha="center", va="top",
                      fontsize=7.0, fontweight="bold", color=pcol)
            if row_idx == 0:
                ax_f.set_title(col_titles[c_off], fontsize=7.7, fontweight="bold", pad=7)
            if c_off == 3:
                glimpse_axes.append(ax_f)

        # --- Col 4: Required dark answers box ---
        ax_q = fig.add_subplot(gs[row_idx, 4])
        ax_q.axis("off")
        if row_idx == 0:
            ax_q.set_title(col_titles[4], fontsize=7.7, fontweight="bold", pad=7)

        ax_q.add_patch(patches.FancyBboxPatch(
            (0.04, 0.54), 0.92, 0.39, boxstyle="round,pad=0.03,rounding_size=0.06",
            facecolor="#F0FDFA", edgecolor=COL_SEL, lw=1.0, transform=ax_q.transAxes
        ))
        ax_q.text(0.50, 0.79, "Front (visible): OPEN", transform=ax_q.transAxes,
                  ha="center", va="center", fontsize=7.2, fontweight="bold", color=COL_SEL)
        ax_q.text(0.50, 0.62, "Revise old wall belief", transform=ax_q.transAxes,
                  ha="center", va="center", fontsize=6.6, color="#334155")

        ax_q.add_patch(patches.FancyBboxPatch(
            (0.04, 0.06), 0.92, 0.39, boxstyle="round,pad=0.03,rounding_size=0.06",
            facecolor=side_bg, edgecolor=side_col, lw=1.0, transform=ax_q.transAxes
        ))
        ax_q.text(0.50, 0.31, f"Side (hidden): {side_word}", transform=ax_q.transAxes,
                  ha="center", va="center", fontsize=7.2, fontweight="bold", color=side_col)
        ax_q.text(0.50, 0.14, "Retain earlier view", transform=ax_q.transAxes,
                  ha="center", va="center", fontsize=6.6, color="#334155")

    # Pixel-identical badge centered cleanly in the inter-row gap of Column 3
    fig.canvas.draw()
    b0 = glimpse_axes[0].get_position()
    b1 = glimpse_axes[1].get_position()
    mid_x = 0.5 * (b0.x0 + b0.x1)
    mid_y = 0.5 * (b0.y0 - 0.055 + b1.y1)
    fig.text(
        mid_x, mid_y, f"↑↓ Pixel-identical across rows (0 / {n_bytes:,} diffs)",
        ha="center", va="center", fontsize=6.9, fontweight="bold", color="#FFFFFF",
        bbox=dict(boxstyle="round,pad=0.22", facecolor=COL_SEL, edgecolor="#FFFFFF", lw=0.8),
        zorder=20,
    )

    _save_both(fig, out_dir, "fig1_task", save_png=save_png)


# ===========================================================================
# FIGURE 2: Model-Ranking Reversal & Paired World-Clustered Gains (7.0 x 3.45 in)
# ===========================================================================
def make_fig2_reversal(out_dir: Path, sum_c: dict, sum_d: dict, save_png: bool = True) -> None:
    fig, (ax_l, ax_r) = plt.subplots(
        1, 2, figsize=(7.05, 3.45),
        gridspec_kw={"width_ratios": [1.15, 1.0], "wspace": 0.38, "top": 0.80, "bottom": 0.16, "left": 0.085, "right": 0.98},
    )
    fig.patch.set_facecolor("#FFFFFF")

    xs = np.array([0.0, 1.0, 2.0])
    x_labels = ["Visible\ncorrect", "Hidden\ncorrect", "Both correct\n(joint)"]

    def _vals(sdata: dict, model: str) -> list[float]:
        d = sdata["models"][model]["selective_dev30"]["vis_wrong_hid_right__partial"]
        return [d["vis_pct"], d["hid_pct"], d["joint_pct"]]

    # Frozen v2 softly in background
    v2_c, v2_d = _vals(sum_c, "frozen-v2"), _vals(sum_d, "frozen-v2")
    ax_l.plot(xs - 0.03, v2_c, color=COL_V2, ls=":", lw=1.1, alpha=0.65, zorder=2)
    ax_l.plot(xs + 0.03, v2_d, color=COL_V2, ls=":", lw=1.1, alpha=0.45, zorder=2)
    ax_l.scatter(xs - 0.03, v2_c, color=COL_V2, s=22, marker="o", alpha=0.65, zorder=3)
    ax_l.scatter(xs + 0.03, v2_d, facecolor="#FFFFFF", edgecolor=COL_V2, lw=1.0, s=22, marker="s", alpha=0.75, zorder=3)

    for model, col, lw, z in [("r3-enc-conf", COL_ENC, 1.85, 4), ("r3-selective", COL_SEL, 2.15, 5)]:
        vc, vd = _vals(sum_c, model), _vals(sum_d, model)
        ax_l.plot(xs - 0.045, vc, color=col, lw=lw, ls="-", zorder=z)
        ax_l.plot(xs + 0.045, vd, color=col, lw=lw * 0.85, ls="--", alpha=0.85, zorder=z)
        ax_l.scatter(xs - 0.045, vc, color=col, s=38, marker="o", zorder=z + 2)
        ax_l.scatter(xs + 0.045, vd, facecolor="#FFFFFF", edgecolor=col, lw=1.35, s=36, marker="s", zorder=z + 2)

    ax_l.axhline(50.0, color="#94A3B8", ls="--", lw=0.9, zorder=1)
    ax_l.text(-0.32, 51.6, "Obs-only ceiling (50%)", fontsize=6.8, color="#64748B", ha="left", va="bottom")

    sel_c, sel_d = _vals(sum_c, "r3-selective"), _vals(sum_d, "r3-selective")
    enc_c, enc_d = _vals(sum_c, "r3-enc-conf"), _vals(sum_d, "r3-enc-conf")

    ax_l.text(0.03, 102.2, f"{_r1(enc_c[0])} / {_r1(enc_d[0])}%", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=COL_ENC)
    ax_l.text(0.00, 78.8,  f"{_r1(sel_c[0])} / {_r1(sel_d[0])}%", ha="center", va="top",    fontsize=7.2, fontweight="bold", color=COL_SEL)

    ax_l.text(1.00, 89.2,  f"{_r1(sel_c[1])} / {_r1(sel_d[1])}%", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=COL_SEL)
    ax_l.text(1.00, 44.8,  f"{_r1(enc_c[1])} / {_r1(enc_d[1])}%", ha="center", va="top",    fontsize=7.2, fontweight="bold", color=COL_ENC)

    ax_l.text(2.00, 77.2,  f"{_r1(sel_c[2])} / {_r1(sel_d[2])}%", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=COL_SEL)
    ax_l.text(2.00, 44.2,  f"{_r1(enc_c[2])} / {_r1(enc_d[2])}%", ha="center", va="top",    fontsize=7.2, fontweight="bold", color=COL_ENC)

    ax_l.set_xticks(xs)
    ax_l.set_xticklabels(x_labels, fontsize=8.0)
    ax_l.set_xlim(-0.36, 2.38)
    ax_l.set_ylim(37, 109)
    ax_l.set_ylabel("Accuracy across 640 trials (%)", fontsize=8.3, fontweight="bold")
    ax_l.set_title("A. Model ranking reverses on joint accuracy", fontsize=8.8, fontweight="bold", loc="left", pad=8)
    ax_l.grid(axis="y", ls=":", color=COL_GRD, lw=0.8)
    ax_l.spines[["top", "right"]].set_visible(False)

    # --- Panel B: Paired world-clustered gains on Joint accuracy (pp) ---
    entries = [
        ("r3-enc-conf",       "vs. Learned\nwhole-frame", COL_ENC),
        ("frozen-v2",         "vs. Frozen v2",            COL_V2),
        ("r3-sel-no-content", "vs. Without\ncontent",     COL_NOC),
        ("r3-sel-no-motor",   "vs. Without\nmovement",    COL_NOM),
    ]
    y_pos = np.array([3.3, 2.25, 0.95, 0.0])

    ax_r.axvline(0.0, color="#94A3B8", lw=1.0, ls="--", zorder=1)
    ax_r.axhline(1.62, color="#CBD5E1", lw=0.8, ls=":", zorder=1)
    ax_r.text(41.5, 3.84, "Primary comparators", fontsize=6.9, color="#475569", ha="right", style="italic")
    ax_r.text(41.5, 1.44, "Architectural ablations", fontsize=6.9, color="#475569", ha="right", style="italic")

    for yi, (mkey, _, col) in zip(y_pos, entries):
        for sdata, dy, is_c in ((sum_c, +0.17, True), (sum_d, -0.17, False)):
            res = sdata["paired_world_clustered"][f"r3-selective_minus_{mkey}"]
            pt = res["dev30_primary_joint_pp"]
            lo, hi = res["dev30_world_clustered_ci95_pp"]
            ax_r.errorbar(
                pt, yi + dy, xerr=[[pt - lo], [hi - pt]],
                fmt="o" if is_c else "s",
                color=col,
                mfc=col if is_c else "#FFFFFF",
                mec=col,
                mew=1.25,
                ms=5.2,
                elinewidth=1.45,
                capsize=2.6,
                zorder=4,
            )
            ax_r.text(hi + 1.0, yi + dy, f"+{_r1(pt)}", va="center", ha="left",
                      fontsize=7.0, fontweight="bold" if is_c else "normal", color=col)

    ax_r.set_yticks(y_pos)
    ax_r.set_yticklabels([e[1] for e in entries], fontsize=7.8)
    ax_r.set_xlim(-2.5, 42.5)
    ax_r.set_ylim(-0.55, 4.08)
    ax_r.set_xlabel("Paired joint gain (pp, 95% world CI)", fontsize=8.2, fontweight="bold")
    ax_r.set_title("B. Paired advantage of Selective", fontsize=8.8, fontweight="bold", loc="left", pad=8)
    ax_r.grid(axis="x", ls=":", color=COL_GRD, lw=0.8)
    ax_r.spines[["top", "right"]].set_visible(False)

    # Shared figure-level legend cleanly across the top
    handles = [
        Line2D([0], [0], color=COL_SEL, lw=2.1, label="Selective"),
        Line2D([0], [0], color=COL_ENC, lw=1.8, label="Learned whole-frame"),
        Line2D([0], [0], color=COL_V2,  lw=1.2, ls=":", label="Frozen v2"),
        Line2D([0], [0], color="#334155", marker="o", ls="-",  lw=1.1, ms=5.2, label="Cohort C (●)"),
        Line2D([0], [0], color="#334155", marker="s", mfc="#FFFFFF", ls="--", lw=1.1, ms=5.0, label="Cohort D (□)"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.52, 0.99), ncol=5,
               frameon=True, facecolor="#F8FAFC", edgecolor="#E2E8F0", fontsize=7.4,
               handlelength=1.7, columnspacing=1.1, borderpad=0.35)

    _save_both(fig, out_dir, "fig2_reversal", save_png=save_png)


# ===========================================================================
# FIGURE 3: 2x2 Mechanism Diagram + Real Gate Trace + Memory Loss (7.05 x 4.55 in)
# ===========================================================================
def make_fig3_mechanism(out_dir: Path, trace_data: dict, trans_data: dict, save_png: bool = True) -> None:
    fig = plt.figure(figsize=(7.15, 4.65))
    fig.patch.set_facecolor("#FFFFFF")
    gs = GridSpec(
        2, 2, figure=fig,
        width_ratios=[1.05, 1.05],
        height_ratios=[1.08, 1.0],
        wspace=0.32, hspace=0.38,
        left=0.03, right=0.985, top=0.93, bottom=0.10,
    )

    # --- Panel A (top-left): Clean shared-vs-diverging computation diagram ---
    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.axis("off")
    ax_a.set_xlim(0, 10)
    ax_a.set_ylim(0, 10)
    ax_a.set_title("A. Shared trust vs. selective routing", fontsize=8.6, fontweight="bold", loc="left", pad=6)

    def _box(x, y, w, h, txt, fc, ec, tc=COL_INK, fs=6.4, bold=False):
        ax_a.add_patch(patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.10,rounding_size=0.25",
            facecolor=fc, edgecolor=ec, lw=0.95
        ))
        ax_a.text(x + w / 2, y + h / 2, txt, ha="center", va="center",
                  fontsize=fs, fontweight="bold" if bold else "normal", color=tc, linespacing=1.22)

    _box(0.55, 8.05, 8.9, 1.65,
         "New glimpse $k$ (contradicts old front)\nShared trust: $f_k = \\sigma(\\mathrm{conf\\_head}(\\mathrm{code}))$",
         "#F8FAFC", "#475569", COL_INK, 6.45, True)

    _box(0.55, 5.55, 4.15, 1.80,
         "Earlier side $j_{\\rm hid}$\n$\\Delta\\theta=90^\\circ,\\ f_j=1$",
         "#F0FDFA", COL_SEL, COL_SEL, 6.35, True)
    _box(5.30, 5.55, 4.15, 1.80,
         "Earlier front $j_{\\rm vis}$\n$\\Delta\\theta=0^\\circ,\\ f_j=1$",
         "#FEF2F2", "#DC2626", "#991B1B", 6.35, True)

    ax_a.annotate("", xy=(2.62, 7.45), xytext=(3.85, 7.98), arrowprops=dict(arrowstyle="-|>", color="#64748B", lw=0.85))
    ax_a.annotate("", xy=(7.38, 7.45), xytext=(6.15, 7.98), arrowprops=dict(arrowstyle="-|>", color="#64748B", lw=0.85))

    _box(0.55, 3.10, 8.9, 1.65,
         "Learned whole-frame ($s_{kj} \\equiv 1$)\n$B_{ij} = -32 f_k$ on BOTH keys (wipes side)",
         "#FFF7ED", COL_ENC, COL_ENC, 6.25, True)

    _box(0.55, 0.25, 8.9, 2.25,
         "Selective (+4.5k): $s_{kj} = \\sigma(g([Qh_k\\!\\odot\\!Kh_j,\\, d_{kj},\\, f_j]))$\n"
         "Side ($90^\\circ$): $s\\!=\\!0.01 \\Rightarrow B\\!=\\!-0.4$ (spared)\n"
         "Front ($0^\\circ$): $s\\!=\\!0.70 \\Rightarrow B\\!=\\!-21.8$ (blocked)",
         "#F0FDFA", COL_SEL, COL_SEL, 6.1, True)

    ax_a.annotate("", xy=(2.62, 4.86), xytext=(2.62, 5.46), arrowprops=dict(arrowstyle="-|>", color=COL_ENC, lw=0.85, ls="--"))
    ax_a.annotate("", xy=(7.38, 4.86), xytext=(7.38, 5.46), arrowprops=dict(arrowstyle="-|>", color=COL_ENC, lw=0.85, ls="--"))
    ax_a.annotate("", xy=(0.48, 1.45), xytext=(0.48, 5.75),
                  arrowprops=dict(arrowstyle="-|>", color=COL_SEL, lw=0.95, connectionstyle="arc3,rad=0.14"))
    ax_a.annotate("", xy=(9.52, 1.45), xytext=(9.52, 5.75),
                  arrowprops=dict(arrowstyle="-|>", color=COL_SEL, lw=0.95, connectionstyle="arc3,rad=-0.14"))

    # --- Panel B (top-right) & Panel C (bottom-right): Vertically aligned real gate trace ---
    sel_t = trace_data["r3-selective"]
    enc_t = trace_data["r3-enc-conf"]
    keys = np.arange(10)

    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 1])

    for ax_sub in (ax_b, ax_c):
        ax_sub.axvspan(-0.4, 2.4, color="#CCFBF1", alpha=0.36, zorder=0)
        ax_sub.axvspan(5.6, 8.4, color="#FEE2E2", alpha=0.45, zorder=0)
        ax_sub.axvline(8.5, color="#94A3B8", ls=":", lw=0.85, zorder=1)

    b_sel = sel_t["attn_bias_B_14j_nats"]
    b_enc = enc_t["attn_bias_B_14j_nats"]
    ax_b.plot(keys[:9], b_enc[:9], color=COL_ENC, ls="--", lw=1.45, marker="s", mfc="#FFFFFF", ms=4.2, label="Whole-frame ($s\\!\\equiv\\!1$, $f_9\\!=\\!0.93$)")
    ax_b.plot(keys[:9], b_sel[:9], color=COL_SEL, ls="-",  lw=1.75, marker="o", ms=4.5, label="Selective ($f_9\\!=\\!0.98$)")
    ax_b.annotate("Spared ($s\\!=\\!0.01$)", xy=(0, b_sel[0]), xytext=(0.8, -8.5),
                  fontsize=6.9, color=COL_SEL, fontweight="bold",
                  arrowprops=dict(arrowstyle="->", color=COL_SEL, lw=0.8))
    ax_b.annotate("Blocked ($s\\!=\\!0.70$)", xy=(6, b_sel[6]), xytext=(4.8, -26.8),
                  fontsize=6.7, color="#991B1B", fontweight="bold",
                  arrowprops=dict(arrowstyle="->", color="#991B1B", lw=0.8))
    ax_b.set_xlim(-0.6, 9.6)
    ax_b.set_ylim(-35.5, 4.0)
    ax_b.set_xticks([0, 2, 4, 6, 7, 8, 9])
    ax_b.set_xticklabels(["0 (90°)", "2 (60°)", "4 (30°)", "6 (0°)", "7", "8", "9"], fontsize=6.9)
    ax_b.set_ylabel("Bias $B_{14,j}$ (nats)\n(lower = blocked)", fontsize=7.6, fontweight="bold")
    ax_b.set_title("B. Real gate trace: bias $B_{14,j}$ (dev30 #10, s1729)", fontsize=8.6, fontweight="bold", loc="left", pad=6)
    ax_b.grid(axis="y", ls=":", color=COL_GRD, lw=0.75)
    ax_b.spines[["top", "right"]].set_visible(False)
    ax_b.legend(loc="center left", bbox_to_anchor=(0.01, 0.42), frameon=True, facecolor="#FFFFFF",
                edgecolor="#E2E8F0", fontsize=6.3, borderpad=0.22)

    # Panel C (bottom-right): Resulting Layer-0 attention weight at hidden query (i=14)
    a_sel = sel_t["l0_mean_attn_14j_all"][:10]
    a_enc = enc_t["l0_mean_attn_14j_all"][:10]
    w_bar = 0.36
    ax_c.bar(keys - w_bar / 2, a_sel, width=w_bar, color=COL_SEL, alpha=0.92, label="Selective")
    ax_c.bar(keys + w_bar / 2, a_enc, width=w_bar, color=COL_ENC, alpha=0.82, label="Whole-frame")
    ax_c.text(1.15, 0.54, "85.8% Layer-0 mass\non earlier side keys", fontsize=6.8, fontweight="bold", color=COL_SEL, ha="left")
    ax_c.text(6.65, 0.44, "0.0% on\nold front", fontsize=6.6, color="#991B1B", ha="center", fontweight="bold")
    ax_c.text(9.00, 0.30, "Glimpse\n(key 9)", fontsize=6.4, color="#334155", ha="center")
    ax_c.set_xlim(-0.6, 9.7)
    ax_c.set_ylim(0, 0.72)
    ax_c.set_xticks([0, 2, 4, 6, 7, 8, 9])
    ax_c.set_xticklabels(["0\n90°", "2\n60°", "4\n30°", "6\n0°", "7\nblk", "8\nblk", "9\nglm"], fontsize=6.9)
    ax_c.set_xlabel("Context key $j$ (and $\\Delta\\theta$ to glimpse)", fontsize=7.8, fontweight="bold")
    ax_c.set_ylabel("Layer-0 attn weight\n(hidden query $i\\!=\\!14$)", fontsize=7.6, fontweight="bold")
    ax_c.set_title("D. Resulting attention at dark hidden query", fontsize=8.6, fontweight="bold", loc="left", pad=6)
    ax_c.grid(axis="y", ls=":", color=COL_GRD, lw=0.75)
    ax_c.spines[["top", "right"]].set_visible(False)

    # --- Panel D (bottom-left): Hidden-answer loss rates (pooled + post hoc common-start) ---
    ax_d = fig.add_subplot(gs[1, 0])
    # Add clean left margin for y-tick labels via position adjustment
    pos_d = ax_d.get_position()
    ax_d.set_position([pos_d.x0 + 0.115, pos_d.y0, pos_d.width - 0.115, pos_d.height])

    cats = [
        ("Pooled C",
         trans_data["C"]["pooled_transitions"]["r3-selective"]["lost_pct_of_pre_correct"],
         f"{trans_data['C']['pooled_transitions']['r3-selective']['lost']}/{trans_data['C']['pooled_transitions']['r3-selective']['n_pre_correct']}",
         trans_data["C"]["pooled_transitions"]["r3-enc-conf"]["lost_pct_of_pre_correct"],
         f"{trans_data['C']['pooled_transitions']['r3-enc-conf']['lost']}/{trans_data['C']['pooled_transitions']['r3-enc-conf']['n_pre_correct']}"),
        ("Pooled D",
         trans_data["D"]["pooled_transitions"]["r3-selective"]["lost_pct_of_pre_correct"],
         f"{trans_data['D']['pooled_transitions']['r3-selective']['lost']}/{trans_data['D']['pooled_transitions']['r3-selective']['n_pre_correct']}",
         trans_data["D"]["pooled_transitions"]["r3-enc-conf"]["lost_pct_of_pre_correct"],
         f"{trans_data['D']['pooled_transitions']['r3-enc-conf']['lost']}/{trans_data['D']['pooled_transitions']['r3-enc-conf']['n_pre_correct']}"),
        ("Common C*",
         trans_data["C"]["post_hoc_common_start_sel_vs_enc"]["sel_lost_pct"],
         f"{trans_data['C']['post_hoc_common_start_sel_vs_enc']['sel_lost']}/{trans_data['C']['post_hoc_common_start_sel_vs_enc']['n_matched_trials']}",
         trans_data["C"]["post_hoc_common_start_sel_vs_enc"]["enc_lost_pct"],
         f"{trans_data['C']['post_hoc_common_start_sel_vs_enc']['enc_lost']}/{trans_data['C']['post_hoc_common_start_sel_vs_enc']['n_matched_trials']}"),
        ("Common D*",
         trans_data["D"]["post_hoc_common_start_sel_vs_enc"]["sel_lost_pct"],
         f"{trans_data['D']['post_hoc_common_start_sel_vs_enc']['sel_lost']}/{trans_data['D']['post_hoc_common_start_sel_vs_enc']['n_matched_trials']}",
         trans_data["D"]["post_hoc_common_start_sel_vs_enc"]["enc_lost_pct"],
         f"{trans_data['D']['post_hoc_common_start_sel_vs_enc']['enc_lost']}/{trans_data['D']['post_hoc_common_start_sel_vs_enc']['n_matched_trials']}"),
    ]
    yc = np.array([3.3, 2.3, 1.0, 0.0])
    bh = 0.35
    ax_d.axhline(1.65, color="#CBD5E1", ls=":", lw=0.8)
    for yi, (_, spct, sfrac, epct, efrac) in zip(yc, cats):
        ax_d.barh(yi + bh / 2, spct, height=bh, color=COL_SEL, alpha=0.92, label="Selective" if yi == yc[0] else None)
        ax_d.barh(yi - bh / 2, epct, height=bh, color=COL_ENC, alpha=0.84, label="Whole-frame" if yi == yc[0] else None)
        ax_d.text(spct + 1.5, yi + bh / 2, f"{_r1(spct)}% ({sfrac})", va="center", ha="left", fontsize=6.7, fontweight="bold", color=COL_SEL)
        ax_d.text(epct + 1.5, yi - bh / 2, f"{_r1(epct)}% ({efrac})", va="center", ha="left", fontsize=6.7, color=COL_ENC)

    ax_d.axvline(50.0, color="#94A3B8", ls="--", lw=0.8)
    ax_d.set_yticks(yc)
    ax_d.set_yticklabels([c[0] for c in cats], fontsize=7.4)
    ax_d.set_xlim(0, 102)
    ax_d.set_ylim(-0.62, 4.55)
    ax_d.set_xlabel("Previously correct hidden lost (%)", fontsize=7.6, fontweight="bold")
    ax_d.set_title("C. Hidden-answer loss rate", fontsize=8.6, fontweight="bold", loc="left", pad=6)
    ax_d.grid(axis="x", ls=":", color=COL_GRD, lw=0.75)
    ax_d.spines[["top", "right"]].set_visible(False)
    ax_d.legend(loc="upper center", ncol=2, frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0",
                fontsize=6.4, borderpad=0.22, columnspacing=0.9)
    ax_d.text(101, 1.48, "*post hoc matched pre-correct", fontsize=5.9, color="#64748B", ha="right", va="top", style="italic")

    _save_both(fig, out_dir, "fig3_mechanism", save_png=save_png)


# ===========================================================================
# FIGURE 4: Honest Failure Regimes & Visual Stress Generalization (7.0 x 2.95 in)
# ===========================================================================
def make_fig4_failures_stress(out_dir: Path, sum_c: dict, sum_d: dict, save_png: bool = True) -> None:
    fig, (ax_l, ax_r) = plt.subplots(
        1, 2, figsize=(7.05, 2.95),
        gridspec_kw={"width_ratios": [1.08, 1.0], "wspace": 0.28, "top": 0.86, "bottom": 0.19, "left": 0.08, "right": 0.985},
    )
    fig.patch.set_facecolor("#FFFFFF")

    # --- Panel A: Three informative failure/cost regimes ---
    regimes = [
        ("Visible query\n(primary arm)", "vis_wrong_hid_right__partial", "vis_pct"),
        ("Wrong-hidden\ncounterfactual", "vis_right_hid_wrong__partial", "hid_pct"),
        ("Sequential\nboth-visible",     "vis_wrong_hid_right__both_visible", "joint_pct"),
    ]
    x_reg = np.arange(len(regimes), dtype=float)
    models_a = [("r3-selective", "Selective", COL_SEL, -0.23),
                ("r3-enc-conf",  "Learned whole-frame", COL_ENC, 0.0),
                ("frozen-v2",    "Frozen v2", COL_V2, +0.23)]

    for mkey, mlbl, col, off in models_a:
        vc = [sum_c["models"][mkey]["selective_dev30"][ck][mk] for _, ck, mk in regimes]
        vd = [sum_d["models"][mkey]["selective_dev30"][ck][mk] for _, ck, mk in regimes]
        means = [0.5 * (a + b) for a, b in zip(vc, vd)]
        ax_l.bar(x_reg + off, means, width=0.20, color=col, alpha=0.84, label=mlbl)
        ax_l.scatter(x_reg + off - 0.03, vc, color=COL_INK, s=15, marker="o", zorder=5)
        ax_l.scatter(x_reg + off + 0.03, vd, facecolor="#FFFFFF", edgecolor=COL_INK, lw=0.9, s=16, marker="s", zorder=5)
        for xi, mv, a, b in zip(x_reg, means, vc, vd):
            top = max(mv, a, b)
            ax_l.text(xi + off, top + 2.6, f"{_r1(mv)}", ha="center", va="bottom",
                      fontsize=6.4, fontweight="bold" if mkey == "r3-selective" else "normal", color=col)

    ax_l.set_xticks(x_reg)
    ax_l.set_xticklabels([r[0] for r in regimes], fontsize=7.6)
    ax_l.set_ylim(0, 118)
    ax_l.set_ylabel("Accuracy (%)", fontsize=8.2, fontweight="bold")
    ax_l.set_title("A. Failure & trade-off regimes (● C, □ D)", fontsize=8.6, fontweight="bold", loc="left", pad=7)
    ax_l.grid(axis="y", ls=":", color=COL_GRD, lw=0.8)
    ax_l.spines[["top", "right"]].set_visible(False)
    ax_l.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", fontsize=6.7, borderpad=0.25)

    # --- Panel B: Visual stress & unseen center occluder (Brier error, lower = better) ---
    stress = [
        ("Noise σ=0.15\n(opp. Brier ↓)",   "noise_0.15",      "opp_don_brier"),
        ("Center occluder\n(own Brier ↓)", "occluder_center", "own_brier"),
    ]
    x_st = np.array([0.0, 1.38])
    models_b = [
        ("r3-selective", "Selective",           COL_SEL, -0.315),
        ("r3-enc-conf",  "Learned whole-frame", COL_ENC, -0.105),
        ("v2-recal",     "Recalibrated v2",     COL_V2R, +0.105),
        ("frozen-v2",    "Frozen v2",           COL_V2,  +0.315),
    ]
    for mkey, mlbl, col, off in models_b:
        vc = [sum_c["models"][mkey]["dev28_degradations"][ck][mk] for _, ck, mk in stress]
        vd = [sum_d["models"][mkey]["dev28_degradations"][ck][mk] for _, ck, mk in stress]
        means = [0.5 * (a + b) for a, b in zip(vc, vd)]
        ax_r.bar(x_st + off, means, width=0.18, color=col, alpha=0.86, label=mlbl)
        ax_r.scatter(x_st + off - 0.028, vc, color=COL_INK, s=14, marker="o", zorder=5)
        ax_r.scatter(x_st + off + 0.028, vd, facecolor="#FFFFFF", edgecolor=COL_INK, lw=0.9, s=15, marker="s", zorder=5)
        for xi, mv, a, b in zip(x_st, means, vc, vd):
            top = max(mv, a, b)
            ax_r.text(xi + off, top + 0.024, f"{_r2(mv)}", ha="center", va="bottom",
                      fontsize=6.5, fontweight="bold" if mkey in ("r3-selective", "r3-enc-conf") else "normal", color=col)

    ax_r.axhline(0.20, xmin=0.03, xmax=0.45, color=COL_SEL, ls=":", lw=1.0)
    ax_r.text(-0.42, 0.245, "Reg. ≤0.20", fontsize=6.5, color=COL_SEL, ha="left", fontweight="bold")
    ax_r.set_xticks(x_st)
    ax_r.set_xticklabels([s[0] for s in stress], fontsize=7.6)
    ax_r.set_xlim(-0.55, 1.92)
    ax_r.set_ylim(0, 0.77)
    ax_r.set_ylabel("Brier error (lower = better)", fontsize=8.2, fontweight="bold")
    ax_r.set_title("B. Visual stress & unseen occluder", fontsize=8.6, fontweight="bold", loc="left", pad=7)
    ax_r.grid(axis="y", ls=":", color=COL_GRD, lw=0.8)
    ax_r.spines[["top", "right"]].set_visible(False)
    ax_r.legend(loc="upper left", ncol=2, frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0",
                fontsize=6.5, columnspacing=0.75, borderpad=0.25)

    _save_both(fig, out_dir, "fig4_failures_stress", save_png=save_png)


def make_figures(save_png: bool = True) -> None:
    _setup_style()
    out_dir = PAPER_DIR / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    sum_c = json.loads((ROOT / "docs/evidence/confirmatory-r3-cd/cohortC_summary.json").read_text(encoding="utf-8"))
    sum_d = json.loads((ROOT / "docs/evidence/confirmatory-r3-cd/cohortD_summary.json").read_text(encoding="utf-8"))
    trace_data = json.loads((PAPER_DIR / "data/gate_trace_dev30_s1729_idx10.json").read_text(encoding="utf-8"))
    trans_data = json.loads((PAPER_DIR / "data/transition_audit_cd.json").read_text(encoding="utf-8"))

    make_fig1_task(out_dir, save_png=save_png)
    make_fig2_reversal(out_dir, sum_c, sum_d, save_png=save_png)
    make_fig3_mechanism(out_dir, trace_data, trans_data, save_png=save_png)
    make_fig4_failures_stress(out_dir, sum_c, sum_d, save_png=save_png)
    print(f"Generated 4 publication figures in {out_dir}")


if __name__ == "__main__":
    make_figures(save_png=True)
