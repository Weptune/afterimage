"""Generate museum-grade 100% CPU-only (ZERO PyTorch) showcase figures for the mechanism-first
Afterimage paper:
  1. `fig_3d_hero_showcase.pdf/.png`: Real 160x160 3D raytraced storyboard (Front Camera Standard
     Burial vs. Front Camera Afterimage Deferral vs. Rear Camera Zero-Shot Reversal vs. Blackout/Smudge Clamp)
  2. `fig_3d_architecture.pdf/.png`: Clean engineering blueprint of the drop-in Afterimage mechanism
  3. `fig_3d_results.pdf/.png`: Held-out Afterimage-3D quantitative results (360-deg Viewpoint Reversal,
     4 zero-shot regimes, and zero-label ActiveCal smudge + unfamiliar purple-PCB recovery)
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

from afterimage_3d import env3d as e

OUT_3D = Path("docs/evidence/afterimage-3d")
FIG_DIR = Path("paper_ve/figs_final")
FIG_DIR.mkdir(parents=True, exist_ok=True)

C_TEAL   = "#006D63"
C_TEAL_L = "#E6F4F2"
C_NAVY   = "#0F2942"
C_BLUE   = "#2563EB"
C_VIOLET = "#7C3AED"
C_RUST   = "#C2410C"
C_RUST_L = "#FEF2EE"
C_AMBER  = "#D97706"
C_SLATE  = "#64748B"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial"],
    "font.size": 8.6,
    "axes.titlesize": 9.3,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.85,
    "xtick.color": "#334155",
    "ytick.color": "#334155",
    "grid.color": "#E2E8F0",
    "grid.linewidth": 0.65,
    "figure.dpi": 260,
    "savefig.dpi": 260,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.08,
})


def _save(fig, stem: str):
    fig.savefig(FIG_DIR / f"{stem}.png")
    fig.savefig(FIG_DIR / f"{stem}.pdf")
    plt.close(fig)
    print(f"  Saved {FIG_DIR / stem}.pdf/.png", flush=True)


def make_fig_3d_hero():
    """Page 1 Hero: Real 160x160 3D raytraced frames on held-out Test Tray #97000."""
    tr_f = e.generate_tray_3d(97000, cam_side=e.CAM_FRONT, pattern_idx=0)
    tr_r = e.generate_tray_3d(97000, cam_side=e.CAM_REAR,  pattern_idx=0)

    panels = [
        (
            "1. Standard Robot\n(Front Camera)",
            "Tall PSUs early -> 0% visibility\nJammed rear PCB buried",
            e.render_tray_3d(tr_f, {0: True, 1: True}, {2: 1, 3: 0}, res=180),
            C_RUST,
        ),
        (
            "2. Afterimage\n(Front Camera)",
            "Defers front PSUs -> 100% visible\nRed jam spotted in 1 glance",
            e.render_tray_3d(tr_f, {0: False, 1: False}, {2: 1, 3: 0}, res=180),
            C_TEAL,
        ),
        (
            "3. Same Tray, Rear Camera\n(Zero Retraining)",
            "PCBs now in front -> reverses order\nInstalls Tall PSUs early (fast path)",
            e.render_tray_3d(tr_r, {0: True, 1: True}, {2: 1, 3: 0}, res=180),
            C_BLUE,
        ),
        (
            "4. Blackout or Smudge\n(ActiveCal Clamps)",
            "Camera offline or smeared\nCyan mechanical locks survive reset",
            e.render_tray_3d(tr_r, {0: True, 1: True}, {2: 0, 3: 0}, {2: True, 3: True}, res=180),
            C_NAVY,
        ),
    ]

    fig, axes = plt.subplots(1, 4, figsize=(11.6, 3.65))
    plt.subplots_adjust(wspace=0.20)
    for ax, (title, sub, im, col) in zip(axes, panels):
        ax.imshow(im, interpolation="bilinear")
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor(col); sp.set_linewidth(2.0)
        ax.set_title(title, fontsize=8.6, fontweight="bold", color=col, pad=7)
        ax.set_xlabel(sub, fontsize=7.5, color="#334155", labelpad=6)

    _save(fig, "fig_3d_hero_showcase")


def make_fig_3d_architecture():
    """Clean, minimal engineering schematic of the drop-in Afterimage mechanism (ZERO clutter!)."""
    fig, ax = plt.subplots(figsize=(11.6, 3.55))
    ax.set_xlim(0, 11.6); ax.set_ylim(0, 3.55)
    ax.axis("off")

    def _box(x, y, w, h, title, body, fc, ec, title_col=C_NAVY, title_pad=0.22, body_dy=-0.16):
        rect = patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.12",
            facecolor=fc, edgecolor=ec, linewidth=1.4,
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h - title_pad, title, ha="center", va="top",
                fontsize=8.5, fontweight="bold", color=title_col)
        ax.text(x + w / 2, y + h / 2 + body_dy, body, ha="center", va="center",
                fontsize=7.4, color="#334155", linespacing=1.35)

    def _arrow(x0, y0, x1, y1, col=C_NAVY, lbl=None, dy=0.14):
        ax.annotate(
            "", xy=(x1, y1), xytext=(x0, y0),
            arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.32", color=col, lw=1.4),
        )
        if lbl:
            ax.text((x0 + x1) / 2, (y0 + y1) / 2 + dy, lbl, ha="center", va="bottom",
                    fontsize=7.1, color=col, fontweight="bold")

    # Left: Opening Image Input
    _box(0.10, 1.32, 1.68, 1.52, "Opening RGB View",
         "Uncropped 3D frame\n(no camera pose,\nno prices, no labels)", "#F8FAFC", "#94A3B8")

    # Stage 1: Cross-Slot Check World Model
    _box(2.22, 1.20, 2.55, 1.75, "1. Check-Visibility Model",
         "Shared spatial slot encoder\n+ Cross-Slot Self-Attention\nconditioned on candidate pose\n(trained once, cost-free)", C_TEAL_L, C_TEAL, C_TEAL)

    # Stage 2: ActiveCal Online Layer
    _box(5.48, 1.20, 2.42, 1.75, "2. ActiveCal Self-Audit",
         "Exact BOCPD erasure tracker\n+ 1-shot paid physical check\non live torque-detected jams\n(zero human labels)", "#F5F3FF", C_VIOLET, C_VIOLET)

    # Stage 3: Zero-Shot Runtime Planner
    _box(8.56, 1.20, 2.92, 1.75, "3. Zero-Shot Planner",
         "Combines calibrated 2x3 check\nchannels P(r | y, pose) with live\nprices & camera status -> picks\noptimal 3D build & lock order", "#EFF6FF", C_BLUE, C_BLUE)

    # Bottom inputs into Stage 2 & Stage 3 (tall enough for zero overlap!)
    _box(5.48, 0.10, 2.42, 0.72, "Frozen Inspector",
         "Any classifier -> {S, J, U}", "#F8FAFC", "#64748B", C_NAVY, title_pad=0.14, body_dy=-0.14)
    _box(8.56, 0.10, 2.92, 0.72, "Live Runtime Inputs",
         "Costs, clamp price, camera ON/OFF", "#FFFBEB", C_AMBER, "#92400E", title_pad=0.14, body_dy=-0.14)

    _arrow(1.84, 2.08, 2.16, 2.08, C_NAVY)
    _arrow(4.84, 2.08, 5.41, 2.08, C_TEAL, "2x3\nM", dy=0.14)
    _arrow(7.97, 2.08, 8.49, 2.08, C_VIOLET, "cal.\nM", dy=0.14)
    _arrow(6.69, 0.88, 6.69, 1.14, C_SLATE)
    _arrow(10.02, 0.88, 10.02, 1.14, C_AMBER)

    ax.text(0.10, 3.38, "Drop-In Afterimage Architecture: Predict What Survives a Reset, Separately From What Mistakes Cost",
            fontsize=9.6, fontweight="bold", color=C_NAVY, va="top")
    _save(fig, "fig_3d_architecture")


def make_fig_3d_results():
    p = OUT_3D / "afterimage_3d_test.json"
    if not p.exists():
        return
    d = json.loads(p.read_text(encoding="utf-8"))
    rev = d["viewpoint_reversal"]
    regs = d["regimes"]
    on = d["online"]["summary"]

    fig = plt.figure(figsize=(11.4, 4.15))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.12, 1.32, 1.18], wspace=0.35)

    # Panel A: Paired 360-Degree Opposite-Camera Viewpoint Reversal (%)
    ax_a = fig.add_subplot(gs[0, 0])
    pols_a = [
        ("Afterimage-3D\n(Ours)", "Afterimage-3D", C_TEAL),
        ("Oracle-3D", "Oracle-3D", C_NAVY),
        ("Cond-Neural-3D", "Cond-Neural-3D", C_BLUE),
        ("Indep-Slot-3D\n(No Cross-Attn)", "Indep-Slot-3D", C_VIOLET),
        ("Static Back-\nto-Front", "Static-BackToFront", C_AMBER),
        ("Shortest-Path\n(Standard)", "Shortest-Path-3D", C_RUST),
    ]
    ya = np.arange(len(pols_a))[::-1]
    vals_a = [rev[k] * 100 for _, k, _ in pols_a]
    ax_a.barh(ya, vals_a, height=0.62, color=[c for _, _, c in pols_a], alpha=0.92)
    for yi, v, (_, k, _) in zip(ya, vals_a, pols_a):
        ax_a.text(v + 2.0, yi, f"{v:.1f}%", va="center", ha="left", fontsize=7.6,
                  fontweight="bold" if k == "Afterimage-3D" else "normal",
                  color=C_TEAL if k == "Afterimage-3D" else "#1E293B")
    ax_a.set_yticks(ya); ax_a.set_yticklabels([l for l, _, _ in pols_a], fontsize=7.5)
    ax_a.set_xlim(0, 122)
    ax_a.set_xlabel("Exact Optimal Reversal on Both Opposite Views (%)")
    ax_a.set_title("A. 360° Camera Viewpoint Reversal", color=C_NAVY, pad=6)
    ax_a.grid(axis="x", linestyle="--", alpha=0.55)
    ax_a.spines["top"].set_visible(False); ax_a.spines["right"].set_visible(False)

    # Panel B: Zero-Shot Return Across All 4 Regimes (72 Unseen 3D Trays)
    ax_b = fig.add_subplot(gs[0, 1])
    reg_list = [
        ("Default\n($18)", "default_cam_on"),
        ("High Stakes\n($45)", "high_stakes_ood"),
        ("Cheap Clamp\n($0.85)", "cheap_clamp_ood"),
        ("Camera\nBlackout", "cam_off_blackout"),
    ]
    xb = np.arange(len(reg_list))
    wb = 0.19
    for mi, (lbl, k, col) in enumerate((
        ("Afterimage-3D (Ours)", "Afterimage-3D", C_TEAL),
        ("Cond-Neural-3D", "Cond-Neural-3D", C_BLUE),
        ("Indep-Slot-3D", "Indep-Slot-3D", C_VIOLET),
        ("Shortest-Path", "Shortest-Path-3D", C_RUST),
    )):
        vals = [regs[rk]["policies"][k]["ret"] for _, rk in reg_list]
        off = (mi - 1.5) * wb
        ax_b.bar(xb + off, vals, wb, color=col, label=lbl, alpha=0.92)
    for xi, (_, rk) in enumerate(reg_list):
        orc = regs[rk]["policies"]["Oracle-3D"]["ret"]
        ax_b.hlines(orc, xi - 0.42, xi + 0.42, colors=C_NAVY, linestyles="--", linewidth=1.25,
                    label="Oracle-3D" if xi == 0 else None)
    ax_b.axhline(0, color="#64748B", linewidth=0.8)
    ax_b.set_xticks(xb); ax_b.set_xticklabels([l for l, _ in reg_list], fontsize=7.5)
    ax_b.set_ylim(0, 10.8)
    ax_b.set_ylabel("Mean Return (72 Unseen 3D Trays)")
    ax_b.set_title("B. Zero-Shot Costs & Camera Blackout", color=C_NAVY, pad=6)
    ax_b.legend(frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=6.6, loc="upper right", ncol=2)
    ax_b.grid(axis="y", linestyle="--", alpha=0.55)
    ax_b.spines["top"].set_visible(False); ax_b.spines["right"].set_visible(False)

    # Panel C: Zero-Label Online ActiveCal-3D (Smudge + Unfamiliar Purple PCB)
    ax_c = fig.add_subplot(gs[0, 2])
    sh_list = [
        ("Clean 3D", "clean"),
        ("Lens Smudge\n(OOD)", "lens_smudge_3d"),
        ("Purple PCB\n(Silent OOD)", "unfamiliar_purple_pcb"),
    ]
    xc = np.arange(len(sh_list))
    wc = 0.25
    for mi, (lbl, k, col) in enumerate((
        ("ActiveCal-3D (Ours)", "ActiveCal-3D", C_TEAL),
        ("Static Afterimage-3D", "Static-Afterimage-3D", C_AMBER),
        ("Shortest-Path-3D", "Shortest-Path-3D", C_RUST),
    )):
        vals = [on[sk]["policies"][k]["ret"] for _, sk in sh_list]
        off = (mi - 1.0) * wc
        ax_c.bar(xc + off, vals, wc, color=col, label=lbl, alpha=0.92)
        for xi, (_, sk) in enumerate(sh_list):
            v = on[sk]["policies"][k]["ret"]
            df = on[sk]["policies"][k]["defect"] * 100
            if k == "ActiveCal-3D":
                ax_c.text(xi + off, v + 0.16, f"{df:.1f}%d", ha="center", va="bottom",
                          fontsize=6.7, fontweight="bold", color=C_TEAL)
    ax_c.axhline(0, color="#64748B", linewidth=0.8)
    ax_c.set_xticks(xc); ax_c.set_xticklabels([l for l, _ in sh_list], fontsize=7.5)
    ax_c.set_ylim(0, 10.6)
    ax_c.set_ylabel("Post-Shift Return (Zero Human Labels)")
    ax_c.set_title("C. Online ActiveCal-3D Adaptation", color=C_NAVY, pad=6)
    ax_c.legend(frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=6.7, loc="upper right")
    ax_c.grid(axis="y", linestyle="--", alpha=0.55)
    ax_c.spines["top"].set_visible(False); ax_c.spines["right"].set_visible(False)

    _save(fig, "fig_3d_results")


def main():
    make_fig_3d_hero()
    make_fig_3d_architecture()
    make_fig_3d_results()


if __name__ == "__main__":
    main()
