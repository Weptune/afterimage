"""Generate minimalist 2-panel Cohort A + B locked confirmatory summary figure."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

PRIMARY_PATH = Path("docs/evidence/confirmatory-final/primary_table.json")
OUT_DIR = PRIMARY_PATH.parent

C_INK = "#181b20"
C_MUTED = "#6b7280"
C_SPINE = "#d0d5dd"
C_GRID = "#eef0f4"
C_RED = "#c93b3b"
C_PURP = "#7d4e8d"
C_TEAL = "#1f8a7a"
C_CYAN = "#2d92c4"
C_GREEN = "#36855b"

MODELS = [
    ("transformer-blind", "Ordinary Transformer", C_RED),
    ("transformer-tagged-redark", "Tagged + Redark", C_PURP),
    ("transformer-l0gate", "Native L0-Gate", C_TEAL),
    ("transformer-blind-l0_flush", "L0-Flush (inference)", C_CYAN),
    ("blind-gru", "Blind-GRU", C_GREEN),
]


def _style() -> None:
    plt.rcParams.update({
        "figure.facecolor": "#ffffff",
        "axes.facecolor": "#ffffff",
        "axes.edgecolor": C_SPINE,
        "axes.linewidth": 0.8,
        "axes.labelcolor": C_INK,
        "axes.titlecolor": C_INK,
        "axes.titlesize": 10.2,
        "axes.titleweight": "semibold",
        "xtick.color": C_MUTED,
        "ytick.color": C_INK,
        "xtick.labelsize": 8.6,
        "ytick.labelsize": 8.8,
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def main() -> None:
    _style()
    data = json.loads(PRIMARY_PATH.read_text(encoding="utf-8"))
    ca, cb = data["cohort_A"], data["cohort_B"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.7), gridspec_kw={"width_ratios": [1.05, 1.12]})
    ys = np.arange(len(MODELS))[::-1]
    h = 0.34

    # --- Panel A: EP1 Unconditional Natural Own-History Recurrence (CONFIRMED 5/5 in A & B) ---
    ax1.axvline(8.0, color=C_MUTED, ls=":", lw=1.0, alpha=0.8)
    ax1.text(8.3, -0.58, "8% bound", fontsize=7.6, color=C_MUTED, va="bottom")

    for y, (key, lbl, col) in zip(ys, MODELS):
        va = ca["models"][key]["natural_recurrence"]["uncond_rec_h8_mean"] * 100
        vb = cb["models"][key]["natural_recurrence"]["uncond_rec_h8_mean"] * 100
        ax1.barh(y + h / 2, va, height=h, color=col, alpha=0.88)
        ax1.barh(y - h / 2, vb, height=h, color=col, alpha=0.35, edgecolor=col, lw=1.0)
        ax1.text(va + 0.45, y + h / 2, f"{va:.1f}%", va="center", ha="left", fontsize=8.0, color=C_INK)
        ax1.text(vb + 0.45, y - h / 2, f"{vb:.1f}%", va="center", ha="left", fontsize=7.8, color=C_MUTED)

    ax1.set_yticks(ys)
    ax1.set_yticklabels([lbl for _, lbl, _ in MODELS])
    ax1.set_xlim(0, 29.5)
    ax1.set_ylim(-0.68, len(MODELS) - 0.35)
    ax1.set_xlabel("Unconditional natural recurrence (% of 400 worlds, h ≤ 8)")
    ax1.set_title("A. Endpoint 1: Natural own-history recurrence (CONFIRMED)", loc="left", pad=26)
    ax1.grid(axis="x", color=C_GRID, lw=0.7)
    ax1.legend(
        handles=[
            Patch(facecolor="#475569", alpha=0.88, label="Cohort A (n=2,000)"),
            Patch(facecolor="#475569", alpha=0.32, edgecolor="#475569", lw=1.0, label="Cohort B (n=2,000)"),
        ],
        frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.008), ncol=2, fontsize=8.0, handletextpad=0.35, columnspacing=1.0,
    )

    # --- Panel B: EP2 Executed Navigation (Own -> Donor, Conflicting-Donor vs All-200 mean across A & B) ---
    ax2.axvline(57.5, color=C_MUTED, ls="--", lw=1.0, alpha=0.75)
    ax2.text(58.0, -0.58, "always fwd\n57.5%", fontsize=7.4, color=C_MUTED, va="bottom")

    for y, (key, lbl, col) in zip(ys, MODELS):
        # Plot Cohort A (upper) and Cohort B (lower) conflicting-donor own -> donor arrows, plus all-200 delta text
        for dy, coh, alpha in ((0.14, ca, 0.92), (-0.14, cb, 0.50)):
            o = coh["models"][key]["nav_opp"]
            own_v = o["own_net_mean"] * 100
            don_v = o["donor_net_mean"] * 100
            ax2.plot([own_v, don_v], [y + dy, y + dy], color=col, lw=2.1, alpha=alpha, zorder=2)
            ax2.scatter([own_v], [y + dy], facecolor="#ffffff", edgecolor=col, s=36, lw=1.4, alpha=alpha, zorder=3)
            ax2.scatter([don_v], [y + dy], facecolor=col, edgecolor=col, s=36, lw=1.0, alpha=alpha, zorder=4)
        da_opp = ca["models"][key]["nav_opp"]["delta_net_mean"] * 100
        db_opp = cb["models"][key]["nav_opp"]["delta_net_mean"] * 100
        da_all = ca["models"][key]["nav_all"]["delta_net_mean"] * 100
        db_all = cb["models"][key]["nav_all"]["delta_net_mean"] * 100
        right_x = max(
            ca["models"][key]["nav_opp"]["own_net_mean"],
            cb["models"][key]["nav_opp"]["own_net_mean"],
            ca["models"][key]["nav_opp"]["donor_net_mean"],
            cb["models"][key]["nav_opp"]["donor_net_mean"],
        ) * 100 + 1.8
        ax2.text(
            right_x, y,
            f"opp {da_opp:+.0f}/{db_opp:+.0f}pp\nall {da_all:+.1f}/{db_all:+.1f}pp",
            va="center", ha="left", fontsize=7.4, color=C_INK if key in ("transformer-blind", "transformer-l0gate") else C_MUTED,
            linespacing=1.18,
        )

    ax2.set_yticks(ys)
    ax2.set_yticklabels(["" for _ in MODELS])
    ax2.set_xlim(48, 114)
    ax2.set_ylim(-0.68, len(MODELS) - 0.35)
    ax2.set_xlabel("Conflicting-donor net navigation success (%) — A top / B bottom")
    ax2.set_title("B. Endpoint 2: Executed navigation (UNCONFIRMED — mixed)", loc="left", pad=26)
    ax2.grid(axis="x", color=C_GRID, lw=0.7)
    ax2.legend(
        handles=[
            Line2D([0], [0], marker="o", color="none", markerfacecolor="#ffffff", markeredgecolor="#475569", markeredgewidth=1.4, markersize=5.5, label="Own memory"),
            Line2D([0], [0], marker="o", color="none", markerfacecolor="#475569", markeredgecolor="#475569", markersize=5.5, label="Conflicting donor"),
        ],
        frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.008), ncol=2, fontsize=8.0, handletextpad=0.35, columnspacing=1.0,
    )

    fig.tight_layout(w_pad=1.6)
    for ext in ("png", "svg"):
        fig.savefig(OUT_DIR / f"confirmatory_ab.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {OUT_DIR / 'confirmatory_ab.png'} and {OUT_DIR / 'confirmatory_ab.svg'}")


if __name__ == "__main__":
    main()
