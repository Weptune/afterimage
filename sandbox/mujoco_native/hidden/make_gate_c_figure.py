"""Generate clean publication-grade Gate C overview figure from `gate_c_eval.json`."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

WORKTREE_ROOT = Path(__file__).resolve().parents[3]
EVIDENCE_DIR = WORKTREE_ROOT / "docs" / "evidence" / "afterimage-hidden-mechanisms"

ARM_ORDER = ["no_test", "random", "hardest", "new_ground", "eig_cem", "goal_aware_cem", "dad_learned", "informed"]
ARM_LABELS = {
    "no_test": "No\ntest",
    "random": "Random",
    "hardest": "Hardest\nsweep",
    "new_ground": "New\nground",
    "eig_cem": "EIG-CEM\n(Step 1)",
    "goal_aware_cem": "Goal-aware\n(Step 2)",
    "dad_learned": "DAD\n(Step 3)",
    "informed": "Oracle",
}
ARM_COLORS = {
    "no_test": "#94a3b8",
    "random": "#64748b",
    "hardest": "#64748b",
    "new_ground": "#d97706",
    "eig_cem": "#2563eb",
    "goal_aware_cem": "#0f766e",
    "dad_learned": "#7c3aed",
    "informed": "#1e293b",
}


def make_figure() -> Path:
    data = json.loads((EVIDENCE_DIR / "gate_c_eval.json").read_text(encoding="utf-8"))
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.edgecolor": "#cbd5e1",
        "axes.linewidth": 0.9,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.6), dpi=180, gridspec_kw={"width_ratios": [1.25, 1.25, 1.0]})
    fig.patch.set_facecolor("#ffffff")

    def _bar_panel(ax, cohort: dict, title: str, subtitle: str):
        xs = np.arange(len(ARM_ORDER))
        vals = [cohort[a]["pct"] for a in ARM_ORDER]
        cols = [ARM_COLORS[a] for a in ARM_ORDER]
        bars = ax.bar(xs, vals, color=cols, width=0.66, edgecolor="#ffffff", linewidth=0.7, zorder=3)
        ng_val = cohort["new_ground"]["pct"]
        ax.axhline(ng_val, color="#d97706", linestyle="--", linewidth=1.1, alpha=0.75, zorder=2)
        for b, v, a in zip(bars, vals, ARM_ORDER):
            d = cohort[a]
            ax.text(
                b.get_x() + b.get_width() / 2.0,
                v + 1.4,
                f"{v:.1f}%\n({d['solved']}/{d['total']})",
                ha="center",
                va="bottom",
                fontsize=7.6,
                fontweight="bold" if a in ("new_ground", "goal_aware_cem", "dad_learned") else "normal",
                color="#1e293b",
            )
        ax.set_xticks(xs)
        ax.set_xticklabels([ARM_LABELS[a] for a in ARM_ORDER], fontsize=7.6)
        ax.set_ylim(0, min(115, max(vals) + 18))
        ax.set_ylabel("Goal solve rate (%)")
        ax.set_title(title, fontsize=10.5, fontweight="bold", loc="left", pad=12, color="#0f172a")
        ax.text(0.0, 1.015, subtitle, transform=ax.transAxes, fontsize=8.0, color="#64748b")
        ax.grid(axis="y", linestyle=":", color="#e2e8f0", zorder=0)

    _bar_panel(
        axes[0],
        data["all_worlds"],
        "A. Unfiltered Mixed Panel (48 worlds)",
        "12 clean + 36 mechanism worlds; dashed = new_ground",
    )
    _bar_panel(
        axes[1],
        data["consequential_fx_only"],
        "B. Consequential Mechanism Panel (24 worlds)",
        "Worlds where Clip 1 plan fails and oracle succeeds",
    )

    # Panel C: Accuracy vs. Selection Latency (Pareto view on Consequential Panel)
    ax = axes[2]
    active_arms = ["random", "hardest", "new_ground", "eig_cem", "goal_aware_cem", "dad_learned"]
    c_agg = data["consequential_fx_only"]
    a_agg = data["all_worlds"]
    offsets = {
        "random": (8, 8),
        "hardest": (8, 8),
        "new_ground": (-10, -18),
        "dad_learned": (0, 12),
        "eig_cem": (-4, 11),
        "goal_aware_cem": (-14, -18),
    }
    for a in active_arms:
        t_ms = max(1.0, a_agg[a]["median_choose_s"] * 1000.0)
        y_pct = c_agg[a]["pct"]
        ax.scatter([t_ms], [y_pct], s=105, color=ARM_COLORS[a], edgecolor="#ffffff", linewidth=1.2, zorder=4)
        dx, dy = offsets[a]
        ax.annotate(
            ARM_LABELS[a].replace("\n", " "),
            (t_ms, y_pct),
            xytext=(dx, dy),
            textcoords="offset points",
            ha="center",
            fontsize=7.8,
            fontweight="bold" if a in ("new_ground", "eig_cem", "goal_aware_cem", "dad_learned") else "normal",
            color=ARM_COLORS[a],
        )
    ax.axvline(2000.0, color="#ef4444", linestyle=":", linewidth=1.1, alpha=0.7)
    ax.text(1800.0, 4.0, "2.0 s cap", color="#ef4444", fontsize=7.5, ha="right")
    ax.set_xscale("log")
    ax.set_xlim(0.6, 3000.0)
    ax.set_ylim(0, min(110, max(c_agg[a]["pct"] for a in active_arms) + 18))
    ax.set_xlabel("Median action-selection time (ms, log scale)")
    ax.set_ylabel("Consequential solve rate (%)")
    ax.set_title("C. Solve Rate vs. Selection Speed", fontsize=10.5, fontweight="bold", loc="left", pad=12, color="#0f172a")
    ax.text(0.0, 1.015, "All methods stay well under 2.0 s/world", transform=ax.transAxes, fontsize=8.0, color="#64748b")
    ax.grid(True, which="both", linestyle=":", color="#e2e8f0", zorder=0)

    fig.suptitle(
        "Afterimage Gate C: Choosing the Revealing Action vs. Simple Rules (Same Clip 1, Belief Updater, and Planner)",
        fontsize=11.5,
        fontweight="bold",
        y=0.99,
        color="#0f172a",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out = EVIDENCE_DIR / "gate_c_overview.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print(f"Saved {out}")
    return out


if __name__ == "__main__":
    make_figure()
