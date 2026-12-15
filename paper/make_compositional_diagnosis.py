"""Generate Figures 38 and 39 for Milestones 4, 1B/2B, and 3B.

Matches the exact visual system of paper/make_adaptive_diagnosis.py and paper/make_unnamed.py.
Runs on CPU with NumPy + Matplotlib only.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch

DEST = Path("paper/figures")
EV = Path("docs/evidence/adaptive-diagnosis")

NAVY, BLUE, RUST, TEAL, GREY = "#122D44", "#1763A0", "#A63F16", "#006D63", "#52667A"
LIGHT_BG = "#F4F7FA"
GRID_COL = "#DCE4EC"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "pdf.fonttype": 42,
    "text.color": NAVY,
    "axes.labelcolor": NAVY,
    "xtick.color": NAVY,
    "ytick.color": NAVY,
})


def save(fig, name: str):
    fig.savefig(DEST / f"{name}.pdf", metadata={"CreationDate": None})
    fig.savefig(DEST / f"{name}.png", dpi=150)
    plt.close(fig)


def fig_compositional_diagnosis():
    """Figure 38: Milestone 4 — real 2-bay simulator RGB sequence + exact 4-step comparison."""
    d = json.loads((EV / "m4_compose.json").read_text(encoding="utf-8"))
    art = np.load(EV / "m4_compose_artifacts.npz")

    fig = plt.figure(figsize=(10.6, 4.45))

    # --- Panel A (Left): Illustrative 12x12 simulator frames + response-bit branching ---
    fig.text(0.022, 0.940, "A  Illustrative 2-bay tiles & response-bit step-4 branch",
             weight="bold", fontsize=9.6, color=NAVY)

    # Step 1: Bay A silent push; Step 2: Face Bay B
    steps_info = [
        (0.025, 0.515, art["push_A_still"], "1. Push Bay A", "bit=0 (still)\nIG(turn)=0", GREY),
        (0.155, 0.515, art["tile_B_off"],   "2. Face Bay B", "bit=0 (off)\n(same in all 4)", BLUE),
    ]
    for x0, y0, img, title, sub, col in steps_info:
        ax = fig.add_axes([x0, y0, 0.092, 0.220])
        ax.imshow(img, interpolation="nearest")
        ax.set_axis_off()
        ax.add_patch(Rectangle((-0.5, -0.5), 12, 12, lw=1.4, ec=col, fc="none"))
        fig.text(x0 + 0.046, y0 + 0.236, title, ha="center", va="bottom", fontsize=7.9, weight="bold", color=NAVY)
        fig.text(x0 + 0.046, y0 - 0.018, sub, ha="center", va="top", fontsize=7.1, color=GREY, linespacing=1.25)

    # Arrows step 1 -> 2 -> 3 branches
    fig.text(0.136, 0.625, "→", ha="center", va="center", fontsize=14, color=GREY)
    fig.text(0.268, 0.680, "↗", ha="center", va="center", fontsize=13, color=TEAL)
    fig.text(0.268, 0.555, "↘", ha="center", va="center", fontsize=13, color=RUST)

    # Step 3 counterfactual branches after Toggle Switch: bit=1 (LED) vs bit=0 (dark)
    for y0, img, title, branch_txt, col in [
        (0.665, art["toggle_B_on"],    "3. Toggle: bit=1 (LED)",  "→ 4. Push Bay B (5/5)", TEAL),
        (0.360, art["toggle_B_stale"], "3. Toggle: bit=0 (dark)", "→ 4. Check Bay B (5/5)", RUST),
    ]:
        ax = fig.add_axes([0.292, y0, 0.086, 0.195])
        ax.imshow(img, interpolation="nearest")
        ax.set_axis_off()
        ax.add_patch(Rectangle((-0.5, -0.5), 12, 12, lw=1.6, ec=col, fc="none"))
        fig.text(0.335, y0 + 0.207, title, ha="center", va="bottom", fontsize=7.2, weight="bold", color=col)
        fig.text(0.335, y0 - 0.014, branch_txt, ha="center", va="top", fontsize=7.1, weight="bold", color=NAVY)

    # Bottom-left audit box
    box = fig.add_axes([0.022, 0.055, 0.378, 0.225], facecolor="none")
    box.set(xlim=(0, 1), ylim=(0, 1))
    box.axis("off")
    box.add_patch(FancyBboxPatch((0.01, 0.03), 0.98, 0.94, boxstyle="round,pad=0.02,rounding_size=0.06",
                                 facecolor=LIGHT_BG, edgecolor=GRID_COL, lw=1.0))
    box.text(0.05, 0.87, "Supplied inputs & structural controls:", fontsize=7.8, weight="bold", color=NAVY, va="top")
    box.text(0.05, 0.63,
             "• Policy input: binary response bit + supplied (view, sw)\n"
             "• Step-1 setup IG = 0.000 nats (0/432 px); 0/0 holdout\n"
             "• Shared-power control: exact 50.0% Bayes ceiling",
             fontsize=6.9, color=GREY, va="top", linespacing=1.38)

    # --- Panel B (Right): Horizontal bar chart of Forecast MSE (lower is better) + Exact Bayes Mode Acc ---
    ax2 = fig.add_axes([0.585, 0.140, 0.395, 0.720])
    ex = d["exact_baselines"]
    ls = d["learned_summary"]
    unf_acc = float(np.mean([r["lookahead_mode_acc"] for r in d["unfactored_5seeds"]]))
    rows = [
        ("Greedy 1-step IG\n(learned, 5 draws)",     ls["greedy_1step_mse_mean"], ls["greedy_1step_acc_mean"], RUST),
        ("Greedy 1-step IG\n(exact model)",          ex["greedy_1step_ig"]["forecast_mse"], ex["greedy_1step_ig"]["bayes_mode_acc"], "#C86D44"),
        ("Unfactored 20-cell\nlookahead (5 draws)",  ls["unfactored_mse_mean"], unf_acc, "#B86B00"),
        ("Best fixed open-loop\n(exact H=4)",        ex["best_fixed_openloop"]["forecast_mse"], ex["best_fixed_openloop"]["bayes_mode_acc"], BLUE),
        ("Factored lookahead\n(learned, 5 draws)",   ls["lookahead_mse_mean"], ls["lookahead_acc_mean"], TEAL),
        ("Bellman adaptive\n(informed optimum)",     ex["informed_adaptive_opt"]["forecast_mse"], ex["informed_adaptive_opt"]["bayes_mode_acc"], NAVY),
    ]
    ys = np.arange(len(rows))[::-1]
    mses = [r[1] for r in rows]
    cols = [r[3] for r in rows]
    ax2.barh(ys, mses, height=0.60, color=cols, alpha=0.90)

    # Overlay 5 individual seed dots on Factored lookahead
    seed_mses = [r["lookahead_mse"] for r in d["learned_5seeds"]]
    ax2.scatter(seed_mses, np.full(5, ys[4]), s=18, facecolor="white", edgecolor=NAVY, lw=0.9, zorder=6)

    for y_i, (_, m, acc, col) in zip(ys, rows):
        pad = 0.0024 if col == TEAL else 0.0014
        ax2.text(m + pad, y_i, f"{m:.4f}  ({acc*100:.1f}%)",
                 va="center", fontsize=7.5, weight="bold" if col in (TEAL, NAVY) else "normal", color=NAVY)

    ax2.axvline(ex["best_fixed_openloop"]["forecast_mse"], ls="--", lw=1.0, color=BLUE, alpha=0.55)
    ax2.set_yticks(ys)
    ax2.set_yticklabels([r[0] for r in rows], fontsize=7.5)
    ax2.set(xlim=(0, 0.084), xlabel="Forecast MSE (lower is better); (·): exact Bayes 4-mode acc.")
    ax2.set_title("B  Multi-step lookahead breaks the 1-step IG trap",
                  loc="left", weight="bold", fontsize=9.8, pad=10)
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.grid(axis="x", alpha=0.22, color=GREY)
    ax2.tick_params(labelsize=8.0)

    save(fig, "compositional_diagnosis")


def fig_prior_and_fullboard():
    """Figure 39: Milestones 1B/2B (prior vs objective mismatch) & 3B (36x36 full-board zero-label)."""
    m6 = json.loads((EV / "m6_prior_adapt.json").read_text(encoding="utf-8"))
    m3 = json.loads((EV / "m3_raw_vision.json").read_text(encoding="utf-8"))
    m3b = json.loads((EV / "m3b_fullboard.json").read_text(encoding="utf-8"))

    fig = plt.figure(figsize=(10.2, 4.25))

    # --- Panel A (Left): Prior mismatch vs Objective mismatch across p_work (M=64 unlabelled prefix) ---
    ax = fig.add_axes([0.075, 0.175, 0.425, 0.675])
    rows = m6["light1_m1b"]["slice_rows"]
    pws = [r["p_work"] for r in rows]
    g_froz = [1000.0 * r["frozen_gap_vs_inf_fixed"] for r in rows]
    g_ig   = [1000.0 * r["by_M"]["64"]["gap_inf_fix_minus_adapted"] for r in rows]
    g_bg   = [1000.0 * r["by_M"]["64"]["brier_gain_gap_vs_inf_fixed"] for r in rows]

    ax.axhline(0.0, ls="--", lw=1.1, color=GREY, alpha=0.75)
    ax.plot(pws, g_froz, "-o", lw=1.9, ms=4.5, color=GREY, label="Frozen HMM (InfoGain)")
    ax.plot(pws, g_ig,   "--s", lw=1.9, ms=4.5, color=RUST, label="Adapted prior (M=64) + InfoGain")
    ax.plot(pws, g_bg,   "-D", lw=2.1, ms=4.8, color=TEAL, label="Adapted prior (M=64) + BrierGain")

    ax.set(xlim=(-0.04, 1.04), ylim=(-41, 12), xlabel="Working equipment prior $p_{\\mathrm{work}}$",
           ylabel="Signed MSE gain vs. inf. fixed ($\\times 10^{-3}$)")
    ax.set_title("A  Separating prior mismatch from objective mismatch",
                 loc="left", weight="bold", fontsize=9.8, pad=10)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.22, color=GREY)
    ax.legend(loc="lower left", frameon=True, facecolor="white", edgecolor=GRID_COL, fontsize=7.0)
    ax.tick_params(labelsize=8.2)
    fig.text(0.075, 0.025,
             "M2 B=2 Q2 rescue (M=64): 0.700 → 0.757 (+9.6 pp norm. gain). Mismatched prefix (0.9→0.2) hurts by +0.079 MSE.",
             fontsize=7.6, color=GREY)

    # --- Panel B (Right): Uncropped 36x36 full-board zero-label CNN-PU vs cropped 12x12 + soft 4-bin ---
    ax2 = fig.add_axes([0.575, 0.175, 0.405, 0.675])
    rungs = ["clean", "illum", "noise_stale", "jitter", "distractor", "combined_ood"]
    xlbl = ["Clean", "Illum\n±24", "Noise+\nstale", "1-px\njitter", "Distr.\nflicker", "Comb.\nOOD"]
    xs = np.arange(len(rungs))

    y_eq = [100.0 * m3b["rungs"][r]["exact_pixel_eq_acc"] for r in rungs]
    y_crop = [100.0 * m3["rungs"][r]["cnn_pu_mean"]["acc_all"] for r in rungs]
    y_full_pu = [100.0 * m3b["rungs"][r]["fullboard_cnn_pu_mean"] for r in rungs]
    y_full_sup = [100.0 * m3b["rungs"][r]["fullboard_cnn_sup_mean"] for r in rungs]

    ax2.plot(xs, y_eq, ":x", lw=1.8, ms=5.0, color=RUST, label="36×36 exact pixel eq.")
    ax2.plot(xs, y_crop, "--o", lw=1.8, ms=4.5, color=BLUE, label="12×12 cropped CNN-PU (0 lab)")
    ax2.plot(xs, y_full_pu, "-D", lw=2.2, ms=5.0, color=TEAL, label="36×36 full-board CNN-PU (0 lab)")
    ax2.plot(xs, y_full_sup, "-s", lw=1.5, ms=4.0, color=NAVY, alpha=0.75, label="36×36 full-board CNN (sup.)")

    ax2.axhline(50.0, ls=":", lw=0.9, color=GREY, alpha=0.6)
    ax2.set_xticks(xs)
    ax2.set_xticklabels(xlbl, fontsize=7.9)
    ax2.set(ylim=(44, 106), yticks=[50, 60, 70, 80, 90, 100], ylabel="Held-out accuracy (%)")
    ax2.set_title("B  Uncropped 36×36 full-board zero-label detection",
                  loc="left", weight="bold", fontsize=9.8, pad=10)
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.grid(axis="y", alpha=0.22, color=GREY)
    ax2.legend(loc="center", bbox_to_anchor=(0.50, 0.63), frameon=True,
               facecolor="white", edgecolor=GRID_COL, fontsize=6.9, framealpha=0.96)
    ax2.tick_params(labelsize=8.0)

    # Crisp annotation box for 1-seed eval-channel informed planner on combined_ood
    oo = m3b["soft_4bin_comparison"]["combined_ood"]
    ax2.text(2.68, 62.5,
             f"Comb. OOD (1-seed eval-ch.\ninformed planner, phys. MSE):\n"
             f"Hard (q90): {oo['hard_binary']['informed_adaptive_phys_mse']:.4f} (fix {oo['hard_binary']['informed_fixed_phys_mse']:.4f})\n"
             f"Soft 4-bin:  {oo['soft_4bin']['informed_adaptive_phys_mse']:.4f} (fix {oo['soft_4bin']['informed_fixed_phys_mse']:.4f})",
             fontsize=6.5, color=NAVY, va="center", ha="center",
             bbox=dict(boxstyle="round,pad=0.32", fc=LIGHT_BG, ec=TEAL, lw=0.9))

    save(fig, "prior_and_fullboard")


if __name__ == "__main__":
    DEST.mkdir(parents=True, exist_ok=True)
    fig_compositional_diagnosis()
    fig_prior_and_fullboard()
    print("Generated Figures 38 and 39 cleanly.")
