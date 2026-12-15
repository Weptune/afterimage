"""Generate publication-quality figures for Milestones 1, 2, 3, and 5.

Matches the exact visual language of paper/make_physical.py and paper/make_unnamed.py
(DejaVu Sans, pdf.fonttype=42, navy/blue/rust/teal/grey palette, nearest-neighbor
for actual simulator RGB pixels). Runs on CPU with NumPy + Matplotlib only.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Rectangle, FancyBboxPatch

from scripts.adaptive_diagnosis_ref import (
    STANDARD_RATES,
    informed_fixed_optimum,
    fixed_randomized_frontier_risk,
)

DEST = Path("paper/figures")
EV = Path("docs/evidence/adaptive-diagnosis")
OLD = Path("docs/evidence/physical-audit")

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


def fig_adaptive_boundary():
    """Figure 34: Milestone 1 exact mixture robustness map + cost-risk frontier."""
    d = json.loads((EV / "m1_boundary.json").read_text(encoding="utf-8"))
    grid = d["mixture_and_rates"]["grid"]

    p_works = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    f_stalleds = [0.0, 0.25, 0.50, 0.75, 1.0]
    mat = np.zeros((len(f_stalleds), len(p_works)), dtype=np.float64)
    for row in grid:
        if row["p_work"] in p_works and row["f_stalled"] in f_stalleds:
            r_i = f_stalleds.index(row["f_stalled"])
            c_i = p_works.index(row["p_work"])
            # Signed gap in 10^-3 MSE: positive = fresh 5-seed learned adaptive BEATS informed fixed
            mat[r_i, c_i] = 1000.0 * row["gap_inf_fix_minus_fresh5"]

    fig = plt.figure(figsize=(10.2, 4.15))

    # --- Panel A: Exact mixture heatmap ---
    ax = fig.add_axes([0.075, 0.165, 0.435, 0.675])
    norm = TwoSlopeNorm(vmin=-18.0, vcenter=0.0, vmax=8.0)
    im = ax.imshow(mat, origin="lower", aspect="auto", cmap="RdBu", norm=norm)
    for r_i in range(len(f_stalleds)):
        for c_i in range(len(p_works)):
            v = mat[r_i, c_i]
            col = "white" if (v <= -9.5 or v >= 4.0) else NAVY
            ax.text(c_i, r_i, f"{v:+.1f}", ha="center", va="center",
                    fontsize=7.6, weight="bold" if (c_i == 5 and r_i == 2) else "normal", color=col)
    # Box around published balanced (p_work=0.5, f_stalled=0.5)
    ax.add_patch(Rectangle((4.5, 1.5), 1.0, 1.0, lw=2.2, ec="#FFD052", fc="none", zorder=5))
    ax.set_xticks(range(len(p_works)))
    ax.set_xticklabels([f"{x:.1f}" for x in p_works], fontsize=8.5)
    ax.set_yticks(range(len(f_stalleds)))
    ax.set_yticklabels([f"{y:.2f}" for y in f_stalleds], fontsize=8.5)
    ax.set_xlabel("Working equipment prior $p_{\\mathrm{work}}$", fontsize=9.5)
    ax.set_ylabel("Stalled share of failures", fontsize=9.5)
    ax.set_title("A  Signed MSE gain over informed fixed ($\\times 10^{-3}$)",
                 loc="left", weight="bold", fontsize=10.5, pad=10)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=5)
    fig.text(0.075, 0.025, "Blue (+): 5-seed learned adaptive beats informed fixed. Red (-): loses. Gold box: balanced (0.5, 0.5).",
             fontsize=8.2, color=GREY)

    # --- Panel B: Cost-risk frontier & 5-seed replication ---
    ax2 = fig.add_axes([0.595, 0.165, 0.385, 0.675])
    rates4 = STANDARD_RATES[:4]
    prior4 = np.full(4, 0.25)
    opt_all = informed_fixed_optimum(rates4, prior4, max_steps=3, allow_shorter=True)
    fees_grid = np.linspace(0.09, 0.72, 120)
    hull_y = [fixed_randomized_frontier_risk(opt_all["frontier_points"], f) for f in fees_grid]
    ax2.plot(fees_grid, hull_y, ls="--", lw=1.8, color=GREY, label="Randomized fixed frontier (exact Bayes)", zorder=2)

    bal = d["baselines_and_ablations"]["balanced_4cond"]
    fresh_pts = [r for r in d["seed_replication"] if r["label"].startswith("fresh-") and "-init" not in r["label"]]

    # Plot key points
    ax2.scatter([0.720], [bal["informed_fixed"]["risk"]], s=62, marker="s", color=BLUE, zorder=5,
                label="Informed fixed optimum (0.0905)")
    ax2.scatter([bal["informed_adaptive"]["fee"]], [bal["informed_adaptive"]["risk"]],
                s=72, marker="*", color=NAVY, zorder=6, label="Informed adaptive optimum (0.0788)")
    ax2.scatter([bal["hand_rule_with_bayes_pred"]["fee"]], [bal["hand_rule_with_bayes_pred"]["risk"]],
                s=52, marker="D", facecolor="white", edgecolor=TEAL, lw=1.6, zorder=6,
                label="2-line hand rule + Bayes (0.0849)")
    # 5 fresh fits + 2 frozen fits
    f_fees = [r["balanced_fee"] for r in fresh_pts]
    f_risks = [r["balanced_adaptive"] for r in fresh_pts]
    ax2.scatter(f_fees, f_risks, s=44, color=TEAL, alpha=0.88, edgecolor="white", lw=0.6, zorder=7,
                label="5 fresh + 2 frozen HMMs (0.0860–0.0878)")
    ax2.scatter([bal["light0_adaptive"]["fee"], bal["light1_adaptive"]["fee"]],
                [bal["light0_adaptive"]["risk"], bal["light1_adaptive"]["risk"]],
                s=44, color=TEAL, edgecolor=NAVY, lw=0.8, zorder=7)
    ax2.scatter([bal["light0_replay"]["fee"]], [bal["light0_replay"]["risk"]],
                s=54, marker="X", color=RUST, zorder=6, label="Cost-matched replay (0.1210)")
    ax2.scatter([bal["empirical_lookup_0"]["fee"]], [bal["empirical_lookup_0"]["risk"]],
                s=48, marker="^", color="#B86B00", zorder=5, label="Empirical lookup, same logs (0.1187)")

    # Direct clean callout for the vertical gap at fee=0.397
    hull_at_397 = d["price_and_budget"]["randomized_fixed_frontier"]["informed_fixed_hull_at_light0_fee"]
    ax2.annotate("", xy=(0.397, 0.0865), xytext=(0.397, hull_at_397),
                 arrowprops=dict(arrowstyle="<->", color=TEAL, lw=1.3))
    ax2.text(0.415, 0.0965, "−0.019 MSE\nat same fee", fontsize=7.8, color=TEAL, weight="bold", va="center")

    ax2.set(xlim=(0.05, 0.77), ylim=(0.072, 0.158), xlabel="Mean diagnostic fee ($)", ylabel="Forecast MSE (lower is better)")
    ax2.set_title("B  Cost–risk frontier (balanced 4-condition)", loc="left", weight="bold", fontsize=10.5, pad=10)
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.grid(alpha=0.22, color=GREY)
    ax2.legend(loc="upper right", frameon=True, facecolor="white", edgecolor=GRID_COL, fontsize=6.9, handletextpad=0.5)
    ax2.tick_params(labelsize=8.5)

    save(fig, "adaptive_boundary")


def fig_delayed_question():
    """Figure 35: Milestone 2 delayed-question conflict + byte-identical memory intervention."""
    d = json.loads((EV / "m2_delayed_question.json").read_text(encoding="utf-8"))
    b2 = d["part_a_delayed_questions"]["budget_2"]
    b3 = d["part_a_delayed_questions"]["budget_3"]

    fig = plt.figure(figsize=(10.2, 4.35))

    # --- Panel A: Normalized skill across Q1, Q2, Q3 at Budget = 2 (the sharpest conflict!) ---
    ax = fig.add_axes([0.07, 0.19, 0.48, 0.66])
    pols = [
        ("Q1_opt_forecast", "Q1-opt\n(a1=Excl)", BLUE),
        ("Q2_opt_repair", "Q2-opt\n(a1=Cand0)", RUST),
        ("Q3_opt_counterfactual", "Q3-opt\n(a1=Flash)", "#7A5195"),
        ("delayed_mixture_adaptive_opt", "Delayed mix\nadaptive opt", TEAL),
        ("learned_light-0", "Learned HMM\n(InfoGain)", GREY),
    ]
    x = np.arange(len(pols))
    w = 0.24
    q1_vals, q2_vals, q3_vals = [], [], []
    for key, _, _ in pols:
        obj = b2[key]["native"] if "native" in b2[key] else b2[key]
        q1_vals.append(100.0 * obj["norm_q1"])
        q2_vals.append(100.0 * obj["norm_q2"])
        q3_vals.append(100.0 * obj["norm_q3"])

    ax.bar(x - w, q1_vals, width=w, color=BLUE, label="Q1: Forecast skill", alpha=0.90)
    ax.bar(x, q2_vals, width=w, color=RUST, label="Q2: Repair reward", alpha=0.90)
    ax.bar(x + w, q3_vals, width=w, color=TEAL, label="Q3: Restoration check", alpha=0.90)

    # Annotate exact zeros / key numbers cleanly
    for i in range(len(pols)):
        for off, v, col in [(-w, q1_vals[i], BLUE), (0, q2_vals[i], RUST), (w, q3_vals[i], TEAL)]:
            if v < 3.0:
                ax.text(i + off, 2.5, "0%", ha="center", va="bottom", fontsize=7.2, weight="bold", color=col)
            elif v > 96.0:
                ax.text(i + off, v + 2.0, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.0, weight="bold", color=col)

    ax.set_xticks(x)
    ax.set_xticklabels([p[1] for p in pols], fontsize=8.0)
    ax.set(ylim=(0, 118), ylabel="% of single-question gain (B = 2)")
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_title("A  Three questions demand three different first checks (B = 2)",
                 loc="left", weight="bold", fontsize=10.2, pad=10)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.22, color=GREY)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.01), ncol=3, frameon=False, fontsize=7.7)
    fig.text(0.07, 0.025,
             "Budget = 3: Delayed adaptive opt = 95.8% mean vs. best fixed = 86.9%, learned HMM = 82.6–83.2% (native) / 83.9% (Bayes dec.).",
             fontsize=7.9, color=GREY)

    # --- Panel B: Two-history byte-identical RGB board + causal memory intervention ---
    with np.load(OLD / "boards.npz") as f:
        board0 = f["raw"][0]

    fig.text(0.60, 0.875, "B  Same board pixels, opposite next test",
             weight="bold", fontsize=10.2, color=NAVY)
    ax_img = fig.add_axes([0.60, 0.47, 0.165, 0.36])
    ax_img.imshow(board0, interpolation="nearest")
    ax_img.set_axis_off()
    ax_img.add_patch(Rectangle((-0.5, -0.5), 36, 36, lw=1.2, ec=GREY, fc="none"))
    fig.text(0.682, 0.432, "0 of 3,888 pixels differ", ha="center", fontsize=8.0, color=TEAL, weight="bold")
    fig.text(0.682, 0.390, "Immediate repair: DEFER (both)", ha="center", fontsize=7.4, color=GREY)

    # Prefix cards on the right of the board image
    for y0, title, prefix, act_txt, col in [
        (0.660, "History A", "Prior: Flash=1, Push=0", "Next: PUSH (7/7)", BLUE),
        (0.475, "History B", "Prior: Flash=0, Push=0", "Next: FLASH (7/7)", TEAL),
    ]:
        card = fig.add_axes([0.785, y0, 0.195, 0.165], facecolor="none")
        card.set(xlim=(0, 1), ylim=(0, 1))
        card.axis("off")
        card.add_patch(FancyBboxPatch((0.02, 0.04), 0.96, 0.92, boxstyle="round,pad=0.02,rounding_size=0.08",
                                      facecolor=LIGHT_BG, edgecolor=col, lw=1.2))
        card.text(0.08, 0.78, title, fontsize=8.4, weight="bold", color=NAVY, va="center")
        card.text(0.08, 0.50, prefix, fontsize=7.3, color=GREY, va="center")
        card.text(0.08, 0.22, act_txt, fontsize=8.0, weight="bold", color=col, va="center")

    # Bottom-right intervention bar chart (7 learned HMM models)
    ax_int = fig.add_axes([0.695, 0.13, 0.285, 0.215])
    labels = ["Native (A vs B)", "State swap", "Orth. edit (0.8)", "History-blind"]
    vals = [7, 7, 7, 0]
    cols = [TEAL, BLUE, TEAL, RUST]
    ax_int.barh(range(4)[::-1], vals, height=0.58, color=cols, alpha=0.88)
    ax_int.set_yticks(range(4)[::-1])
    ax_int.set_yticklabels(labels, fontsize=7.7)
    ax_int.set(xlim=(0, 8.8), xticks=[0, 7], xticklabels=["0/7", "7/7 models"])
    ax_int.spines[["top", "right", "bottom"]].set_visible(False)
    ax_int.tick_params(length=0, labelsize=7.6)
    for y_i, v in zip(range(4)[::-1], vals):
        ax_int.text(v + 0.28, y_i, f"{v}/7", va="center", fontsize=8.0, weight="bold", color=NAVY)

    save(fig, "delayed_question")


def fig_raw_vision_ladder():
    """Figure 36: Milestone 3 actual corrupted RGB door tiles + 6-rung accuracy ladder."""
    d = json.loads((EV / "m3_raw_vision.json").read_text(encoding="utf-8"))
    vis = np.load(EV / "m3_visual_samples.npz")

    fig = plt.figure(figsize=(10.2, 4.95))
    fig.text(0.03, 0.958, "A  Actual 12×12 simulator tiles under progressive visual nuisances (top: slid, bottom: stale twin)",
             weight="bold", fontsize=10.0, color=NAVY)

    show_rungs = [
        ("clean", "Clean"),
        ("noise_stale", "Noise + stale\n(σ=14)"),
        ("jitter", "1-px jitter\n+ noise"),
        ("distractor", "Corner flicker\n+ illum"),
        ("combined_ood", "Combined OOD\n(4×4 occluder)"),
    ]
    for i, (rkey, rlbl) in enumerate(show_rungs):
        x0 = 0.035 + i * 0.192
        for row_i, (kind, y0) in enumerate([("slid", 0.745), ("stale", 0.600)]):
            for col_i, side in enumerate(("b", "a")):
                ax_t = fig.add_axes([x0 + col_i * 0.072, y0, 0.066, 0.128])
                ax_t.imshow(vis[f"{rkey}_{kind}_{side}"], interpolation="nearest")
                ax_t.set_axis_off()
                ax_t.add_patch(Rectangle((-0.5, -0.5), 12, 12, lw=0.8,
                                         ec=TEAL if (row_i == 0 and col_i == 1) else RUST if (row_i == 1 and col_i == 1) else GREY,
                                         fc="none"))
        fig.text(x0 + 0.068, 0.882, rlbl, ha="center", va="bottom", fontsize=7.6, weight="bold", color=NAVY)
    fig.text(0.014, 0.81, "Slid", rotation=90, va="center", ha="center", fontsize=8.0, weight="bold", color=TEAL)
    fig.text(0.014, 0.665, "Stale", rotation=90, va="center", ha="center", fontsize=8.0, weight="bold", color=RUST)

    # --- Panel B: 6-rung held-out detection accuracy ---
    ax = fig.add_axes([0.075, 0.11, 0.61, 0.37])
    rungs = ["clean", "illum", "noise_stale", "jitter", "distractor", "combined_ood"]
    xlbl = ["Clean", "Illum\n±24", "Noise +\nstale", "1-px\njitter", "Distractor\nflicker", "Combined\nOOD"]
    xs = np.arange(len(rungs))
    series = [
        ("exact_pixel_eq", "Exact pixel eq.", RUST, ":", "x"),
        ("raw_l1_thresh", "Raw L1", "#B86B00", "-.", "^"),
        ("norm_align_l1", "Aligned L1", BLUE, "--", "s"),
        ("cnn_sup_mean", "CNN (sup.)", NAVY, "-", "o"),
        ("cnn_pu_mean", "CNN-PU (0 labels)", TEAL, "-", "D"),
    ]
    for key, lbl, col, ls, mk in series:
        ys = [100.0 * d["rungs"][r][key]["acc_all"] for r in rungs]
        ax.plot(xs, ys, ls=ls, marker=mk, lw=2.0, ms=5.2, color=col, label=lbl)

    ax.axhline(50.0, ls=":", lw=0.9, color=GREY, alpha=0.6)
    ax.set_xticks(xs)
    ax.set_xticklabels(xlbl, fontsize=8.2)
    ax.set(ylim=(44, 106), yticks=[50, 60, 70, 80, 90, 100], ylabel="Held-out accuracy (%)")
    ax.set_title("B  Held-out change detection across 42 disjoint test sign patterns",
                 loc="left", weight="bold", fontsize=9.8, pad=20)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.22, color=GREY)
    ax.legend(loc="lower center", bbox_to_anchor=(0.50, 1.00), ncol=5, frameon=False,
              fontsize=7.0, columnspacing=0.9, handlelength=1.8, handletextpad=0.4)

    # --- Right callout box: End-to-end strictly unlabelled HMM refit ---
    e2e = d["e2e_unlabelled_refit"]
    box = fig.add_axes([0.715, 0.12, 0.265, 0.39], facecolor="none")
    box.set(xlim=(0, 1), ylim=(0, 1))
    box.axis("off")
    box.add_patch(FancyBboxPatch((0.02, 0.02), 0.96, 0.96, boxstyle="round,pad=0.02,rounding_size=0.06",
                                 facecolor=LIGHT_BG, edgecolor=GRID_COL, lw=1.1))
    box.text(0.08, 0.88, "End-to-end unlabelled\nCNN-PU → HMM refit", fontsize=8.6, weight="bold", color=NAVY, va="top")
    ns = e2e["noise_stale"]
    oo = e2e["combined_ood"]
    box.text(0.08, 0.62, "Noise + stale (exact eq 50.1%):", fontsize=7.6, weight="bold", color=TEAL, va="top")
    box.text(0.08, 0.51, f"  Refit adaptive: {ns['refit_adaptive']:.4f} (K={ns['selected_k']})\n"
                         f"  Informed fixed: {ns['informed_fixed']:.4f}\n"
                         f"  Gain: {ns['gap_inf_fix_minus_refit']:+.4f} MSE",
             fontsize=7.4, color=NAVY, va="top", linespacing=1.35)
    box.text(0.08, 0.27, "Combined OOD (4×4 occluder):", fontsize=7.6, weight="bold", color=RUST, va="top")
    box.text(0.08, 0.16, f"  Refit adaptive: {oo['refit_adaptive']:.4f} (K={oo['selected_k']})\n"
                         f"  Informed fixed: {oo['informed_fixed']:.4f} (loses)",
             fontsize=7.4, color=NAVY, va="top", linespacing=1.35)

    save(fig, "raw_vision_ladder")


def fig_recovery_closed_loop():
    """Figure 37: Milestone 5 post-restart recovery speed + multi-regime net reward trade-offs."""
    d = json.loads((EV / "m5_recovery.json").read_text(encoding="utf-8"))
    sc = d["scenarios"]

    fig = plt.figure(figsize=(10.2, 4.10))

    # --- Panel A: Post-restart deferral (%) on fixed and randomized outages ---
    ax = fig.add_axes([0.075, 0.18, 0.365, 0.66])
    pols_a = [
        ("old_learned_pbvi", "Old learned\n(page 58)", GREY),
        ("supplied_restart", "Supplied\nrestart", BLUE),
        ("learned_retest_lampfree", "Learned\nretest", TEAL),
        ("cheap_two_line_rule", "2-line\nrule", RUST),
    ]
    x = np.arange(len(pols_a))
    w = 0.35
    fix_v = [sc["fixed_outage"][k]["post_restart_deferred_pct"] for k, _, _ in pols_a]
    rnd_v = [sc["random_outage"][k]["post_restart_deferred_pct"] for k, _, _ in pols_a]
    ax.bar(x - w / 2, fix_v, width=w, color=NAVY, alpha=0.85, label="Fixed outage (65–128)")
    ax.bar(x + w / 2, rnd_v, width=w, color=TEAL, alpha=0.88, label="Random onset & duration")
    for i, (k, _, _) in enumerate(pols_a):
        lf = sc["fixed_outage"][k]["recovery_latency_median"]
        lr = sc["random_outage"][k]["recovery_latency_median"]
        ax.text(i - w / 2, fix_v[i] + 1.0, f"{fix_v[i]:.1f}%\n({int(lf)}b)", ha="center", va="bottom", fontsize=6.9, color=NAVY)
        ax.text(i + w / 2, rnd_v[i] + 1.0, f"{rnd_v[i]:.1f}%\n({int(lr)}b)", ha="center", va="bottom", fontsize=6.9, color=TEAL)

    ax.set_xticks(x)
    ax.set_xticklabels([p[1] for p in pols_a], fontsize=8.0)
    ax.set(ylim=(0, 44), ylabel="Post-restart deferral (%)")
    ax.set_title("A  Post-restart deferral & median latency (b)", loc="left", weight="bold", fontsize=10.0, pad=10)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.22, color=GREY)
    ax.legend(loc="upper right", frameon=False, fontsize=7.6)

    # --- Panel B: Multi-regime net reward profile ---
    ax2 = fig.add_axes([0.515, 0.18, 0.465, 0.66])
    reg_keys = ["fixed_outage", "random_outage", "healthy_changing", "cycling", "weak_motor", "stale_camera"]
    reg_lbls = ["Fixed\noutage", "Random\noutage", "Healthy\nchanging", "Cycling", "Weak\nmotor", "Stale\ncamera"]
    xr = np.arange(len(reg_keys))
    lines = [
        ("basic_working", "Basic working", GREY, ":", "o"),
        ("old_learned_pbvi", "Old learned (p.58)", "#5E7B94", "--", "s"),
        ("supplied_restart", "Supplied restart", BLUE, "-", "^"),
        ("learned_retest_lampfree", "Learned retest", TEAL, "-", "D"),
        ("learned_flash_retest", "Flash retest", "#7A5195", "-.", "v"),
        ("cheap_two_line_rule", "2-line rule", RUST, ":", "x"),
    ]
    for key, lbl, col, ls, mk in lines:
        ys = [sc[rk][key]["net_reward"] for rk in reg_keys]
        ax2.plot(xr, ys, ls=ls, marker=mk, lw=1.9, ms=5.0, color=col, label=lbl)

    ax2.axhline(0.70, ls="--", lw=0.9, color=GREY, alpha=0.5)
    ax2.text(5.15, 0.701, "defer", fontsize=7.2, color=GREY, ha="right", va="bottom")
    ax2.set_xticks(xr)
    ax2.set_xticklabels(reg_lbls, fontsize=8.0)
    ax2.set(ylim=(0.642, 0.842), ylabel="Mean net reward")
    ax2.set_title("B  Net reward across six regimes (256 streams × 192 boards)",
                  loc="left", weight="bold", fontsize=10.0, pad=10)
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.grid(axis="y", alpha=0.22, color=GREY)
    ax2.legend(loc="upper center", ncol=3, frameon=True, facecolor="white", edgecolor=GRID_COL,
               fontsize=6.7, columnspacing=0.9, handlelength=1.8, handletextpad=0.4)

    fig.text(0.075, 0.025,
             "Display echo still defeats all motion-based policies (0.34–0.40 net). Learned retest gains on fixed/random/healthy and loses on weak motor.",
             fontsize=8.0, color=GREY)

    save(fig, "recovery_closed_loop")


if __name__ == "__main__":
    DEST.mkdir(parents=True, exist_ok=True)
    fig_adaptive_boundary()
    fig_delayed_question()
    fig_raw_vision_ladder()
    fig_recovery_closed_loop()
    print("Generated all 4 adaptive-diagnosis figures cleanly.")
