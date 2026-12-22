"""Generate Gate B Visual Summary Figure (SBC calibration, training curve, honesty, surprise, equal-time).

Reads `docs/evidence/afterimage-hidden-mechanisms/sbi_train_log.json` and `gate_b_eval.json`
and saves `docs/evidence/afterimage-hidden-mechanisms/gate_b_overview.png`.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

WORKTREE_ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = WORKTREE_ROOT / "docs" / "evidence" / "afterimage-hidden-mechanisms"


def make_figure():
    tr = json.loads((OUT_DIR / "sbi_train_log.json").read_text(encoding="utf-8"))
    ev = json.loads((OUT_DIR / "gate_b_eval.json").read_text(encoding="utf-8"))

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#444444",
        "axes.linewidth": 0.8,
    })

    fig = plt.figure(figsize=(14.4, 8.8), dpi=170, facecolor="white")
    gs = fig.add_gridspec(2, 3, hspace=0.40, wspace=0.32)

    # Panel A: Training & Held-Out Machine Validation NLL Curve
    ax_tr = fig.add_subplot(gs[0, 0])
    hist = tr["history"]
    eps = [h["episodes"] / 1000.0 for h in hist]
    val_tot = [h["val"]["nll_total"] for h in hist]
    val_disc = [h["val"]["nll_disc"] + h["val"]["nll_ptr"] for h in hist]
    val_cont = [h["val"]["nll_cont"] for h in hist]
    ax_tr.plot(eps, val_tot, color="#1F5A7A", lw=2.3, label="Held-out total NLL")
    ax_tr.plot(eps, val_disc, color="#1D7A5F", lw=1.6, ls="--", label="Discrete + Pointer NLL")
    ax_tr.plot(eps, val_cont, color="#D97724", lw=1.6, ls=":", label="Continuous MDN NLL")
    ax_tr.set_title(f"A. On-the-Fly SBI Training ({tr['n_params']/1e6:.2f}M params)", fontweight="bold", loc="left", pad=8)
    ax_tr.set_xlabel("Simulated training worlds (thousands)")
    ax_tr.set_ylabel("Held-out machine NLL (nats)")
    ax_tr.grid(axis="y", alpha=0.22)
    ax_tr.legend(loc="upper right", frameon=False, fontsize=7.8)

    # Panel B: Simulation-Based Calibration (SBC) Rank Histograms on Held-Out Machines
    ax_sbc = fig.add_subplot(gs[0, 1])
    sbc = ev["calibration"]["sbc"]
    bins = np.arange(10)
    bw = 0.26
    for oi, (key, lbl, col) in enumerate([
        ("threshold", f"Threshold ({sbc['threshold']['cov90_pct']:.1f}%)", "#1F5A7A"),
        ("log_strength", f"Strength ({sbc['log_strength']['cov90_pct']:.1f}%)", "#1D7A5F"),
        ("log_width", f"Width ({sbc['log_width']['cov90_pct']:.1f}%)", "#D97724"),
    ]):
        h = np.asarray(sbc[key]["hist10"], dtype=np.float64)
        frac = 100.0 * h / max(1.0, h.sum())
        ax_sbc.bar(bins + (oi - 1) * bw, frac, bw, color=col, alpha=0.88, label=lbl)
    ax_sbc.axhline(10.0, color="#333333", ls="--", lw=1.1, label="Ideal uniform (10%)")
    ax_sbc.set_xticks(bins)
    ax_sbc.set_xticklabels([f"{i/10:.1f}" for i in range(10)], fontsize=7.8)
    ax_sbc.set_ylim(0, 28)
    ax_sbc.set_xlabel("SBC rank decile u = F(theta* | y)")
    ax_sbc.set_ylabel("Share of held-out worlds (%)")
    ax_sbc.set_title(
        f"B. SBC Calibration (90% cov = {ev['calibration']['overall_cov90_pct']:.1f}%)",
        fontweight="bold", loc="left", pad=8,
    )
    ax_sbc.grid(axis="y", alpha=0.22)
    ax_sbc.legend(loc="upper left", frameon=False, fontsize=7.3, ncol=2)

    # Panel C: Honesty Test (Exact Twins + Clip 2 Separation + Quiet Bayes Prior)
    ax_hon = fig.add_subplot(gs[0, 2])
    hon = ev["honesty"]
    labels_h = ["Clip 1\nWorld A\n(clean)", "Clip 1\nWorld B\n(dormant)", "Clip 2\nWorld A\n(clean)", "Clip 2\nWorld B\n(crossed)"]
    vals_h = [
        100.0 * hon["mean_p_nothing_on_quiet_twins"],
        100.0 * hon["mean_p_nothing_on_quiet_twins"],
        100.0 * (hon["clip2_mean_p_nothing_clean"] or 0.0),
        100.0 * (hon["clip2_mean_p_nothing_tether"] or 0.0),
    ]
    cols_h = ["#4E84A6", "#4E84A6", "#1D7A5F", "#C43E2F"]
    xh = np.arange(4)
    ax_hon.bar(xh, vals_h, 0.52, color=cols_h)
    for xi, v in enumerate(vals_h):
        ax_hon.text(xi, v + 2.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    ax_hon.annotate(
        f"Exact twins:\n{hon['exact_identical_twins']}/{hon['n_twin_pairs']} identical\n(max diff = 0.0)",
        xy=(0.5, vals_h[0] + 10),
        ha="center", fontsize=7.8, fontweight="bold", color="#1F5A7A",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#EEF5F9", edgecolor="#4E84A6", lw=0.8),
    )
    ax_hon.set_xticks(xh)
    ax_hon.set_xticklabels(labels_h, fontsize=8)
    ax_hon.set_ylim(0, 118)
    ax_hon.set_ylabel("Predicted P(nothing hidden) (%)")
    ax_hon.set_title("C. Honesty Test (Exact Twins)", fontweight="bold", loc="left", pad=8)
    ax_hon.grid(axis="y", alpha=0.22)

    # Panel D: Equal-Wall-Time Comparison (New-Action Prediction RMSE)
    ax_eq = fig.add_subplot(gs[1, 0])
    eq = ev["equal_wall_time"]
    comp = ev["compositional_generalization"]
    groups = ["All 60\nheld-out", "40 Mech.\nworlds", "Unseen\n2-term pairs"]
    b_r = [100 * eq["all_worlds"]["base_mean_rmse_m"], 100 * eq["mechanism_worlds"]["base_mean_rmse_m"], 100 * comp["base_mean_rmse_m"]]
    p_r = [100 * eq["all_worlds"]["prior_mean_rmse_m"], 100 * eq["mechanism_worlds"]["prior_mean_rmse_m"], 100 * comp["prior_mean_rmse_m"]]
    s_r = [100 * eq["all_worlds"]["sbi_mean_rmse_m"], 100 * eq["mechanism_worlds"]["sbi_mean_rmse_m"], 100 * comp["sbi_mean_rmse_m"]]
    xg = np.arange(len(groups))
    bw = 0.25
    ax_eq.bar(xg - bw, b_r, bw, color="#B0B8C1", label="Fitted base (no mechanism)")
    ax_eq.bar(xg, p_r, bw, color="#E08B3E", label="Prior + rejection + refine (equal time)")
    ax_eq.bar(xg + bw, s_r, bw, color="#1D7A5F", label="SBI + refine (ours)")
    for i, (pv, sv) in enumerate(zip(p_r, s_r)):
        red = 100.0 * (1.0 - sv / max(pv, 1e-6))
        ax_eq.text(xg[i] + bw, sv + 0.15, f"{sv:.2f}cm\n({red:+.0f}%)", ha="center", va="bottom",
                   fontsize=7.5, fontweight="bold", color="#1D7A5F")
    ax_eq.set_xticks(xg)
    ax_eq.set_xticklabels(groups, fontsize=8.3)
    ax_eq.set_ylim(0, max(b_r) * 1.28)
    ax_eq.set_ylabel("New-action prediction RMSE (cm, lower is better)")
    ax_eq.set_title("D. Equal-Wall-Time New-Action Error", fontweight="bold", loc="left", pad=8)
    ax_eq.grid(axis="y", alpha=0.22)
    ax_eq.legend(loc="upper left", frameon=False, fontsize=7.4)

    # Panel E: Surprise Test on Held-Out Clean Worlds vs 3 Sealed Out-of-Language Effects
    ax_su = fig.add_subplot(gs[1, 1])
    su = ev["surprise_and_rung3"]
    sbt = su["sealed_by_type"]
    s_labels = ["Clean\n(FPR <= 5%)", "Sealed\nOverall\n(>= 80%)", "Contact\nLatch", "Delayed\nResponse", "Ghost\nMover"]
    s_vals = [
        su["clean_fpr_pct"],
        su["sealed_tpr_pct"],
        sbt["contact_latch"]["pct"],
        sbt["delayed_response"]["pct"],
        sbt["ghost_mover"]["pct"],
    ]
    s_cols = ["#4E84A6", "#C43E2F", "#D96B43", "#D96B43", "#D96B43"]
    xs = np.arange(len(s_labels))
    ax_su.axhline(80.0, color="#1D7A5F", ls="--", lw=1.1, label="80% sealed detection floor")
    ax_su.axhline(5.0, color="#4E84A6", ls=":", lw=1.1, label="5% clean false-alarm cap")
    ax_su.bar(xs, s_vals, 0.55, color=s_cols)
    for xi, v in enumerate(s_vals):
        ax_su.text(xi, v + 2.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax_su.set_xticks(xs)
    ax_su.set_xticklabels(s_labels, fontsize=7.8)
    ax_su.set_ylim(0, 116)
    ax_su.set_ylabel("Surprise test trigger rate (%)")
    ax_su.set_title("E. Surprise Test (Clean vs Sealed)", fontweight="bold", loc="left", pad=8)
    ax_su.grid(axis="y", alpha=0.22)
    ax_su.legend(loc="upper left", frameon=False, fontsize=7.4)

    # Panel F: Mechanism Recovery & Rung 3 Uncertainty Summary
    ax_r3 = fig.add_subplot(gs[1, 2])
    r3 = su["rung3"]
    rec_labels = ["Where\nrecall\n(mech)", "What\nrecall\n(mech)", "Unseen\npair what\nrecall", "Clean\nexact\nrate"]
    sbi_rec = [
        100 * eq["mechanism_worlds"]["sbi_where_recall"],
        100 * eq["mechanism_worlds"]["sbi_what_recall"],
        100 * comp["sbi_what_recall"],
        eq["clean_worlds"]["sbi_clean_exact_pct"],
    ]
    pri_rec = [
        100 * eq["mechanism_worlds"]["prior_where_recall"],
        100 * eq["mechanism_worlds"]["prior_what_recall"],
        100 * comp["prior_what_recall"],
        eq["clean_worlds"]["prior_clean_exact_pct"],
    ]
    xr = np.arange(len(rec_labels))
    ax_r3.bar(xr - 0.18, pri_rec, 0.34, color="#E08B3E", label="Prior + rejection (equal time)")
    ax_r3.bar(xr + 0.18, sbi_rec, 0.34, color="#1F5A7A", label="SBI + refine (ours)")
    for xi, v in enumerate(sbi_rec):
        ax_r3.text(xi + 0.18, v + 2.0, f"{v:.0f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#1F5A7A")
    ax_r3.set_xticks(xr)
    ax_r3.set_xticklabels(rec_labels, fontsize=8)
    ax_r3.set_ylim(0, 118)
    ax_r3.set_ylabel("Recovery / accuracy (%)")
    ax_r3.set_title(
        f"F. Structure Recovery (Rung 3 std: {r3['mean_far_over_near_std']:.1f}x OOD)",
        fontweight="bold", loc="left", pad=8,
    )
    ax_r3.grid(axis="y", alpha=0.22)
    ax_r3.legend(loc="upper left", frameon=False, fontsize=7.4)

    fig.suptitle(
        "Afterimage Hidden Mechanisms: Gate B Verification Summary (Task 2 SBI, Honesty, Surprise & Equal-Time)",
        fontsize=12.0, fontweight="bold", y=0.98,
    )
    out_png = OUT_DIR / "gate_b_overview.png"
    fig.savefig(out_png, bbox_inches="tight", dpi=170)
    plt.close(fig)
    print("Saved figure:", out_png)


if __name__ == "__main__":
    make_figure()
