"""Generate publication-grade 3-panel figure `paper_ve/figures/fig_lifelong_and_handoff.png` (300 DPI).

Reads strictly from locked JSON artifacts (ZERO PyTorch):
  - docs/evidence/meta-afterimage/heldout_factorttt_results.json (97k split)
  - docs/evidence/meta-afterimage/heldout_laplace_and_lifelong.json (99k replication + 60-scene 50/50 handoff)
  - docs/evidence/meta-afterimage/heldout_lifelong_multinomial.json (LOIO-CV beta=0.35 + 40-scene handoff + 90-ep 4-state BOCPD)
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

EV_DIR = Path("docs/evidence/meta-afterimage")
FIG_OUT = Path("paper_ve/figures/fig_lifelong_and_handoff.png")


def main():
    r97 = json.loads((EV_DIR / "heldout_factorttt_results.json").read_text(encoding="utf-8"))
    r99 = json.loads((EV_DIR / "heldout_laplace_and_lifelong.json").read_text(encoding="utf-8"))
    rll = json.loads((EV_DIR / "heldout_lifelong_multinomial.json").read_text(encoding="utf-8"))

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.4,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.8,
        "xtick.color": "#1e293b",
        "ytick.color": "#1e293b",
    })

    fig = plt.figure(figsize=(13.4, 4.45), dpi=300, facecolor="white")
    gs = fig.add_gridspec(2, 3, width_ratios=[1.05, 1.22, 1.48], height_ratios=[0.95, 1.05],
                          wspace=0.28, hspace=0.34, left=0.048, right=0.985, top=0.87, bottom=0.12)

    # ── Panel A: Independent Locked Replication (97k vs 99k, 160 scenes x 5 unseen inspectors) ──
    axA = fig.add_subplot(gs[:, 0])
    e1 = r99["exp1_locked_99k_laplace_mpc"]
    v97 = [
        r97["by_probe_budget"]["K=16"]["calib_rich_phys_dopt"]["mean_cost"],
        r97["cont_mpc_k16"]["mean_cost"],
        r97["by_probe_budget"]["K=16"]["oracle_known"]["mean_cost"],
    ]
    v99 = [
        e1["rich_phys_dopt_bank"]["mean_cost"],
        e1["point_cont_mpc"]["mean_cost"],
        e1["oracle_bank"]["mean_cost"],
    ]
    d97 = [
        r97["by_probe_budget"]["K=16"]["calib_rich_phys_dopt"]["defect_pct"],
        r97["cont_mpc_k16"]["defect_pct"],
        r97["by_probe_budget"]["K=16"]["oracle_known"]["defect_pct"],
    ]
    d99 = [
        e1["rich_phys_dopt_bank"]["defect_pct"],
        e1["point_cont_mpc"]["defect_pct"],
        e1["oracle_bank"]["defect_pct"],
    ]

    x = np.arange(2)
    w = 0.25
    colors = ["#64748b", "#0f766e", "#1e293b"]
    labels = ["Rich-Phys (mj_ray)", "FactorTTT MPC (Ours)", "Oracle (32-Bank)"]
    vals_mat = np.array([v97, v99])
    defs_mat = np.array([d97, d99])

    for j in range(3):
        bars = axA.bar(x + (j - 1) * w, vals_mat[:, j], width=w * 0.90, color=colors[j],
                       edgecolor="none", label=labels[j], zorder=3)
        for i, b in enumerate(bars):
            h = b.get_height()
            axA.text(b.get_x() + b.get_width() / 2, h + 0.04,
                     f"${h:.2f}\n({defs_mat[i, j]:.1f}%)",
                     ha="center", va="bottom", fontsize=6.5, fontweight="bold" if j == 1 else "normal",
                     color="#0f766e" if j == 1 else "#334155")

    axA.set_xticks(x)
    axA.set_xticklabels(["Locked 97k\n(80 scenes x 5)", "Locked 99k\n(80 scenes x 5)"], fontsize=8.0)
    axA.set_ylabel("Mean cost per assembly ($)", fontsize=8.2)
    axA.set_ylim(0, 2.85)
    axA.grid(axis="y", linestyle=":", alpha=0.4, zorder=0)
    axA.legend(frameon=False, fontsize=6.9, loc="upper right", ncol=1)
    axA.set_title("A. Two Disjoint Locked Replications (K=16)", fontsize=9.1, fontweight="bold", loc="left", pad=12)
    axA.text(0.5, 0.03, "Beats Rich-Phys on BOTH splits:\n+\\$0.20* (97k) & +\\$0.21* (99k); matches Oracle",
             transform=axA.transAxes, ha="center", va="bottom", fontsize=6.7,
             bbox=dict(boxstyle="round,pad=0.28", fc="#f0fdfa", ec="#99f6e4", lw=0.7), color="#115e59")

    # ── Panel B: 50/50 Uncertain Multi-Recipient Handoff + LOIO Laplace Pessimism (beta=0.35) ──
    axB = fig.add_subplot(gs[:, 1])
    e2 = r99["exp2_uncertain_50_50_handoff"]
    pA60 = e2["shufflenet_front_vs_profile"]
    pB60 = e2["mobilenet_front_vs_mono"]
    hc = rll["fresh_handoff_pessimism_check"]
    pA_loio = hc["shufflenet_front_vs_profile"]["beta_0.35"]
    pB_loio = hc["mobilenet_front_vs_mono"]["beta_0.35"]

    cats = ["Mix-MPC\n(β=0)", "Laplace\n(β=0.35)", "Front\nOnly", "Profile\nOnly", "Always\nClamp", "Fix 60°\nClear"]
    cA = [
        pA60["mixture_laplace_mpc"]["mean_cost"],
        pA_loio["mean_cost"],
        pA60["front_only_mpc"]["mean_cost"],
        pA60["profile_only_mpc"]["mean_cost"],
        pA60["always_clamp"]["mean_cost"],
        pA60["fixed_60deg_clear_all"]["mean_cost"],
    ]
    cB = [
        pB60["mixture_laplace_mpc"]["mean_cost"],
        pB_loio["mean_cost"],
        pB60["front_only_mpc"]["mean_cost"],
        pB60["profile_only_mpc"]["mean_cost"],
        pB60["always_clamp"]["mean_cost"],
        pB60["fixed_60deg_clear_all"]["mean_cost"],
    ]
    xb = np.arange(len(cats))
    wb = 0.37
    b1 = axB.bar(xb - wb / 2, cA, width=wb * 0.90, color="#0f766e", label="Pair A: ShuffleNet Front+Prof", zorder=3)
    b2 = axB.bar(xb + wb / 2, cB, width=wb * 0.90, color="#d97706", label="Pair B: MobileNet Front+Mono", zorder=3)

    for idx_b, (barA, barB) in enumerate(zip(b1, b2)):
        if idx_b == 4:  # Always Clamp identical ($2.60) for both pairs -> single centered label
            axB.text(xb[idx_b], 2.66, "$2.60", ha="center", va="bottom", fontsize=6.3, fontweight="bold", color="#475569")
        else:
            axB.text(barA.get_x() + barA.get_width() / 2 - 0.02, barA.get_height() + 0.06, f"${barA.get_height():.2f}",
                     ha="center", va="bottom", fontsize=6.1, fontweight="bold", color="#0f766e")
            axB.text(barB.get_x() + barB.get_width() / 2 + 0.02, barB.get_height() + 0.06, f"${barB.get_height():.2f}",
                     ha="center", va="bottom", fontsize=6.1, fontweight="bold", color="#b45309")

    axB.axhline(2.60, color="#64748b", linestyle="--", linewidth=0.8, alpha=0.75, zorder=2)
    axB.set_xticks(xb)
    axB.set_xticklabels(cats, fontsize=7.0)
    axB.set_ylabel("50/50 expected cost ($)", fontsize=8.2)
    axB.set_ylim(0, 5.40)
    axB.grid(axis="y", linestyle=":", alpha=0.4, zorder=0)
    axB.legend(frameon=False, fontsize=6.8, loc="upper left")
    axB.set_title("B. 50/50 Handoff & LOIO Laplace (β=0.35)", fontsize=9.1, fontweight="bold", loc="left", pad=12)
    axB.text(0.02, 0.81,
             "LOIO β=0.35 separates pairs:\n• Pair A: 52.7° visual (\\$1.93, 9% clamp)\n• Pair B: 96% safe clamp (\\$2.59, 0% def)",
             transform=axB.transAxes, ha="left", va="top", fontsize=6.4,
             bbox=dict(boxstyle="round,pad=0.28", fc="#fffbeb", ec="#fde68a", lw=0.7), color="#78350f")

    # ── Panel C (Top & Bottom): 90-Episode Lifelong Silent-Swap Stream (Zero Labels!) ──
    ll = rll["lifelong_90ep_multinomial_bocpd"]
    tr_ours = ll["_seed0_traces"]["lifelong_multinomial_bocpd"]
    tr_stat = ll["_seed0_traces"]["static_initial_only"]
    tr_univ = ll["_seed0_traces"]["universal_k0"]
    tr_orac = ll["_seed0_traces"]["oracle_known_swaps"]
    ts = np.array([r["t"] for r in tr_ours])
    psh = np.array([r["p_shift"] for r in tr_ours])
    reprobes = [(r["t"], r["mode"], r["p_shift"]) for r in tr_ours if r["reprobed"]]

    axC1 = fig.add_subplot(gs[0, 2])
    axC2 = fig.add_subplot(gs[1, 2], sharex=axC1)

    for ax in (axC1, axC2):
        ax.axvspan(0, 30, color="#e0f2fe", alpha=0.35, zorder=0)
        ax.axvspan(30, 60, color="#fef3c7", alpha=0.40, zorder=0)
        ax.axvspan(60, 90, color="#dcfce7", alpha=0.38, zorder=0)
        ax.axvline(30, color="#b45309", linestyle="--", linewidth=0.9, alpha=0.8)
        ax.axvline(60, color="#15803d", linestyle="--", linewidth=0.9, alpha=0.8)

    # Top: Zero-Label 4-State Multinomial BOCPD Shift Posterior P(shift)
    axC1.plot(ts, psh, color="#0f766e", linewidth=1.35, label="BOCPD P(shift) [0 labels]", zorder=3)
    axC1.axhline(0.80, color="#dc2626", linestyle="--", linewidth=0.8, alpha=0.75, label="Trigger (0.80)")
    for rt, mode, pv in reprobes:
        axC1.scatter([rt], [pv], marker="*", s=65, color="#dc2626", zorder=5)
        lbl = "blind_seated" if mode == "blind_seated" else "unread_spike"
        tx = rt + 9 if rt < 60 else rt + 9.5
        ty = 0.56 if rt < 60 else 0.54
        axC1.annotate(f"t={rt}\n({lbl})", xy=(rt, pv), xytext=(tx, ty),
                      fontsize=6.2, color="#991b1b", fontweight="bold", ha="center",
                      arrowprops=dict(arrowstyle="->", color="#dc2626", lw=0.75))

    axC1.text(15, 1.07, "Seg 0: Front RGB", ha="center", va="bottom", fontsize=6.7, color="#0369a1", fontweight="bold", clip_on=False)
    axC1.text(45, 1.07, "Seg 1: LDR Shadow", ha="center", va="bottom", fontsize=6.7, color="#b45309", fontweight="bold", clip_on=False)
    axC1.text(75, 1.07, "Seg 2: Side Profile", ha="center", va="bottom", fontsize=6.7, color="#15803d", fontweight="bold", clip_on=False)
    axC1.set_ylim(-0.04, 1.04)
    axC1.set_yticks([0.0, 0.5, 1.0])
    axC1.set_ylabel("P(shift)", fontsize=8.0)
    axC1.grid(axis="y", linestyle=":", alpha=0.35)
    axC1.legend(frameon=False, fontsize=6.2, loc="upper left", bbox_to_anchor=(0.0, 0.99))
    axC1.set_title("C. 90-Ep Lifelong Silent Swaps (Zero Labels)", fontsize=9.1, fontweight="bold", loc="left", pad=16)
    plt.setp(axC1.get_xticklabels(), visible=False)

    # Bottom: Cumulative net cost (including ALL $3.20 probe charges!)
    cum_ours = np.cumsum([r["net_cost"] for r in tr_ours])
    cum_stat = np.cumsum([r["net_cost"] for r in tr_stat])
    cum_univ = np.cumsum([r["net_cost"] for r in tr_univ])
    cum_orac = np.cumsum([r["net_cost"] for r in tr_orac])

    s_ours = ll["lifelong_multinomial_bocpd"]["net_total_cost_incl_probes"]
    d_ours = ll["lifelong_multinomial_bocpd"]["mean_defect_pct"]
    s_stat = ll["static_initial_only"]["net_total_cost_incl_probes"]
    d_stat = ll["static_initial_only"]["mean_defect_pct"]
    s_univ = ll["universal_k0"]["net_total_cost_incl_probes"]
    s_orac = ll["oracle_known_swaps"]["net_total_cost_incl_probes"]

    axC2.plot(ts, cum_univ, color="#94a3b8", linewidth=1.1, linestyle="-.", label=f"Universal K=0 (${s_univ:.2f})")
    axC2.plot(ts, cum_stat, color="#dc2626", linewidth=1.35, linestyle="--", label=f"Static (${s_stat:.2f}, {d_stat:.1f}% def)")
    axC2.plot(ts, cum_ours, color="#0f766e", linewidth=1.8, label=f"BOCPD (${s_ours:.2f}, {d_ours:.1f}% def)")
    axC2.plot(ts, cum_orac, color="#1e293b", linewidth=1.2, linestyle=":", label=f"Oracle (${s_orac:.2f})")
    axC2.set_xlabel("Episode t (silent swaps at t=30, 60; all $3.20 probes charged)", fontsize=7.6)
    axC2.set_ylabel("Cumul. net ($)", fontsize=8.0)
    axC2.set_xlim(0, 89)
    axC2.grid(axis="y", linestyle=":", alpha=0.35)
    axC2.legend(frameon=False, fontsize=6.2, loc="upper left")

    FIG_OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_OUT, dpi=300)
    plt.close(fig)
    print(f"Saved {FIG_OUT}")


if __name__ == "__main__":
    main()
