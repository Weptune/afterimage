"""Generate the 3 clean Phase 1A.5 decision plots (PyTorch-free).

Outputs in `docs/evidence/selective-personalization-p1a5/`:
  1. `fig_p1a5_1_viable_opportunity.png` — Expanded 36-action viable opportunity ladder + competitive Two-View + menu gap.
  2. `fig_p1a5_2_decomp_and_trust.png` — Prospective Trust-Gate / Scene-Veto / Hybrid / Train-Portfolio / Full-36 + 4-way decomposition.
  3. `fig_p1a5_3_representation_diagnostic.png` — Representation & Probe-Distribution Bottleneck (M1..M5 across K=0..32).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

P1A5_DIR = Path("docs/evidence/selective-personalization-p1a5")


def _style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.2,
        "axes.titlesize": 10.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


def make_fig1(s: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.9), sharey=True)
    m2 = s["module2_expanded_viable_36"]["cohorts"]
    bars = [
        ("Always\nEscalate", lambda c: 2.60, "#455a64"),
        ("Two-View\nYaw-Only", lambda c: c["two_view_yaw_only_or"]["mean_total_cost"], "#8d6e63"),
        ("Two-View\nCompact", lambda c: c["two_view_compact_clear_or"]["mean_total_cost"], "#a1887f"),
        ("U\nShared", lambda c: c["ladder"]["U_universal"]["eval_cost"], "#5c6bc0"),
        ("V\nU+Veto", lambda c: c["ladder"]["V_frozen_U_veto"]["eval_cost"], "#26a69a"),
        ("G\nResel+Veto", lambda c: c["ladder"]["G_reselect_shared_veto"]["eval_cost"], "#00897b"),
        ("Fixed\nB2", lambda c: c["ladder"]["FixedTemplate_B2_veto"]["eval_cost"], "#ffa726"),
        ("Train\nMenu B2", lambda c: c["ladder"]["TrainMenu_B2_priv_route"]["eval_cost"], "#fb8c00"),
        ("Scene\nB2", lambda c: c["ladder"]["B2_scene_specific_veto"]["eval_cost"], "#e65100"),
        ("P\nFull-36", lambda c: c["ladder"]["P_full_personalized"]["eval_cost"], "#c2185b"),
    ]
    for ax, (ck, title) in zip(axes, [
        ("natural_9", "A. Natural-9 (Same RGB Sensor)"),
        ("natural_excl_resnet34_6", "B. Natural excl. ResNet-34 (6)"),
        ("controlled_cross_modality_4", "C. Controlled Cross-Modality-4"),
    ]):
        c = m2[ck]
        vals = [fn(c) for _, fn, _ in bars]
        cols = [col for _, _, col in bars]
        labs = [lab for lab, _, _ in bars]
        x = np.arange(len(bars))
        rects = ax.bar(x, vals, color=cols, edgecolor="black", linewidth=0.5, width=0.72)
        for rect, v in zip(rects, vals):
            ax.text(rect.get_x() + rect.get_width() / 2, v + 0.05, f"{v:.2f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
        ax.axhline(2.60, color="#37474f", ls="--", lw=1.0, alpha=0.6)
        ax.set_xticks(x); ax.set_xticklabels(labs, fontsize=7.3, rotation=28, ha="right")
        ax.set_title(title, pad=8)
        ci_gp = c["ladder"]["_ci95_eval"]["G_minus_P"]
        ci_b2p = c["ladder"]["_ci95_eval"]["B2_minus_P"]
        ax.text(
            0.98, 0.96,
            f"G - P = +{ci_gp['mean_diff']:.3f} [{ci_gp['ci95_lo']:.3f}, {ci_gp['ci95_hi']:.3f}]\n"
            f"SceneB2 - P = +{ci_b2p['mean_diff']:.3f} [{ci_b2p['ci95_lo']:.3f}, {ci_b2p['ci95_hi']:.3f}]",
            transform=ax.transAxes, ha="right", va="top", fontsize=7.5,
            bbox=dict(boxstyle="round,pad=0.32", facecolor="#f5f7fa", edgecolor="#b0bec5"),
        )
    axes[0].set_ylabel("Realized expected cost (USD / scene, R_eval=8)")
    axes[0].set_ylim(0.0, max(3.6, max(m2[k]["two_view_compact_clear_or"]["mean_total_cost"] for k in ("natural_9", "controlled_cross_modality_4")) + 0.5))
    m1 = s["module1_repaired_convergence"]
    fig.suptitle(
        f"Phase 1A.5 Module 2: Viable 36-Action Opportunity Ceiling (0% Pre-Error Dominated)  |  "
        f"Repaired 5-Family Disjoint 64-vs-64 MAE: USD {m1['disjoint_64A_vs_64B_per_action_mae_usd']:.3f}",
        fontsize=10.8, fontweight="bold", y=1.01,
    )
    fig.tight_layout()
    fig.savefig(P1A5_DIR / "fig_p1a5_1_viable_opportunity.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def make_fig2(s: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.8), gridspec_kw={"width_ratios": [1.2, 1.2, 1.1]})
    m3_dep = s["module3_personalization_decomposition"]["K=16_deploy_mixed"]["cohorts"]
    m3_brd = s["module3_personalization_decomposition"]["K=16_broad_dopt_rep0"]["cohorts"]

    methods = [
        ("always_escalate", "Always-Esc"),
        ("universal_cem", "Univ-CEM"),
        ("trust_gate_1bit_deploy", "1-Bit TrustGate"),
        ("scene_veto_over_univ", "Scene-Veto"),
        ("hybrid_pers_dec_univ_pose", "Hybrid"),
        ("train_portfolio_b2_routed", "Train-B2"),
        ("full_pers_36lib_point", "Full-36 Pt"),
        ("full_pers_36lib_laplace", "Full-36 Lap"),
    ]
    x = np.arange(len(methods))
    w = 0.36
    for ax, (ck, title) in zip(axes[:2], [
        ("natural_9", "A. Prospective K=16 Baselines: Natural-9 (N=100 Amort.)"),
        ("controlled_cross_modality_4", "B. Prospective K=16 Baselines: Cross-Modality-4 (N=100 Amort.)"),
    ]):
        v_dep = [m3_dep[ck][mk]["amortized_N100"] for mk, _ in methods]
        v_brd = [m3_brd[ck][mk]["amortized_N100"] for mk, _ in methods]
        b1 = ax.bar(x - w / 2, v_dep, width=w, color="#1e88e5", edgecolor="black", lw=0.45, label="Deploy-action probes (5-draw mean)")
        b2 = ax.bar(x + w / 2, v_brd, width=w, color="#ffb74d", edgecolor="black", lw=0.45, label="Broad pool probes (5-draw mean)")
        ax.axhline(2.60, color="#37474f", ls="--", lw=1.0, alpha=0.7)
        for rect in b1:
            h = rect.get_height()
            ax.text(rect.get_x() + rect.get_width() / 2, h + 0.02, f"{h:.2f}", ha="center", va="bottom", fontsize=6.6, color="#0d47a1", fontweight="bold")
        ax.set_xticks(x); ax.set_xticklabels([lab for _, lab in methods], rotation=32, ha="right", fontsize=7.6)
        ax.set_ylabel("N=100 amortized cost (USD / scene)")
        ax.set_title(title, pad=8)
        lo = min(min(v_dep), min(v_brd)) - 0.15
        hi = max(max(v_dep), max(v_brd)) + 0.22
        ax.set_ylim(max(1.5, lo), hi)
        ax.legend(fontsize=7.4, loc="upper right")

    # Panel C: Exact 4-Way Decomposition of (Universal-CEM - Full-36 Point) on deploy_mixed K=16
    ax = axes[2]
    cats = ["only_univ_inspects", "only_pers_inspects", "both_inspect", "total_univ_minus_pers"]
    cat_labs = ["Univ inspects,\nPers escalates\n(Veto gain)", "Pers inspects,\nUniv escalates\n(Recovery)", "Both inspect\n(Layout gain)", "Total raw\nsaving"]
    y_pos = np.arange(len(cats))
    h_bar = 0.34
    for idx_c, (ck, lab, col) in enumerate([("natural_9", "Natural-9", "#1e88e5"), ("controlled_cross_modality_4", "Cross-Mod-4", "#d81b60")]):
        d4 = m3_dep[ck]["_decomp_4way_univ_vs_full36_5draw_mean"]
        vals = [d4[c]["contrib_usd"] if "contrib_usd" in d4[c] else d4[c]["mean_diff"] for c in cats]
        bars_h = ax.barh(y_pos + (idx_c - 0.5) * h_bar, vals, height=h_bar, color=col, edgecolor="black", lw=0.45, label=lab)
        for b, v in zip(bars_h, vals):
            ax.text(v + (0.012 if v >= 0 else -0.012), b.get_y() + b.get_height() / 2, f"{v:+.3f}", va="center", ha=("left" if v >= 0 else "right"), fontsize=7.4, fontweight="bold")
    ax.axvline(0.0, color="black", lw=1.0)
    ax.set_yticks(y_pos); ax.set_yticklabels(cat_labs, fontsize=7.8)
    ax.set_xlim(-0.14, 0.56)
    ax.set_xlabel("Raw saving contribution vs. Universal-CEM (USD / scene)")
    ax.set_title("C. 4-Way Decomposition (Univ-CEM vs. Full-36, K=16)", pad=8)
    ax.legend(fontsize=7.8, loc="center right")
    ax.invert_yaxis()

    fig.suptitle("Phase 1A.5 Module 3: Prospective Trust Gating, Scene Veto, Hybrid & 4-Way Personalization Decomposition", fontsize=10.8, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(P1A5_DIR / "fig_p1a5_2_decomp_and_trust.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def make_fig3(s: dict) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.4))
    ks = [0, 4, 8, 16, 32]
    k_keys = [f"K={k}" for k in ks]
    xp = np.arange(len(ks))
    m4 = s["module4_representation_bottleneck"]["by_pool"]

    model_styles = [
        ("M1_linear_phys12", "M1: Linear Phys-12 (baseline)", "#546e7a", "-o"),
        ("M2_nonlinear_mlp_phys12", "M2: Nonlinear MLP Phys-12", "#1e88e5", "-s"),
        ("M3_proto_linear", "M3a: Prototype-Linear (7+bias)", "#43a047", "--^"),
        ("M3_proto_nonlinear", "M3b: Prototype-Nonlinear (7+bias)", "#00897b", "-^"),
        ("M4_vis_resnet18_plus_phys", "M4a: Priv Visual ResNet18 + Phys", "#d81b60", "-*"),
        ("M4_vis_shufflenet_plus_phys", "M4b: Priv Visual ShuffleNet + Phys", "#8e24aa", "--D"),
        ("M5_prospective_latent_wm_plus_phys", "M5: Prospective Latent WM + Phys", "#fb8c00", "-P"),
    ]

    panels = [
        (0, 0, "deploy_mixed", "natural_9", "amortized_N100", "A. Natural-9: N=100 Amortized Cost (Deploy Probes)"),
        (0, 1, "deploy_mixed", "controlled_cross_modality_4", "amortized_N100", "B. Cross-Modality-4: N=100 Amortized Cost (Deploy Probes)"),
        (1, 0, "deploy_mixed", "natural_9", "channel_brier", "C. Natural-9: Channel Brier Error (Deploy Probes)"),
        (1, 1, "broad_dopt", "natural_9", "amortized_N100", "D. Natural-9: N=100 Amortized Cost (Broad D-Opt Probes)"),
    ]
    for r, c, pk, ck, metric, title in panels:
        ax = axes[r, c]
        for mk, lab, col, fmt in model_styles:
            ys = [m4[pk][mk][kk][ck][metric] for kk in k_keys]
            ax.plot(xp, ys, fmt, color=col, lw=1.9, ms=5.8, label=lab)
        if metric == "amortized_N100":
            ax.axhline(2.60, color="#37474f", ls=":", lw=1.0, alpha=0.7)
            ax.set_ylabel("N=100 amortized cost (USD / scene)")
        else:
            ax.set_ylabel("Channel Brier error (lower is better)")
        ax.set_xticks(xp); ax.set_xticklabels([str(k) for k in ks])
        ax.set_xlabel("Paired calibration probes K (5-draw mean)")
        ax.set_title(title, pad=7)
        if (r, c) == (0, 0):
            ax.legend(fontsize=7.3, frameon=True, loc="best")

    r2 = s["module4_representation_bottleneck"]["m5_latent_r2_eval"]
    fig.suptitle(
        f"Phase 1A.5 Module 4: Representation & Probe-Distribution Bottleneck (M1..M5)  |  M5 Latent Prediction R^2 = {r2:.3f}",
        fontsize=11.0, fontweight="bold", y=1.01,
    )
    fig.tight_layout()
    fig.savefig(P1A5_DIR / "fig_p1a5_3_representation_diagnostic.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    _style()
    s = json.loads((P1A5_DIR / "phase1a5_summary.json").read_text(encoding="utf-8"))
    make_fig1(s)
    make_fig2(s)
    make_fig3(s)
    print(f"Generated 3 Phase 1A.5 decision plots in {P1A5_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
