"""Generate the 3 clean, publication-grade Phase 1A decision plots (PyTorch-free).

Outputs in `docs/evidence/selective-personalization-p1a/`:
  1. `fig_p1a_1_opportunity_and_corr.png` — Privileged 5-policy ladder across R_sel in {1..16} + 9x9 Natural Error Correlation.
  2. `fig_p1a_2_deployable_and_search.png` — Deployable Cost-vs-Defect Pareto Frontier + Nested Search-Budget Isolation (B=4..288).
  3. `fig_p1a_3_sample_complexity.png` — Sample Complexity Curves across K in {0, 2, 4, 8, 16, 32, 64} (D-Opt, Random, Surrogate).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

P1A_DIR = Path("docs/evidence/selective-personalization-p1a")


def _style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


def make_fig1(summary: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7), gridspec_kw={"width_ratios": [1.15, 1.15, 1.25]})
    r_vals = [1, 2, 4, 8, 16]
    policies = [
        ("U_universal", "U: Universal shared", "#5c6bc0", "-o"),
        ("V_frozen_U_veto", "V: Frozen U + veto", "#26a69a", "-s"),
        ("G_reselect_shared_veto", "G: Reselect shared + veto", "#00897b", "--^"),
        ("B2_two_menu_veto", "B2: 2-layout menu + veto", "#fb8c00", "-D"),
        ("P_full_personalized", "P: Full personalized", "#d81b60", "-*"),
    ]
    for ax, (ckey, title) in zip(axes[:2], [
        ("natural_9", "A. Privileged Ceiling: Natural-9 (Same Sensor)"),
        ("controlled_cross_modality_4", "B. Privileged Ceiling: Controlled Cross-Modality-4"),
    ]):
        pd = summary["privileged_opportunity_diagnostics"][ckey]
        for pkey, plab, col, fmt in policies:
            ys = [pd["r_sel_sweep"][f"R_sel_{r}"][pkey]["eval_cost"] for r in r_vals]
            ax.plot(r_vals, ys, fmt, color=col, lw=2.0, ms=6, label=plab)
        cf_c = pd["clean_front_heuristic"]["mean_total_cost"]
        tv_c = pd["two_view_or_readable"]["mean_total_cost"]
        ax.axhline(cf_c, color="#78909c", ls=":", lw=1.4, label=f"Clean-Front (${cf_c:.2f})")
        ax.axhline(tv_c, color="#8d6e63", ls="-.", lw=1.4, label=f"Priced Two-View (${tv_c:.2f})")
        ax.axhline(3.0, color="#37474f", ls="--", lw=1.0, alpha=0.65, label="Always-Escalate ($3.00)")
        ax.set_xscale("log", base=2)
        ax.set_xticks(r_vals)
        ax.set_xticklabels([str(r) for r in r_vals])
        ax.set_xlabel("Selection repetitions $R_{\\mathrm{sel}}$ (evaluated on independent $R_{\\mathrm{eval}}=16$)")
        ax.set_ylabel("Realized expected cost ($ / scene)")
        ax.set_title(title, pad=8)
        if ckey == "natural_9":
            ax.legend(fontsize=7.6, frameon=True, framealpha=0.92, loc="best")
        else:
            ax.legend(fontsize=7.6, frameon=True, framealpha=0.92, loc="best")

    # Panel C: 9x9 Natural Error Correlation Heatmap
    ax = axes[2]
    ec = summary["natural_9_error_correlation"]
    mat = np.array(ec["false_rework_corr_matrix"], dtype=float)
    short_names = [
        n.replace("nat_efficientnet_b0_", "Eff-")
        .replace("nat_convnext_tiny_", "Cnx-")
        .replace("nat_resnet34_", "Res-")
        for n in ec["natural_inspectors"]
    ]
    im = ax.imshow(mat, vmin=0.0, vmax=1.0, cmap="YlGnBu")
    ax.set_xticks(range(9)); ax.set_xticklabels(short_names, rotation=42, ha="right", fontsize=8)
    ax.set_yticks(range(9)); ax.set_yticklabels(short_names, fontsize=8)
    for i in range(9):
        for j in range(9):
            val = mat[i, j]
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=6.8, color=("white" if val > 0.62 else "#1a1a1a"))
    ax.set_title(
        f"C. Natural-9 False-Rework Error Correlation\n"
        f"(mean r={ec['mean_offdiag_corr_false_rework']:.2f}, intra={ec['intra_arch_corr_false_rework']:.2f}, "
        f"cross={ec['cross_arch_corr_false_rework']:.2f}, $N_{{eff}}$={ec['effective_n_independent_from_9_false_rework']:.2f})",
        fontsize=9.3,
        pad=8,
    )
    ax.grid(False)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Pearson correlation across 1,440 layouts", fontsize=8)

    cv = summary["convergence_audit_R16_R64_R128"]
    fig.suptitle(
        f"Phase 1A Opportunity Diagnostics (60 Fresh Opposite-Hemisphere Scenes)  |  "
        f"R=16 vs R=128 Convergence MAE: ${cv['mae_R16_vs_R128_per_action_usd']:.3f}/action "
        f"(R=64 vs R=128: ${cv['mae_R64_vs_R128_per_action_usd']:.3f})",
        fontsize=11,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(P1A_DIR / "fig_p1a_1_opportunity_and_corr.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def make_fig2(summary: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.8))

    # Panels A & B: Deployable Cost vs Shipped Defect Pareto (Natural-9 & Cross-Modality-4)
    pts_spec = [
        ("always_escalate", "Always-Escalate", "#37474f", "X", 75),
        ("clean_front_heuristic", "Clean-Front", "#78909c", "v", 65),
        ("two_view_or_readable", "Two-View", "#8d6e63", "P", 70),
        ("universal_24bank", "Univ-24", "#5c6bc0", "o", 60),
        ("universal_cem", "Univ-CEM (K=0)", "#1e88e5", "D", 78),
        ("rich_24bank", "Rich-24", "#43a047", "s", 62),
        ("rich_cem", "Rich-CEM", "#2e7d32", "*", 125),
        ("rich_laplace_cem", "Rich-Lap-CEM", "#00897b", "H", 88),
        ("surrogate_cem_3seed_pooled", "Surr-CEM (3s)", "#fb8c00", "^", 72),
        ("surrogate_laplace_cem_3seed_pooled", "Surr-Lap-CEM (3s)", "#e65100", "p", 82),
        ("surrogate_adam_s0", "Surr-Adam (s0)", "#d81b60", "<", 65),
    ]
    for ax, (ckey, title) in zip(axes[:2], [
        ("natural_9", "A. Deployable Pareto: Natural-9 (N=100 Amortized)"),
        ("controlled_cross_modality_4", "B. Deployable Pareto: Cross-Modality-4 (N=100 Amortized)"),
    ]):
        ds = summary["deployable_matched_summary"][ckey]
        xs, ys = [], []
        for mk, mlab, col, mrk, sz in pts_spec:
            d = ds[mk]
            x = d["expected_shipped_defect_pct"]
            y = d.get("amortized_N100", d["mean_total_cost"])
            xs.append(x); ys.append(y)
            ax.scatter(x, y, c=col, marker=mrk, s=sz, edgecolors="black", linewidths=0.5, zorder=4, label=mlab)
        # Smart label placement with tiny vertical offsets to avoid overlap
        offsets = [(5, 4), (5, -10), (5, 4), (5, 4), (5, -11), (5, 5), (5, -11), (5, 5), (5, 4), (5, -10), (5, 5)]
        for (mk, mlab, col, _, _), (dx, dy) in zip(pts_spec, offsets):
            d = ds[mk]
            x = d["expected_shipped_defect_pct"]
            y = d.get("amortized_N100", d["mean_total_cost"])
            ax.annotate(mlab, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=7.2, color=col, fontweight="bold")
        ax.set_xlabel("Expected shipped defect rate $P(\\mathrm{jam} \\land \\mathrm{ship})$ (%) $\\downarrow$")
        ax.set_ylabel("Amortized total cost at N=100 ($ / scene) $\\downarrow$")
        ax.set_title(title, pad=8)
        ax.set_xlim(left=-0.2, right=max(xs) * 1.32 + 0.4)

    # Panel C: Nested Search-Budget & Proposal-Type Isolation (Pooled 13)
    ax = axes[2]
    nb = summary["nested_search_budget_isolation"]["pooled_13"]
    labels = ["B=4\n(str)", "B=8\n(str)", "B=16\n(str)", "B=24\n(str)", "B=32\n(+rnd)", "B=48\n(+rnd)", "B=288\n(CEM)"]
    keys_b = ["B=4", "B=8", "B=16", "B=24", "B=32", "B=48", "B=288_CEM"]
    x_pos = np.arange(len(keys_b))
    pt_pred = [nb[k]["point_pred"] for k in keys_b]
    pt_eval = [nb[k]["point_eval"] for k in keys_b]
    lp_pred = [nb[k]["lap_pred"] for k in keys_b]
    lp_eval = [nb[k]["lap_eval"] for k in keys_b]
    ax.plot(x_pos, pt_pred, "--o", color="#ef6c00", lw=1.7, ms=5, label="Point predicted")
    ax.plot(x_pos, pt_eval, "-o", color="#d84315", lw=2.2, ms=6, label="Point realized ($R_{eval}=16$)")
    ax.plot(x_pos, lp_pred, "--s", color="#26a69a", lw=1.7, ms=5, label="Laplace ($\\beta=0.35$) predicted")
    ax.plot(x_pos, lp_eval, "-s", color="#00695c", lw=2.2, ms=6, label="Laplace realized ($R_{eval}=16$)")
    ax.fill_between(x_pos, pt_pred, pt_eval, color="#ef6c00", alpha=0.10)
    ax.axvline(3.5, color="#90a4ae", ls=":", lw=1.2)
    ax.axvline(5.5, color="#90a4ae", ls=":", lw=1.2)
    ax.set_xticks(x_pos); ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("Mean cost ($ / scene, Pooled-13)")
    ax.set_title("C. Nested Search-Budget & Proposal Isolation\n(Structured vs. +Random vs. Adaptive CEM)", pad=8)
    ax.legend(fontsize=7.8, frameon=True, loc="best")

    fig.suptitle("Phase 1A Deployable Matched Evaluation & Search-Budget Isolation (Zero Privileged Test Access)", fontsize=11, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(P1A_DIR / "fig_p1a_2_deployable_and_search.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def make_fig3(summary: dict) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.2))
    ks = [0, 2, 4, 8, 16, 32, 64]
    k_keys = [f"K={k}" for k in ks]
    x_pos = np.arange(len(ks))

    panels = [
        ("channel_brier", "A. Channel Probability Brier Error $\\downarrow$", "Mean Brier error"),
        ("spearman_rank", "B. Intervention Cost Ranking (Spearman $\\rho$) $\\uparrow$", "Mean Spearman $\\rho$"),
        ("within_10c_intervention_pct", "C. Near-Optimal Intervention ID (within $0.10) $\\uparrow$", "Scenes within $0.10 of best (%)"),
        ("regret_with_escalation_usd", "D. Downstream Decision Regret (with Escalation) $\\downarrow$", "Mean regret ($ / scene)"),
    ]
    series = [
        ("natural_9", "rich_phys_dopt", "Natural-9: Rich-Phys D-Opt", "#1e88e5", "-o"),
        ("natural_9", "rich_phys_random5", "Natural-9: Rich-Phys Random (5x)", "#90caf9", "--o"),
        ("natural_9", "surrogate_s0_dopt", "Natural-9: Surrogate-s0 D-Opt", "#5c6bc0", ":^"),
        ("controlled_cross_modality_4", "rich_phys_dopt", "Cross-Mod-4: Rich-Phys D-Opt", "#d81b60", "-s"),
        ("controlled_cross_modality_4", "rich_phys_random5", "Cross-Mod-4: Rich-Phys Random (5x)", "#f48fb1", "--s"),
        ("controlled_cross_modality_4", "surrogate_s0_dopt", "Cross-Mod-4: Surrogate-s0 D-Opt", "#8e24aa", ":D"),
    ]
    sc = summary["sample_complexity_curves"]
    for ax, (mkey, title, ylabel) in zip(axes.ravel(), panels):
        for ckey, mtype, lab, col, fmt in series:
            ys = [sc[ckey][kk][mtype][mkey] for kk in k_keys]
            ax.plot(x_pos, ys, fmt, color=col, lw=1.9, ms=5.5, label=lab)
        ax.set_xticks(x_pos)
        ax.set_xticklabels([str(k) for k in ks])
        ax.set_xlabel("Paired calibration probes $K$ (from fresh pool 610000..610063)")
        ax.set_ylabel(ylabel)
        ax.set_title(title, pad=7)
        if mkey == "channel_brier":
            ax.legend(fontsize=7.8, frameon=True, loc="best")

    fig.suptitle("Phase 1A Sample Complexity: Channel Calibration vs. Intervention Preference Identification (K = 0..64)", fontsize=11.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(P1A_DIR / "fig_p1a_3_sample_complexity.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    _style()
    summary = json.loads((P1A_DIR / "phase1a_summary.json").read_text(encoding="utf-8"))
    make_fig1(summary)
    make_fig2(summary)
    make_fig3(summary)
    print(f"Generated 3 Phase 1A decision plots in {P1A_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
