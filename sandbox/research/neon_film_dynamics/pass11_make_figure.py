"""Generate 4-panel Pass 11 empirical summary figure (`outputs_v2/fig6_pass11_verifier_card_headroom.png`)."""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "outputs_v2")


def main():
    taps = json.load(open(os.path.join(OUT_DIR, "pass11_tap_sensitivity.json")))
    card = json.load(open(os.path.join(OUT_DIR, "pass11_card_preconditions.json")))
    cabl = json.load(open(os.path.join(OUT_DIR, "pass11_card_interference_ablation.json")))
    hr = json.load(open(os.path.join(OUT_DIR, "pass11_per_scene_headroom.json")))
    coopt = json.load(open(os.path.join(OUT_DIR, "pass11_stage_b_coopt_oracle.json")))

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), dpi=160)
    fig.patch.set_facecolor("#ffffff")

    # Panel A: General Tap-Sensitivity Retap Policy (Coverage vs Accuracy)
    ax = axes[0, 0]
    for panel, col, lbl in [("rep_86500", "#2563eb", "Disjoint Rep (86500, N=288)"), ("dev_86000", "#d97706", "Dev (86000, N=216)")]:
        ps = taps["partB_general_tap_sensitivity_policy"][panel]
        sw = ps["threshold_sweep"]
        covs = [100 * x["coverage"] for x in sw] + [100.0]
        accs = [100 * x["accepted_subset_acc"] for x in sw] + [100 * ps["always_proceed_acc"]]
        ax.plot(covs, accs, marker="o", linewidth=2.2, color=col, label=lbl)
        ax.axhline(100 * ps["always_proceed_acc"], linestyle="--", linewidth=1.1, color=col, alpha=0.55)
    ax.set_title("A. General ±1.5px Tap-Sensitivity Retap Policy\n(Accepted Accuracy vs Coverage; Dashed = Always Proceed)", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Coverage (% requests proceeding without retap)")
    ax.set_ylabel("Accuracy <=30 mm while visible (%)")
    ax.set_ylim(25, 98)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5, loc="lower left")

    # Panel B: Metadata-Free Visible Card Preconditions & Ablation (Disjoint Rep 86500)
    ax = axes[0, 1]
    rep_sev = card["panels"]["rep_86500"]["clean_severe"]
    ab_rem = cabl["results"]["clean_severe__card_removed_before_drop"]
    ab_fr = cabl["results"]["clean_frontal__card_removed_before_drop"]
    labels = ["Severe\nNo Rect", "Severe\nRemoved\n(MF Card)", "Severe\nPainted\nOver Ramps", "Severe\nOff-Ctr\n(Painted)", "Severe\nPar 10cm\n(Parallel)", "Severe\nTilt 10°\n(Non-Par)", "Severe\nTilt 20°\n(Non-Par)", "Frontal\nNo Rect", "Frontal\nMF Card"]
    vals = [
        100 * ab_rem["no_rect"]["pass30_policy"],
        100 * ab_rem["card_planar_mf"]["pass30_policy"],
        100 * rep_sev["card_planar_centered"]["pass30_policy"],
        100 * rep_sev["card_off_center"]["pass30_policy"],
        100 * rep_sev["card_parallax_10cm"]["pass30_policy"],
        100 * ab_rem["card_out_of_plane_tilt_10deg"]["pass30_policy"],
        100 * ab_rem["card_out_of_plane_tilt_20deg"]["pass30_policy"],
        100 * ab_fr["no_rect"]["pass30_policy"],
        100 * ab_fr["card_planar_mf"]["pass30_policy"],
    ]
    colors = ["#dc2626", "#16a34a", "#2563eb", "#3b82f6", "#0ea5e9", "#f59e0b", "#dc2626", "#64748b", "#059669"]
    bars = ax.bar(range(len(labels)), vals, color=colors, width=0.68)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=7.0)
    ax.set_ylim(0, 96)
    ax.set_ylabel("Policy <=30 mm while visible (%)")
    ax.set_title("B. Metadata-Free Card Preconditions & Ablation (rep_86500)\n(Zero Simulator Metadata; Removed 74% vs Painted 54% vs Tilt 10° 18%)", fontsize=10.2, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.3)

    # Panel C: Stage-A Isolated Dynamics Headroom (Exact Matched Geometry)
    ax = axes[1, 0]
    laws = ["L0_constant", "L1_softening", "L5_hardening", "L2_threshold_spin", "L4_air_drag"]
    law_lbls = ["L0\nNewtonian", "L1\nSoftening", "L5\nHardening", "L2 (Unseen)\nThreshold+Spin", "L4 (Stress)\nAir Drag"]
    def get_a(law, m):
        for g in hr["stage_A_isolated_dynamics"].values():
            if law in g["by_law"]:
                return 100 * g["by_law"][law]["methods"][m]["pass30"]
        return 0.0
    x = np.arange(len(laws))
    w = 0.22
    m0 = [get_a(l, "M0_1demo") for l in laws]
    m1g = [get_a(l, "M1_global_2demo") for l in laws]
    m1s = [get_a(l, "M1_per_surf_2demo") for l in laws]
    orc = [get_a(l, "Oracle_same_backend") for l in laws]
    ax.bar(x - 1.5 * w, m0, w, label="M0 (Frozen)", color="#94a3b8")
    ax.bar(x - 0.5 * w, m1g, w, label="M1 Global (2-demo)", color="#f59e0b")
    ax.bar(x + 0.5 * w, m1s, w, label="M1 Per-Surf (2-demo)", color="#0ea5e9")
    ax.bar(x + 1.5 * w, orc, w, label="Oracle (Same Backend)", color="#16a34a")
    ax.set_xticks(x)
    ax.set_xticklabels(law_lbls, fontsize=8)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Accuracy <=30 mm while visible (%)")
    ax.set_title("C. Stage A Isolated Dynamics (42/42 Converged)\nCore Headroom +23.3 pp | Unseen L2 +66.7 pp | L4 Contact-Only 0%", fontsize=10.5, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=7.8, loc="upper right", ncol=2)

    # Panel D: Stage-B Fitted Geometry — Frozen Newtonian learnFilm vs Diff. Joint Co-Opt
    ax = axes[1, 1]
    cats = ["Core (L0/L1/L5)\nN=72", "L1 Softening\nN=24", "Unseen L2\nN=16"]
    sb_core = hr["stage_B_fitted_geometry_noisy"]["results"]["core_matched"]
    sb_l2 = hr["stage_B_fitted_geometry_noisy"]["results"]["unseen_nonlinear_law"]
    co_core = coopt["groups"]["core_matched"]
    co_l2 = coopt["groups"]["unseen_nonlinear_law"]
    y_m0_lf = [100 * sb_core["overall"]["methods"]["M0_1demo"]["pass30"], 100 * sb_core["by_law"]["L1_softening"]["methods"]["M0_1demo"]["pass30"], 100 * sb_l2["overall"]["methods"]["M0_1demo"]["pass30"]]
    y_or_lf = [100 * sb_core["overall"]["methods"]["Oracle_same_backend"]["pass30"], 100 * sb_core["by_law"]["L1_softening"]["methods"]["Oracle_same_backend"]["pass30"], 100 * sb_l2["overall"]["methods"]["Oracle_same_backend"]["pass30"]]
    y_m1_co = [100 * co_core["methods"]["M1_coopt_2demo"]["pass30"], 100 * co_core["by_law"]["L1_softening"]["M1_coopt_2demo"], 100 * co_l2["methods"]["M1_coopt_2demo"]["pass30"]]
    y_or_co = [100 * co_core["methods"]["Oracle_coopt_2demo"]["pass30"], 100 * co_core["by_law"]["L1_softening"]["Oracle_coopt_2demo"], 100 * co_l2["methods"]["Oracle_coopt_2demo"]["pass30"]]
    x2 = np.arange(len(cats))
    ax.bar(x2 - 1.5 * w, y_m0_lf, w, label="Frozen learnFilm M0", color="#94a3b8")
    ax.bar(x2 - 0.5 * w, y_or_lf, w, label="True Law on Frozen learnFilm", color="#dc2626")
    ax.bar(x2 + 0.5 * w, y_m1_co, w, label="Visual Co-Opt M1 (2-demo)", color="#f59e0b")
    ax.bar(x2 + 1.5 * w, y_or_co, w, label="Visual Co-Opt Oracle (2-demo)", color="#16a34a")
    ax.set_xticks(x2)
    ax.set_xticklabels(cats, fontsize=8.5)
    ax.set_ylim(0, 72)
    ax.set_ylabel("Accuracy <=30 mm while visible (%)")
    ax.set_title("D. Stage B Noisy Fitted Geometry: Why Frozen learnFilm Fails\nJoint Visual+Physics Co-Opt Rescues L2 0% -> 56.2% (4.9mm med)", fontsize=10.5, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=7.8, loc="upper right")

    plt.tight_layout(pad=1.6)
    out_png = os.path.join(OUT_DIR, "fig6_pass11_verifier_card_headroom.png")
    plt.savefig(out_png, dpi=160)
    print(f"Saved -> {out_png}")


if __name__ == "__main__":
    main()
