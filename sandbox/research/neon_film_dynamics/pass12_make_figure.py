"""Generate Pass 12 4-panel summary figure (`outputs_v2/fig7_pass12_drag_twins_stageb_ux.png`):
  Panel A: Free-Flight Aerodynamic Drag Branch (`L4_air_drag` Stage A & Stage B + `L0` negative controls)
  Panel B: Stage-B Identical-Demo-1 Twins (Noisy fitted geometry, ZERO GT `h_idx`: M1_per_surf vs M1_global & Energy Score)
  Panel C: Closed-Loop Calibration UX on Disjoint `rep_86500` (`N=288`, 100% coverage & abstention)
  Panel D: 5-Way Stage-B Architecture Ablation (`core_matched` N=72 & unseen nonlinear `L2` N=16)
"""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs_v2")


def main():
    d_drag_a = json.load(open(os.path.join(OUT, "pass12_freeflight_drag_branch.json")))
    d_drag_b = json.load(open(os.path.join(OUT, "pass12_stage_b_drag_test.json")))
    d_twins = json.load(open(os.path.join(OUT, "pass12_stage_b_twins.json")))
    d_ux = json.load(open(os.path.join(OUT, "pass12_closed_loop_retap_ux.json")))
    d_p11c = json.load(open(os.path.join(OUT, "pass11_per_scene_headroom.json")))
    d_p11d = json.load(open(os.path.join(OUT, "pass11_stage_b_coopt_oracle.json")))
    d_para = json.load(open(os.path.join(OUT, "pass12_parabola_stage_b_solver.json")))
    d_clean = json.load(open(os.path.join(OUT, "pass12_stage_b_clean_coopt.json")))
    d_uni = json.load(open(os.path.join(OUT, "pass12_stage_b_unified_coopt.json")))

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10.2), dpi=160)
    fig.patch.set_facecolor("#ffffff")

    # Panel A: Free-Flight Drag Branch (Stage A & Stage B)
    ax = axes[0, 0]
    cats = ["Stage A\nL4 All (36q)", "Stage A\nL4 OOD (12q)", "Stage A\nL0 Neg (36q)", "Stage B\nL4 All (36q)", "Stage B\nL4 OOD (12q)", "Stage B\nL0 Neg (36q)"]
    m0_v = [
        100 * d_drag_a["results"]["L4_air_drag_standard"]["all_6q"]["methods"]["M0_frozen"]["pass30"],
        100 * d_drag_a["results"]["L4_air_drag_standard"]["ood_long_flight_2q"]["methods"]["M0_frozen"]["pass30"],
        100 * d_drag_a["results"]["L0_newtonian_neg_control"]["all_6q"]["methods"]["M0_frozen"]["pass30"],
        100 * d_drag_b["results"]["L4_air_drag_stage_b"]["all_6q"]["methods"]["M0_learnFilm"]["pass30"],
        100 * d_drag_b["results"]["L4_air_drag_stage_b"]["ood_long_flight_2q"]["methods"]["M0_learnFilm"]["pass30"],
        100 * d_drag_b["results"]["L0_neg_control_stage_b"]["all_6q"]["methods"]["M0_learnFilm"]["pass30"],
    ]
    mc_v = [
        100 * d_drag_a["results"]["L4_air_drag_standard"]["all_6q"]["methods"]["M1_contact_only_2demo"]["pass30"],
        100 * d_drag_a["results"]["L4_air_drag_standard"]["ood_long_flight_2q"]["methods"]["M1_contact_only_2demo"]["pass30"],
        100 * d_drag_a["results"]["L0_newtonian_neg_control"]["all_6q"]["methods"]["M1_contact_only_2demo"]["pass30"],
        100 * d_drag_b["results"]["L4_air_drag_stage_b"]["all_6q"]["methods"]["M1_contact_only_stage_b"]["pass30"],
        100 * d_drag_b["results"]["L4_air_drag_stage_b"]["ood_long_flight_2q"]["methods"]["M1_contact_only_stage_b"]["pass30"],
        100 * d_drag_b["results"]["L0_neg_control_stage_b"]["all_6q"]["methods"]["M1_contact_only_stage_b"]["pass30"],
    ]
    md_v = [
        100 * d_drag_a["results"]["L4_air_drag_standard"]["all_6q"]["methods"]["M1_plus_freeflight_drag_2demo"]["pass30"],
        100 * d_drag_a["results"]["L4_air_drag_standard"]["ood_long_flight_2q"]["methods"]["M1_plus_freeflight_drag_2demo"]["pass30"],
        100 * d_drag_a["results"]["L0_newtonian_neg_control"]["all_6q"]["methods"]["M1_plus_freeflight_drag_2demo"]["pass30"],
        100 * d_drag_b["results"]["L4_air_drag_stage_b"]["all_6q"]["methods"]["M1_plus_drag_stage_b"]["pass30"],
        100 * d_drag_b["results"]["L4_air_drag_stage_b"]["ood_long_flight_2q"]["methods"]["M1_plus_drag_stage_b"]["pass30"],
        100 * d_drag_b["results"]["L0_neg_control_stage_b"]["all_6q"]["methods"]["M1_plus_drag_stage_b"]["pass30"],
    ]
    x = np.arange(len(cats)); w = 0.25
    ax.bar(x - w, m0_v, w, label="M0 Newtonian", color="#94a3b8")
    ax.bar(x, mc_v, w, label="M1 Contact-Only (c_drag=0)", color="#f59e0b")
    ax.bar(x + w, md_v, w, label="M1 + Free-Flight Drag Branch", color="#0ea5e9")
    for i, v in enumerate(md_v):
        ax.text(i + w, v + 1.8, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#0369a1")
    ax.set_xticks(x); ax.set_xticklabels(cats, fontsize=8)
    ax.set_ylim(0, 115); ax.set_ylabel("Within 30 mm while visible (%)")
    ax.set_title("A. Separate Free-Flight Drag Branch (Stage A & Stage B)\nStage A Oracle: 0%→100% | Stage B c_drag est: 0.27 (L4) vs 0.015 (L0)", fontsize=10, fontweight="bold")
    ax.legend(fontsize=8, loc="upper right"); ax.grid(axis="y", alpha=0.25)

    # Panel B: Stage-B Identical-Demo-1 Twins
    ax = axes[0, 1]
    s_tw = d_twins["summary"]
    labels_b = ["M1_global\nMatched", "M1_global\nSwapped", "M1_per_surf\nMatched", "M1_per_surf\nSwapped"]
    peaks_b = [
        s_tw["M1_global_stage_b"]["matched_median_peak_mm"],
        s_tw["M1_global_stage_b"]["swapped_median_peak_mm"],
        s_tw["M1_per_surface_stage_b"]["matched_median_peak_mm"],
        s_tw["M1_per_surface_stage_b"]["swapped_median_peak_mm"],
    ]
    cols_b = ["#f59e0b", "#cbd5e1", "#10b981", "#ef4444"]
    xb = np.arange(len(labels_b))
    bars = ax.bar(xb, peaks_b, width=0.52, color=cols_b)
    for b_, v in zip(bars, peaks_b):
        ax.text(b_.get_x() + b_.get_width() / 2, v + 4, f"{v:.1f} mm", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.axhline(30.0, ls="--", color="#334155", lw=1.0, label="30 mm threshold")
    ax.set_xticks(xb); ax.set_xticklabels(labels_b, fontsize=8.5)
    ax.set_ylim(0, 255); ax.set_ylabel("Median Peak Trajectory Error (mm)")
    es = s_tw["posterior_mean_energy_score_mm"]
    ax.set_title(
        f"B. Stage-B Identical-Demo-1 Twins (6 pairs, ZERO GT geom/h_idx)\n"
        f"M1_per_surf cos={s_tw['M1_per_surface_stage_b']['median_signed_cos']:.3f} vs global {s_tw['M1_global_stage_b']['median_signed_cos']:.3f} | "
        f"Posterior ES: {es['d1_only']}→{es['neg_c2']}(neg)→{es['dist_c2']}mm(dist)",
        fontsize=9.2, fontweight="bold",
    )
    ax.legend(fontsize=8, loc="upper left"); ax.grid(axis="y", alpha=0.25)

    # Panel C: Closed-Loop Calibration UX on Disjoint rep_86500
    ax = axes[1, 0]
    ux_all = d_ux["combined"]
    ux_cs = d_ux["by_condition"]["clean_severe"]
    ux_sh = d_ux["by_condition"]["shaky_compressed_moderate"]
    xc = np.arange(3); wc = 0.19
    g_single = [100 * ux_all["single_tap_proceed"], 100 * ux_cs["single_tap_proceed"], 100 * ux_sh["single_tap_proceed"]]
    g_2x = [100 * ux_all["selective_2x_retap_average"], 100 * ux_cs["selective_2x_retap_average"], 100 * ux_sh["selective_2x_retap_average"]]
    g_lp = [100 * ux_all["always_zoom_loupe"], 100 * ux_cs["always_zoom_loupe"], 100 * ux_sh["always_zoom_loupe"]]
    g_ab = [100 * ux_all["abstain_only_accepted_acc"], 100 * ux_cs["abstain_only_accepted_acc"], 100 * ux_sh["abstain_only_accepted_acc"]]
    ax.bar(xc - 1.5 * wc, g_single, wc, label="Single Tap (100% cov)", color="#94a3b8")
    ax.bar(xc - 0.5 * wc, g_2x, wc, label="Selective 2× Retap Avg (100% cov, 47% prompt)", color="#2563eb")
    ax.bar(xc + 0.5 * wc, g_lp, wc, label="Always 2.5× Loupe (100% cov, 100% prompt)", color="#6366f1")
    ax.bar(xc + 1.5 * wc, g_ab, wc, label="Abstain on Flagged (53% cov)", color="#10b981")
    for i in range(3):
        ax.text(i - 0.5 * wc, g_2x[i] + 1.2, f"{g_2x[i]:.1f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#1d4ed8")
        ax.text(i + 1.5 * wc, g_ab[i] + 1.2, f"{g_ab[i]:.1f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#047857")
    ax.set_xticks(xc); ax.set_xticklabels(["Combined\n(N=288)", "Clean Severe\n(N=144)", "Shaky+Mod\n(N=144)"], fontsize=8.5)
    ax.set_ylim(0, 102); ax.set_ylabel("Within 30 mm while visible (%)")
    ax.set_title(
        f"C. Closed-Loop Calibration UX (Disjoint rep_86500, Pre-Drop Card)\n"
        f"Selective 2× Avg: +{ux_all['gain_2x_avg_pp']:.2f} pp (95% CI [{ux_all['ci95_2x_avg_pp'][0]:+.2f}, {ux_all['ci95_2x_avg_pp'][1]:+.2f}])",
        fontsize=9.5, fontweight="bold",
    )
    ax.legend(fontsize=7.5, loc="lower right"); ax.grid(axis="y", alpha=0.25)

    # Panel D: Stage-B Architecture Ablation (Core N=72 & Unseen L2 N=16)
    ax = axes[1, 1]
    sb_labels = [
        "1. Frozen\nlearnFilm",
        "2. Visual\nCo-Opt\n(P11D)",
        "3. Parabola\nScale\n(neg!)",
        "4. Edge-Anch\nNo-Para\n(P12B)",
        "5. Unified\nClean Co-Opt\n(P12C)",
    ]
    sb11 = d_p11c["stage_B_fitted_geometry_noisy"]["results"]
    core_m1 = [
        100 * sb11["core_matched"]["overall"]["methods"]["M1_global_1demo"]["pass30"],
        100 * d_p11d["groups"]["core_matched"]["methods"]["M1_coopt_2demo"]["pass30"],
        100 * d_para["groups"]["core_matched"]["methods"][d_para["groups"]["core_matched"]["best_conventional_m1"]]["pass30"],
        100 * d_clean["groups"]["core_matched"]["methods"][d_clean["groups"]["core_matched"]["best_conventional_m1"]]["pass30"],
        100 * d_uni["groups"]["core_matched"]["methods"][d_uni["groups"]["core_matched"]["best_conventional_m1"]]["pass30"],
    ]
    core_or = [
        100 * sb11["core_matched"]["overall"]["methods"]["Oracle_same_backend"]["pass30"],
        100 * d_p11d["groups"]["core_matched"]["methods"]["Oracle_coopt_2demo"]["pass30"],
        100 * d_para["groups"]["core_matched"]["methods"]["Oracle_parabola_coopt"]["pass30"],
        100 * d_clean["groups"]["core_matched"]["methods"]["Oracle_clean_coopt"]["pass30"],
        100 * d_uni["groups"]["core_matched"]["methods"]["Oracle_unified_coopt"]["pass30"],
    ]
    l2_or = [
        100 * sb11["unseen_nonlinear_law"]["overall"]["methods"]["Oracle_same_backend"]["pass30"],
        100 * d_p11d["groups"]["unseen_nonlinear_law"]["methods"]["Oracle_coopt_2demo"]["pass30"],
        100 * d_para["groups"]["unseen_nonlinear_law"]["methods"]["Oracle_parabola_coopt"]["pass30"],
        100 * d_clean["groups"]["unseen_nonlinear_law"]["methods"]["Oracle_clean_coopt"]["pass30"],
        100 * d_uni["groups"]["unseen_nonlinear_law"]["methods"]["Oracle_unified_coopt"]["pass30"],
    ]
    xd = np.arange(len(sb_labels)); wd = 0.25
    ax.bar(xd - wd, core_m1, wd, label="Core Best M1 (N=72)", color="#f59e0b")
    ax.bar(xd, core_or, wd, label="Core Oracle (N=72)", color="#2563eb")
    ax.bar(xd + wd, l2_or, wd, label="Unseen L2 Oracle (N=16)", color="#10b981")
    for i in range(len(sb_labels)):
        ax.text(i, core_or[i] + 1.5, f"{core_or[i]:.0f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#1d4ed8")
        ax.text(i + wd, l2_or[i] + 1.5, f"{l2_or[i]:.0f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#047857")
    ax.set_xticks(xd); ax.set_xticklabels(sb_labels, fontsize=8)
    ax.set_ylim(0, 80); ax.set_ylabel("Within 30 mm while visible (%)")
    u_hr = d_uni["groups"]["core_matched"]["headroom_oracle_vs_best_m1_pp"]
    u_ci = d_uni["groups"]["core_matched"]["ci95_pp"]
    ax.set_title(f"D. Stage-B Noisy Fitted-Geometry Ablation (Zero Training)\nUnified Co-Opt Core Headroom: {u_hr:+.1f} pp (95% CI [{u_ci[0]:+.1f}, {u_ci[1]:+.1f}])", fontsize=9.5, fontweight="bold")
    ax.legend(fontsize=7.5, loc="upper left"); ax.grid(axis="y", alpha=0.25)

    fig.suptitle("Afterimage Pass 12 — Training-Free Free-Flight Drag, Stage-B Twins, Closed-Loop Retap UX & Stage-B Co-Opt Ablation", fontsize=12, fontweight="bold", y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_png = os.path.join(OUT, "fig7_pass12_drag_twins_stageb_ux.png")
    fig.savefig(out_png, dpi=160)
    print(f"Saved {out_png}", flush=True)


if __name__ == "__main__":
    main()
