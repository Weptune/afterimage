"""Generate Pass 13 4-panel breakthrough figure (`outputs_v2/fig8_pass13_stage_b_breakthrough.png`):
  Panel A: Stage-B Ceiling Factorization (`diagnose_stage_b_ceiling`: Exact 91.7% -> Raw plankAt 45.8% -> Pass 13!)
  Panel B: Full 36-Course Stage-B Panel (`N=120` Core + `N=24` Unseen L2) — Pass 13 vs Frozen learnFilm vs Pass 11D
  Panel C: Per-Law Breakdown across ALL 5 Physics Families on Stage B (`L0`, `L1`, `L5`, `L2`, `L4`!)
  Panel D: Unified Phase-0 Visual Frontend on Stage-B `L4_air_drag` & `L0` Negative Control (vs shipping `learnFilm`)
"""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs_v2")


def main():
    d_p11c = json.load(open(os.path.join(OUT, "pass11_per_scene_headroom.json")))
    d_p11d = json.load(open(os.path.join(OUT, "pass11_stage_b_coopt_oracle.json")))
    d_p12d = json.load(open(os.path.join(OUT, "pass12_stage_b_drag_test.json")))
    d_p13f = json.load(open(os.path.join(OUT, "pass13_stage_b_full_36courses.json")))
    d_p13v = json.load(open(os.path.join(OUT, "pass13_stage_b_visual_drag.json")))

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10.2), dpi=160)
    fig.patch.set_facecolor("#ffffff")

    # Panel A: Pass 13 Stage-B Ceiling Factorization (Why Stage B Was Stuck at 48.6%)
    ax = axes[0, 0]
    labs_a = [
        "Stage A\nExact All\n(Oracle)",
        "Raw plankAt\n+ Exact Mat\n(Geom Loss)",
        "Fix dL\nOnly\n(+13.9pp)",
        "Fix dn/dang\nOnly\n(+19.5pp)",
        "Simult. Adam\nExact Geom\n(Opt Loss)",
        "Causal Grid\n+ Drag0\nExact Geom",
    ]
    vals_a = [91.7, 45.8, 59.7, 65.3, 58.3, 70.8]
    cols_a = ["#0f172a", "#ef4444", "#f59e0b", "#10b981", "#f97316", "#2563eb"]
    xa = np.arange(len(labs_a))
    bars = ax.bar(xa, vals_a, width=0.56, color=cols_a)
    for b_, v in zip(bars, vals_a):
        ax.text(b_.get_x() + b_.get_width() / 2, v + 1.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(xa); ax.set_xticklabels(labs_a, fontsize=8)
    ax.set_ylim(0, 108); ax.set_ylabel("Core Stage-B Oracle Pass30 (%)")
    dn = d_p13f["phase0_dn_px"]
    ax.set_title(
        f"A. Diagnosing the 42pp Stage-B Gap (N=72 Core)\n"
        f"Phase-0 Law-Invariant Snap cuts dn_px: {dn['raw_median']:.2f} → {dn['snapped_median']:.2f} px (14×!)",
        fontsize=9.5, fontweight="bold",
    )
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Full 36-Course Stage-B Panel (N=120 Core, N=24 L2) vs Pass 11C & Pass 11D
    ax = axes[0, 1]
    sb11 = d_p11c["stage_B_fitted_geometry_noisy"]["results"]
    fc = d_p13f["full_panel"]["core_matched"]
    fl2 = d_p13f["full_panel"]["unseen_nonlinear_law"]
    cats_b = ["Core Best M1\n(Training-Free)", "Core Oracle\n(Stage B)", "Unseen L2 M1\n(Training-Free)", "Unseen L2 Oracle\n(Stage B)"]
    v_froz = [
        100 * sb11["core_matched"]["overall"]["methods"]["M1_global_1demo"]["pass30"],
        100 * sb11["core_matched"]["overall"]["methods"]["Oracle_same_backend"]["pass30"],
        100 * sb11["unseen_nonlinear_law"]["overall"]["methods"]["M1_global_1demo"]["pass30"],
        100 * sb11["unseen_nonlinear_law"]["overall"]["methods"]["Oracle_same_backend"]["pass30"],
    ]
    v_p11d = [
        100 * d_p11d["groups"]["core_matched"]["methods"]["M1_coopt_2demo"]["pass30"],
        100 * d_p11d["groups"]["core_matched"]["methods"]["Oracle_coopt_2demo"]["pass30"],
        100 * d_p11d["groups"]["unseen_nonlinear_law"]["methods"]["M1_coopt_2demo"]["pass30"],
        100 * d_p11d["groups"]["unseen_nonlinear_law"]["methods"]["Oracle_coopt_2demo"]["pass30"],
    ]
    v_p13 = [
        100 * fc["methods"][fc["best_conventional_m1"]]["pass30"],
        100 * fc["methods"]["P13_Oracle"]["pass30"],
        100 * fl2["methods"][fl2["best_conventional_m1"]]["pass30"],
        100 * fl2["methods"]["P13_Oracle"]["pass30"],
    ]
    xb = np.arange(len(cats_b)); wb = 0.25
    ax.bar(xb - wb, v_froz, wb, label="Frozen learnFilm (P11C, N=72/16)", color="#94a3b8")
    ax.bar(xb, v_p11d, wb, label="Visual Co-Opt (P11D, N=72/16)", color="#f59e0b")
    ax.bar(xb + wb, v_p13, wb, label="Pass 13 3-Phase (Full N=120/24!)", color="#2563eb")
    for i, v in enumerate(v_p13):
        ax.text(i + wb, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=8, fontweight="bold", color="#1d4ed8")
    ax.set_xticks(xb); ax.set_xticklabels(cats_b, fontsize=8.2)
    ax.set_ylim(0, 108); ax.set_ylabel("Within 30 mm while visible (%)")
    ax.set_title(
        f"B. Full 36-Course Stage-B Progression (Zero GT Geometry)\n"
        f"Core HR: {fc['headroom_oracle_vs_best_m1_pp']:+.1f}pp [{fc['ci95_pp'][0]:+.1f},{fc['ci95_pp'][1]:+.1f}] | "
        f"L2 HR: {fl2['headroom_oracle_vs_best_m1_pp']:+.1f}pp [{fl2['ci95_pp'][0]:+.1f},{fl2['ci95_pp'][1]:+.1f}]",
        fontsize=9.2, fontweight="bold",
    )
    ax.legend(fontsize=7.8, loc="upper left"); ax.grid(axis="y", alpha=0.25)

    # Panel C: Per-Law Stage-B Breakdown Across ALL 5 Physics Families!
    ax = axes[1, 0]
    laws_c = ["L0 Constant\n(N=40)", "L1 Softening\n(N=40)", "L5 Hardening\n(N=40)", "L2 Thresh+Spin\n(N=24)", "L4 Air Drag\n(N=24 std)"]
    m0_c = [
        100 * fc["by_law"]["L0_constant"]["P13_M0"],
        100 * fc["by_law"]["L1_softening"]["P13_M0"],
        100 * fc["by_law"]["L5_hardening"]["P13_M0"],
        100 * fl2["by_law"]["L2_threshold_spin"]["P13_M0"],
        100 * d_p12d["results"]["L4_air_drag_stage_b"]["standard_4q"]["methods"]["M0_learnFilm"]["pass30"],
    ]
    m1_c = [
        100 * max(fc["by_law"]["L0_constant"]["P13_M1_global"], fc["by_law"]["L0_constant"]["P13_M1_per_surf"]),
        100 * max(fc["by_law"]["L1_softening"]["P13_M1_global"], fc["by_law"]["L1_softening"]["P13_M1_per_surf"]),
        100 * max(fc["by_law"]["L5_hardening"]["P13_M1_global"], fc["by_law"]["L5_hardening"]["P13_M1_per_surf"]),
        100 * max(fl2["by_law"]["L2_threshold_spin"]["P13_M1_global"], fl2["by_law"]["L2_threshold_spin"]["P13_M1_per_surf"]),
        100 * d_p13v["results"]["L4_air_drag_visual_p0"]["standard_4q"]["methods"]["M1_plus_drag_visual_p0"]["pass30"],
    ]
    or_c = [
        100 * fc["by_law"]["L0_constant"]["P13_Oracle"],
        100 * fc["by_law"]["L1_softening"]["P13_Oracle"],
        100 * fc["by_law"]["L5_hardening"]["P13_Oracle"],
        100 * fl2["by_law"]["L2_threshold_spin"]["P13_Oracle"],
        100 * d_p13v["results"]["L4_air_drag_visual_p0"]["standard_4q"]["methods"]["Oracle_with_drag_visual_p0"]["pass30"],
    ]
    xc = np.arange(len(laws_c)); wc = 0.25
    ax.bar(xc - wc, m0_c, wc, label="M0 Newtonian (Stage B)", color="#94a3b8")
    ax.bar(xc, m1_c, wc, label="Pass 13 Training-Free M1 (+Drag on L4)", color="#0ea5e9")
    ax.bar(xc + wc, or_c, wc, label="Pass 13 Stage-B Oracle", color="#10b981")
    for i in range(len(laws_c)):
        ax.text(i, m1_c[i] + 1.5, f"{m1_c[i]:.0f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#0369a1")
        ax.text(i + wc, or_c[i] + 1.5, f"{or_c[i]:.0f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#047857")
    ax.set_xticks(xc); ax.set_xticklabels(laws_c, fontsize=8.2)
    ax.set_ylim(0, 114); ax.set_ylabel("Within 30 mm while visible (%)")
    ax.set_title("C. Pass 13 Stage-B Per-Law Breakdown Across All 5 Physics Families\n(All Visual Fitted Geometry + 0.25 px Noise, Zero Training)", fontsize=9.5, fontweight="bold")
    ax.legend(fontsize=7.8, loc="upper left"); ax.grid(axis="y", alpha=0.25)

    # Panel D: Stage-B L4_air_drag & L0 Control — learnFilm vs Unified Phase-0 Visual Frontend
    ax = axes[1, 1]
    cats_d = ["L4 Std 4q\n(N=24)", "L4 OOD 2q\n(N=12)", "L4 All 6q\n(N=36)", "L0 Neg Std\n(N=24)", "L0 Neg All\n(N=36)"]
    v_lf = [
        100 * d_p12d["results"]["L4_air_drag_stage_b"]["standard_4q"]["methods"]["M0_learnFilm"]["pass30"],
        100 * d_p12d["results"]["L4_air_drag_stage_b"]["ood_long_flight_2q"]["methods"]["M0_learnFilm"]["pass30"],
        100 * d_p12d["results"]["L4_air_drag_stage_b"]["all_6q"]["methods"]["M0_learnFilm"]["pass30"],
        100 * d_p12d["results"]["L0_neg_control_stage_b"]["standard_4q"]["methods"]["M0_learnFilm"]["pass30"],
        100 * d_p12d["results"]["L0_neg_control_stage_b"]["all_6q"]["methods"]["M0_learnFilm"]["pass30"],
    ]
    v_vc = [
        100 * d_p13v["results"]["L4_air_drag_visual_p0"]["standard_4q"]["methods"]["M1_contact_only_visual_p0"]["pass30"],
        100 * d_p13v["results"]["L4_air_drag_visual_p0"]["ood_long_flight_2q"]["methods"]["M1_contact_only_visual_p0"]["pass30"],
        100 * d_p13v["results"]["L4_air_drag_visual_p0"]["all_6q"]["methods"]["M1_contact_only_visual_p0"]["pass30"],
        100 * d_p13v["results"]["L0_neg_control_visual_p0"]["standard_4q"]["methods"]["M1_contact_only_visual_p0"]["pass30"],
        100 * d_p13v["results"]["L0_neg_control_visual_p0"]["all_6q"]["methods"]["M1_contact_only_visual_p0"]["pass30"],
    ]
    v_vd = [
        100 * d_p13v["results"]["L4_air_drag_visual_p0"]["standard_4q"]["methods"]["M1_plus_drag_visual_p0"]["pass30"],
        100 * d_p13v["results"]["L4_air_drag_visual_p0"]["ood_long_flight_2q"]["methods"]["M1_plus_drag_visual_p0"]["pass30"],
        100 * d_p13v["results"]["L4_air_drag_visual_p0"]["all_6q"]["methods"]["M1_plus_drag_visual_p0"]["pass30"],
        100 * d_p13v["results"]["L0_neg_control_visual_p0"]["standard_4q"]["methods"]["M1_plus_drag_visual_p0"]["pass30"],
        100 * d_p13v["results"]["L0_neg_control_visual_p0"]["all_6q"]["methods"]["M1_plus_drag_visual_p0"]["pass30"],
    ]
    xd = np.arange(len(cats_d)); wd = 0.25
    ax.bar(xd - wd, v_lf, wd, label="Shipping M0 learnFilm", color="#94a3b8")
    ax.bar(xd, v_vc, wd, label="Phase-0 Visual M1 (c_drag=0)", color="#f59e0b")
    ax.bar(xd + wd, v_vd, wd, label="Phase-0 Visual M1 + Drag (826 ms)", color="#0ea5e9")
    for i, v in enumerate(v_vd):
        ax.text(i + wd, v + 1.5, f"{v:.0f}%", ha="center", va="bottom", fontsize=8, fontweight="bold", color="#0369a1")
    ax.set_xticks(xd); ax.set_xticklabels(cats_d, fontsize=8.2)
    ax.set_ylim(0, 92); ax.set_ylabel("Within 30 mm while visible (%)")
    g4 = d_p13v["results"]["L4_air_drag_visual_p0"]["standard_4q"]
    ax.set_title(
        f"D. Unified Phase-0 Visual Frontend on Stage-B L4 Air Drag\n"
        f"L4 Std: +{g4['gain_drag_vs_contact_only_pp']:.1f}pp CI [{g4['ci95_pp'][0]:+.1f},{g4['ci95_pp'][1]:+.1f}] | L0 est c_drag={d_p13v['results']['L0_neg_control_visual_p0']['estimated_c_drag_median']}",
        fontsize=9.2, fontweight="bold",
    )
    ax.legend(fontsize=7.8, loc="upper right"); ax.grid(axis="y", alpha=0.25)

    fig.suptitle("Afterimage Pass 13 — Breaking the Stage-B Ceiling via Law-Invariant Contact Snapping & Causal Grid Co-Optimization", fontsize=11.8, fontweight="bold", y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_png = os.path.join(OUT, "fig8_pass13_stage_b_breakthrough.png")
    fig.savefig(out_png, dpi=160)
    print(f"Saved {out_png}", flush=True)


if __name__ == "__main__":
    main()
