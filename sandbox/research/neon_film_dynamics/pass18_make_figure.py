"""Generate Pass 18 4-panel summary figure (`outputs_v2/fig12_pass18_repairs_uncertainty_feasibility.png`):
  Panel A: Pass 18A API Repairs — 24/30/60/120 fps Clock Parity + Browser MP4 Upload Stage Timings
  Panel B: Pass 18B Strict 8-Pair Unseen Twins — 0/16 False Certainty, 0/8 Worsened & 5x Point Gain
  Panel C: Pass 18C Fresh 12-Layout Paired Family-Blind ML Feasibility Panel (N=240, Independent-Layout CI)
  Panel D: Pass 18C Same-Range Threshold Identifiability (Low D1 vs Neg vs Random vs Fast Impact Clip 2)
"""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs_v2")


def main():
    d_br = json.load(open(os.path.join(OUT, "pass18_browser_upload_smoke.json")))
    d_tw = json.load(open(os.path.join(OUT, "pass18_strict_twins_uncertainty.json")))
    d_ml = json.load(open(os.path.join(OUT, "pass18_ml_feasibility_summary.json")))

    fig, axes = plt.subplots(2, 2, figsize=(14.8, 10.2), dpi=160)
    fig.patch.set_facecolor("#ffffff")

    # Panel A: Browser Upload Stage-by-Stage Latency Breakdown (Fit-Only Strictly Separated!)
    ax = axes[0, 0]
    tm = d_br["timingsMs"]
    stages = ["Import\nES Mod", "Native\nDecode\n(30fps MP4)", "Browser\nTrack", "Trim +\nPhase-0\nSnap", "Fit Only\n(v2.0.0\n80 evals)", "Forecast\n(4s RK4)"]
    vals_a = [tm["importMs"], tm["decodeMs"], tm["trackMs"], tm["setupMs"], tm["fitMs"], tm["forecastMs"]]
    cols_a = ["#94a3b8", "#f59e0b", "#64748b", "#06b6d4", "#10b981", "#2563eb"]
    xa = np.arange(len(stages))
    bars = ax.bar(xa, vals_a, width=0.56, color=cols_a)
    for b_, v in zip(bars, vals_a):
        ax.text(b_.get_x() + b_.get_width() / 2, v + 10, f"{v:.1f}ms", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax.set_xticks(xa); ax.set_xticklabels(stages, fontsize=7.8)
    ax.set_ylim(0, max(vals_a) * 1.24); ax.set_ylabel("Wall-Clock Time in Chromium (ms)")
    ax.set_title(
        f"A. Pass 18A Browser-Only 30fps MP4 Upload Smoke (Zero FFmpeg)\n"
        f"End-to-End: {tm['totalEndToEndMs']:.1f}ms | Fit-Only: {tm['fitMs']:.1f}ms | 24/30/60/120fps: 3.8–4.1mm",
        fontsize=9.2, fontweight="bold",
    )
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Pass 18B Strict 8-Pair Unseen Twins (48 Rendered H.264 MP4s)
    ax = axes[0, 1]
    pf = d_tw["partB_summary"]["point_forecasts"]
    labs_b = ["M0\n1-Demo", "Constant\nPer-Surf", "Continuous\nPer-Surf v2.0", "Swapped\nControl"]
    vals_b = [
        100 * pf["m0_1demo"]["pass30"],
        100 * pf["const_per_surface"]["pass30"],
        100 * pf["continuous_per_surface"]["pass30"],
        100 * pf["continuous_per_surface"]["swapped_pass30"],
    ]
    pks_b = [
        pf["m0_1demo"]["peak_mm"]["mean"],
        pf["const_per_surface"]["peak_mm"]["mean"],
        pf["continuous_per_surface"]["peak_mm"]["mean"],
        pf["m0_1demo"]["peak_mm"]["mean"],
    ]
    cols_b = ["#94a3b8", "#f59e0b", "#10b981", "#ef4444"]
    xb = np.arange(len(labs_b))
    bars = ax.bar(xb, vals_b, width=0.50, color=cols_b)
    for b_, v in zip(bars, vals_b):
        ax.text(b_.get_x() + b_.get_width() / 2, v + 1.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(xb); ax.set_xticklabels(labs_b, fontsize=8.3)
    ax.set_ylim(0, max(45, max(vals_b) + 12)); ax.set_ylabel("Within 30 mm while visible (%)")
    es = d_tw["partB_summary"]["full_trajectory_energy_score_mm"]
    ax.set_title(
        f"B. Pass 18B Strict 8-Pair Unseen Twins (51→8 Funnel, 48 MP4s)\n"
        f"Neg False Cert: {d_tw['partB_summary']['neg_false_certainty_count']} | Traj ES: {es['unchanged_d1']['median']}→{es['dist_clip2']['median']}mm (4 imp, 0 worse)",
        fontsize=9.0, fontweight="bold",
    )
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Pass 18C Fresh 12-Layout Paired Family-Blind ML Feasibility Panel (N=240!)
    ax = axes[1, 0]
    laws = ["L0_constant", "L1_softening", "L5_hardening", "L2_threshold_spin", "L4_air_drag"]
    labs_c = ["L0 Const\n(48q)", "L1 Soft\n(48q)", "L5 Hard\n(48q)", "L2 Thresh\n(48q)", "L4 Drag\n(48q)", "Non-Newt\n(192q)"]
    getC = lambda mn: [100 * d_ml["by_law"][l]["methods"][mn]["pass30"] for l in laws] + [100 * d_ml["non_newtonian_4_laws_192q"]["methods"][mn]["pass30"]]
    v_m0 = getC("M0_2Demo")
    v_m1 = getC("M1_LinearDrag")
    v_bk = getC("M1_Bank_ThreshDrag")
    v_or = getC("Oracle_Privileged")
    xc = np.arange(len(labs_c)); wc = 0.20
    ax.bar(xc - 1.5*wc, v_m0, wc, label="M0 Constant 2-Demo (Blind)", color="#94a3b8")
    ax.bar(xc - 0.5*wc, v_m1, wc, label="M1 Linear+Drag (Blind)", color="#38bdf8")
    ax.bar(xc + 0.5*wc, v_bk, wc, label="M1 Bank Thresh+Drag (Blind)", color="#6366f1")
    ax.bar(xc + 1.5*wc, v_or, wc, label="Oracle Privileged (True Law)", color="#10b981")
    for i in range(len(labs_c)):
        ax.text(i + 1.5*wc, v_or[i] + 1.5, f"{v_or[i]:.0f}%", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#047857")
    ax.set_xticks(xc); ax.set_xticklabels(labs_c, fontsize=7.8)
    ax.set_ylim(0, 108); ax.set_ylabel("Within 30 mm while visible (%)")
    nn = d_ml["non_newtonian_4_laws_192q"]
    ax.set_title(
        f"C. Pass 18C Fresh 12-Layout Paired Family-Blind Panel (N=240)\n"
        f"Oracle vs Bank (Non-Newt): {nn['headroom_Oracle_vs_Bank_pp']:+.1f}pp [{nn['ci95_headroom_Oracle_vs_Bank_pp'][0]:+.1f},{nn['ci95_headroom_Oracle_vs_Bank_pp'][1]:+.1f}] (12-layout CI)",
        fontsize=8.9, fontweight="bold",
    )
    ax.legend(fontsize=7.1, loc="upper left"); ax.grid(axis="y", alpha=0.25)

    # Panel D: Same-Range Threshold Identifiability (L0 vs L2 matched at low Demo 1)
    ax = axes[1, 1]
    sr = d_ml["partC_same_range_threshold_identifiability"]
    labs_d = ["Demo 1\nLow (22%)", "Neg Clip 2\nSame-Range", "Random\nClip 2", "Fast Impact\nClip 2 (92%)", "Unseen\nMoved Edit"]
    meds_d = [
        sr["median_divergence_mm"]["demo1_low_022"],
        sr["median_divergence_mm"]["neg_same_range_026"],
        sr["median_divergence_mm"]["random_clip2"],
        sr["median_divergence_mm"]["fast_impact_095"],
        sr["median_divergence_mm"]["unseen_moved_edit"],
    ]
    cnts_d = [
        sr["distinguishable_counts_ge_30mm"]["demo1_low_022"],
        sr["distinguishable_counts_ge_30mm"]["neg_same_range_026"],
        sr["distinguishable_counts_ge_30mm"]["random_clip2"],
        sr["distinguishable_counts_ge_30mm"]["fast_impact_095"],
        sr["distinguishable_counts_ge_30mm"]["unseen_moved_edit_diverges_ge_30mm"],
    ]
    cols_d = ["#94a3b8", "#cbd5e1", "#f59e0b", "#10b981", "#6366f1"]
    xd = np.arange(len(labs_d))
    bars = ax.bar(xd, meds_d, width=0.52, color=cols_d)
    for b_, v, c in zip(bars, meds_d, cnts_d):
        ax.text(b_.get_x() + b_.get_width() / 2, v + 5, f"{v:.0f}mm\n({c}/{sr['n_layouts']})", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax.axhline(30.0, ls="--", color="#334155", lw=1.0, label="30 mm distinguishability threshold")
    ax.set_xticks(xd); ax.set_xticklabels(labs_d, fontsize=7.8)
    ax.set_ylim(0, max(80, max(meds_d) * 1.28)); ax.set_ylabel("Median Twin Divergence L0 vs L2 (mm)")
    ax.set_title(
        f"D. Same-Range Threshold Identifiability (L0 vs L2, {sr['n_layouts']} Fresh Layouts)\n"
        f"Unidentifiable despite fast Clip 2: {sr['distinguishable_counts_ge_30mm']['genuinely_unidentifiable_despite_fast_clip2']}/{sr['n_layouts']} layouts",
        fontsize=9.0, fontweight="bold",
    )
    ax.legend(fontsize=7.5, loc="upper left"); ax.grid(axis="y", alpha=0.25)

    fig.suptitle("Afterimage Pass 18 — Strict Physical-Time API, Fail-Closed Uncertainty & Family-Blind ML Feasibility Panel", fontsize=11.5, fontweight="bold", y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_png = os.path.join(OUT, "fig12_pass18_repairs_uncertainty_feasibility.png")
    fig.savefig(out_png, dpi=160)
    print(f"Saved {out_png}", flush=True)


if __name__ == "__main__":
    main()
