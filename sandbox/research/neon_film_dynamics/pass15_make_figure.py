"""Generate Pass 14-15 4-panel summary figure (`outputs_v2/fig9_pass15_real_decoded_h264_physics.png`):
  Panel A: Real Decoded Frontal 1280x800 H.264 Video Across All 5 Physics Families (`N=80` queries!)
  Panel B: Real Decoded Severe-Oblique (±15°/±10°/±5°) H.264 Video — Pass 14A vs Pass 15B (`y=0` Edge Sweep)
  Panel C: Upgraded Stage-B Identical-Demo-1 Twins (`pass14_stage_b_twins_p13.json`, `cos=0.968`, 2x per-surf vs global)
  Panel D: Fast 2-Draw vs 4-Draw vs 6-Draw `evaluateTapSensitivity` Latency-Accuracy Pareto (`rep_86500`, `N=96`)
"""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs_v2")


def main():
    d_fr = json.load(open(os.path.join(OUT, "pass15_decoded_frontal_nonnewtonian.json")))
    d_ob14 = json.load(open(os.path.join(OUT, "pass14_decoded_oblique_nonnewtonian.json")))
    d_ob15 = json.load(open(os.path.join(OUT, "pass15_decoded_oblique_parallax_fix_nonnewtonian.json")))
    d_tw = json.load(open(os.path.join(OUT, "pass14_stage_b_twins_p13.json")))
    d_nd = json.load(open(os.path.join(OUT, "pass14_tap_sensitivity_fast_ablation.json")))

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10.2), dpi=160)
    fig.patch.set_facecolor("#ffffff")

    # Panel A: Real Decoded Frontal 1280x800 H.264 Video (All 5 Physics Families)
    ax = axes[0, 0]
    laws = ["L0_constant", "L1_softening", "L5_hardening", "L2_threshold_spin", "L4_air_drag"]
    labs_a = ["L0 Const\n(16q)", "L1 Soft\n(16q)", "L5 Hard\n(16q)", "L2 Thresh\n(16q)", "L4 Drag\n(16q)", "Non-Newt\nAll (64q)"]
    get_m = lambda src, k, mn: 100 * src[k]["methods"][mn]["pass30"]
    v_sh = [get_m(d_fr["by_law"], l, "Shipping_learnFilm_Strict_2Film") for l in laws] + [100 * d_fr["non_newtonian_only_4_families"]["methods"]["Shipping_learnFilm_Strict_2Film"]["pass30"]]
    v_m1 = [get_m(d_fr["by_law"], l, "P15_Visual_P0_M1") for l in laws] + [100 * d_fr["non_newtonian_only_4_families"]["methods"]["P15_Visual_P0_M1"]["pass30"]]
    v_or = [get_m(d_fr["by_law"], l, "P15_Visual_P0_Oracle") for l in laws] + [100 * d_fr["non_newtonian_only_4_families"]["methods"]["P15_Visual_P0_Oracle"]["pass30"]]
    xa = np.arange(len(labs_a)); wa = 0.25
    ax.bar(xa - wa, v_sh, wa, label="Shipping learnFilm + Verifier v3.2", color="#94a3b8")
    ax.bar(xa, v_m1, wa, label="P15 Training-Free M1 (+Drag on L4)", color="#0ea5e9")
    ax.bar(xa + wa, v_or, wa, label="P15 Stage-B Oracle (Decoded H.264!)", color="#10b981")
    for i in range(len(labs_a)):
        ax.text(i + wa, v_or[i] + 1.5, f"{v_or[i]:.0f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#047857")
    ax.set_xticks(xa); ax.set_xticklabels(labs_a, fontsize=8)
    ax.set_ylim(0, 82); ax.set_ylabel("Within 30 mm while visible (%)")
    nn = d_fr["non_newtonian_only_4_families"]
    ax.set_title(
        f"A. Real Decoded Frontal 1280×800 H.264 Video (40 MP4s, Zero GT)\n"
        f"Non-Newt Oracle: {100*nn['methods']['P15_Visual_P0_Oracle']['pass30']:.1f}% ({nn['methods']['P15_Visual_P0_Oracle']['median_peak_mm']}mm) | "
        f"Headroom: {nn['headroom_Oracle_vs_P15_M1_pp']:+.1f}pp [{nn['ci95_headroom_pp'][0]:+.1f},{nn['ci95_headroom_pp'][1]:+.1f}]",
        fontsize=9.0, fontweight="bold",
    )
    ax.legend(fontsize=7.5, loc="upper left"); ax.grid(axis="y", alpha=0.25)

    # Panel B: Real Decoded Severe-Oblique (±15°/±10°/±5°) H.264 Video — Median Peak Error (mm)
    ax = axes[0, 1]
    labs_b = ["All 5 Laws\n(80q)", "Non-Newt 4\n(64q)", "L1 Soft\n(16q)", "L5 Hard\n(16q)", "L2 Thresh\n(16q)", "L4 Drag\n(16q)"]
    def pk_of(d, key, mn):
        src = d[key] if key in d else d["by_law"][key]
        return src["methods"][mn]["median_peak_mm"] or 0.0
    keys_b = ["overall_all_5_families", "non_newtonian_only_4_families", "L1_softening", "L5_hardening", "L2_threshold_spin", "L4_air_drag"]
    pk_sh = [pk_of(d_ob14, k, "Shipping_Card_Strict_2Film") for k in keys_b]
    pk_14 = [pk_of(d_ob14, k, "P14_Visual_P0_Oracle") for k in keys_b]
    pk_15 = [pk_of(d_ob15, k, "P15_Visual_P0_Oracle") for k in keys_b]
    xb = np.arange(len(labs_b)); wb = 0.25
    ax.bar(xb - wb, pk_sh, wb, label="Shipping Card 2-Film", color="#94a3b8")
    ax.bar(xb, pk_14, wb, label="P14 Oblique Oracle (No Edge Sweep)", color="#f59e0b")
    ax.bar(xb + wb, pk_15, wb, label="P15 Oblique Oracle (+30ms y=0 Edge Sweep)", color="#2563eb")
    for i in range(len(labs_b)):
        ax.text(i + wb, pk_15[i] + 4, f"{pk_15[i]:.0f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#1d4ed8")
    ax.axhline(30.0, ls="--", color="#334155", lw=1.0, label="30 mm threshold")
    ax.set_xticks(xb); ax.set_xticklabels(labs_b, fontsize=8)
    ax.set_ylim(0, max(max(pk_sh), max(pk_14), max(pk_15)) * 1.22)
    ax.set_ylabel("Median Peak Error on y=0 (mm, lower is better)")
    p15_acc = 100 * d_ob15["overall_all_5_families"]["methods"]["P15_Visual_P0_Oracle"]["pass30"]
    p14_acc = 100 * d_ob14["overall_all_5_families"]["methods"]["P14_Visual_P0_Oracle"]["pass30"]
    ax.set_title(
        f"B. Real Decoded Severe-Oblique (±15°/±10°/±5°) H.264 Stress Test\n"
        f"30ms y=0 Edge Sweep (3D Plank-Depth Parallax Fix): Oracle {p14_acc:.1f}% → {p15_acc:.1f}%",
        fontsize=9.2, fontweight="bold",
    )
    ax.legend(fontsize=7.3, loc="upper left"); ax.grid(axis="y", alpha=0.25)

    # Panel C: Upgraded Pass 14B Stage-B Identical-Demo-1 Twins
    ax = axes[1, 0]
    st = d_tw["summary"]
    labs_c = ["M0 1-Demo", "P14 Global\nMatched", "P14 Per-Surf\nMatched", "P14 Per-Surf\nSwapped", "Posterior\nDist Clip 2"]
    vals_c = [
        100 * st["M0_1demo_pass30"],
        100 * st["P14_M1_global"]["matched_pass30"],
        100 * st["P14_M1_per_surface"]["matched_pass30"],
        100 * st["P14_M1_per_surface"]["swapped_pass30"],
        100 * st["posterior_dist_c2_pass30"],
    ]
    cols_c = ["#94a3b8", "#f59e0b", "#10b981", "#ef4444", "#2563eb"]
    xc = np.arange(len(labs_c))
    bars = ax.bar(xc, vals_c, width=0.52, color=cols_c)
    for b_, v in zip(bars, vals_c):
        ax.text(b_.get_x() + b_.get_width() / 2, v + 1.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(xc); ax.set_xticklabels(labs_c, fontsize=8.2)
    ax.set_ylim(0, 48); ax.set_ylabel("Within 30 mm while visible (%)")
    ent = st["posterior_mean_entropy"]
    ax.set_title(
        f"C. Pass 14B Stage-B Identical-Demo-1 Twins (Zero GT geom/h_idx)\n"
        f"Per-Surf cos={st['P14_M1_per_surface']['median_signed_cos']:.3f} (5/6 > 0.5) | Entropy: {ent['d1_only']}→{ent['neg_c2']}(neg)→{ent['dist_c2']}(dist)",
        fontsize=9.0, fontweight="bold",
    )
    ax.grid(axis="y", alpha=0.25)

    # Panel D: Fast nDraws = 2 vs 4 vs 6 Latency-Accuracy Tradeoff
    ax = axes[1, 1]
    nds = ["nDraws_2", "nDraws_4", "nDraws_6"]
    labs_d = ["nDraws = 2\n(v1.2.0 Default)", "nDraws = 4\n(Pass 11-12)", "nDraws = 6\n(Dense)"]
    lat_ms = [d_nd["by_nDraws"][k]["median_latency_ms"] for k in nds]
    ab_acc = [100 * d_nd["by_nDraws"][k]["abstain_accepted_acc"] for k in nds]
    s2_acc = [100 * d_nd["by_nDraws"][k]["selective_2x_retap_avg_pass30"] for k in nds]
    xd = np.arange(3)
    ax2 = ax.twinx()
    b1 = ax.bar(xd - 0.18, lat_ms, 0.34, color="#6366f1", alpha=0.85, label="Median Check Latency (ms)")
    l1 = ax2.plot(xd + 0.18, ab_acc, "o-", color="#10b981", lw=2.2, ms=7, label="Abstain Accepted Acc (%)")
    l2 = ax2.plot(xd + 0.18, s2_acc, "s--", color="#0ea5e9", lw=2.2, ms=7, label="Selective 2× Retap Avg (%)")
    for i, ms in enumerate(lat_ms):
        ax.text(i - 0.18, ms + 120, f"{ms:.0f} ms", ha="center", va="bottom", fontsize=8, fontweight="bold", color="#4338ca")
    for i in range(3):
        ax2.text(i + 0.18, ab_acc[i] + 1.5, f"{ab_acc[i]:.1f}%", ha="center", va="bottom", fontsize=8, fontweight="bold", color="#047857")
    ax.set_xticks(xd); ax.set_xticklabels(labs_d, fontsize=8.5)
    ax.set_ylim(0, 6500); ax.set_ylabel("Median Latency (ms)", color="#4338ca")
    ax2.set_ylim(50, 100); ax2.set_ylabel("Accuracy (%)", color="#047857")
    ax.set_title("D. Fast 2-Draw Tap-Sensitivity Ablation (rep_86500, N=96)\n-39.4% Latency (3,368 → 2,039 ms) with 0.0 pp Accuracy Loss!", fontsize=9.2, fontweight="bold")
    lines = [b1] + l1 + l2
    ax.legend(lines, [l.get_label() for l in lines], fontsize=7.5, loc="upper left")
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle("Afterimage Passes 14–15 — End-to-End Real Decoded H.264 Non-Newtonian Physics, Twins & Fast Closed-Loop UX", fontsize=11.6, fontweight="bold", y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_png = os.path.join(OUT, "fig9_pass15_real_decoded_h264_physics.png")
    fig.savefig(out_png, dpi=160)
    print(f"Saved {out_png}", flush=True)


if __name__ == "__main__":
    main()
