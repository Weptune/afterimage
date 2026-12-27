"""Generate Pass 17 3-panel summary figure (`outputs_v2/fig11_pass17_browser_js_v12_shaky_twins.png`):
  Panel A: Pass 17A Clean Unwarped Frontal H.264 — Shipping vs Pure-JS v1.1 vs Pure-JS v1.2 (dL0 + grip!)
  Panel B: Pass 17C Shaky+Blurry+Dropped+CRF-32 Non-Newtonian H.264 — Raw vs FFT+Shipping vs FFT+BrowserJS v1.2
  Panel C: Pass 17B Real Decoded H.264 Identical-Demo-1 Twins — Pure-JS Per-Surface vs Global vs Swapped + Entropy!
"""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs_v2")


def main():
    d17 = json.load(open(os.path.join(OUT, "pass17_browser_js_v12_and_shaky_h264.json")))
    dtw = json.load(open(os.path.join(OUT, "pass17_decoded_h264_twins.json")))

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=160)
    fig.patch.set_facecolor("#ffffff")

    laws = ["L0_constant", "L1_softening", "L5_hardening", "L2_threshold_spin", "L4_air_drag"]
    labs = ["L0\n(16q)", "L1\n(16q)", "L5\n(16q)", "L2\n(16q)", "L4\n(16q)", "All 5\n(80q)"]

    # Panel A: Clean Frontal — Shipping vs BrowserJS v1.1 vs BrowserJS v1.2
    ax = axes[0]
    p17a = d17["pass17A_clean_frontal"]
    getA = lambda mn: [100 * p17a["by_law"][l]["methods"][mn]["pass30"] for l in laws] + [100 * p17a["all_5_laws"]["methods"][mn]["pass30"]]
    v_sh = getA("Shipping_learnFilm")
    v_11 = getA("BrowserJS_v11")
    v_12 = getA("BrowserJS_v12")
    x = np.arange(len(labs)); w = 0.25
    ax.bar(x - w, v_sh, w, label="Shipping learnFilm", color="#94a3b8")
    ax.bar(x, v_11, w, label=f"BrowserJS v1.1 ({d17['latency_ms']['BrowserJS_v11_median_ms']:.0f}ms)", color="#7dd3fc")
    ax.bar(x + w, v_12, w, label=f"BrowserJS v1.2 +dL0+grip ({d17['latency_ms']['BrowserJS_v12_clean_median_ms']:.0f}ms)", color="#0284c7")
    for i in range(len(labs)):
        ax.text(i + w, v_12[i] + 1.5, f"{v_12[i]:.0f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#0369a1")
    ax.set_xticks(x); ax.set_xticklabels(labs, fontsize=8)
    ax.set_ylim(0, 82); ax.set_ylabel("Within 30 mm while visible (%)")
    ax.set_title(
        f"A. Clean Frontal Decoded H.264 (40 MP4s, N=80)\n"
        f"Pure-JS v1.2: {v_12[-1]:.1f}% vs v1.1 {v_11[-1]:.1f}% & Ship {v_sh[-1]:.1f}%",
        fontsize=9.2, fontweight="bold",
    )
    ax.legend(fontsize=7.3, loc="upper left"); ax.grid(axis="y", alpha=0.25)

    # Panel B: Shaky + Blurry + Frame Drops + CRF-32 Non-Newtonian H.264
    ax = axes[1]
    p17c = d17["pass17C_shaky_compressed_frontal"]
    getC = lambda mn: [100 * p17c["by_law"][l]["methods"][mn]["pass30"] for l in laws] + [100 * p17c["all_5_laws_vs_raw"]["methods"][mn]["pass30"]]
    s_raw = getC("Raw_Shipping")
    s_fft = getC("FFT_v11_Shipping")
    s_js = getC("FFT_v11_BrowserJS_v12")
    ax.bar(x - w, s_raw, w, label="Raw Unstabilized Shipping", color="#cbd5e1")
    ax.bar(x, s_fft, w, label="JS 2D FFT v1.1 + Shipping", color="#f59e0b")
    ax.bar(x + w, s_js, w, label="JS 2D FFT v1.1 + BrowserJS v1.2", color="#10b981")
    for i in range(len(labs)):
        ax.text(i + w, s_js[i] + 1.5, f"{s_js[i]:.0f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#047857")
    ax.set_xticks(x); ax.set_xticklabels(labs, fontsize=8)
    ax.set_ylim(0, 82); ax.set_ylabel("Within 30 mm while visible (%)")
    ax.set_title(
        f"B. Shaky+Blurry+CRF-32 Non-Newtonian H.264 (40 MP4s)\n"
        f"Full Browser-JS Stack: {s_raw[-1]:.1f}% → {s_js[-1]:.1f}% (vs FFT+Ship {s_fft[-1]:.1f}%)",
        fontsize=9.2, fontweight="bold",
    )
    ax.legend(fontsize=7.3, loc="upper left"); ax.grid(axis="y", alpha=0.25)

    # Panel C: Real Decoded H.264 Identical-Demo-1 Twins (24 MP4s, 100% Pure-JS!)
    ax = axes[2]
    st = dtw["summary"]
    labs_c = ["M0\n1-Demo", "JS Global\nMatched", "JS Per-Surf\nMatched", "JS Per-Surf\nSwapped", "Posterior\nMAP Dist"]
    vals_c = [
        100 * st["M0_1demo_pass30"],
        100 * st["BrowserJS_v12_global"]["matched_pass30"],
        100 * st["BrowserJS_v12_per_surface"]["matched_pass30"],
        100 * st["BrowserJS_v12_per_surface"]["swapped_pass30"],
        100 * st["posterior_map_dist_pass30"],
    ]
    cols_c = ["#94a3b8", "#f59e0b", "#10b981", "#ef4444", "#2563eb"]
    xc = np.arange(len(labs_c))
    bars = ax.bar(xc, vals_c, width=0.52, color=cols_c)
    for b_, v in zip(bars, vals_c):
        ax.text(b_.get_x() + b_.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax.set_xticks(xc); ax.set_xticklabels(labs_c, fontsize=7.8)
    ax.set_ylim(0, max(50, max(vals_c) + 14)); ax.set_ylabel("Within 30 mm while visible (%)")
    ent = st["posterior_mean_entropy"]
    ax.set_title(
        f"C. Real Decoded H.264 Identical-Demo-1 Twins (24 MP4s)\n"
        f"JS Per-Surf ({st['median_fit_ms_per_surface_js']}ms): cos={st['BrowserJS_v12_per_surface']['median_signed_cos']:.3f} | "
        f"H: {ent['d1_only']:.2f}→{ent['neg_c2']:.2f}→{ent['dist_c2']:.2f}",
        fontsize=8.9, fontweight="bold",
    )
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle("Afterimage Pass 17 — 100% Pure-JS Browser Stack on Clean, Shaky+CRF-32 & Identical-Demo-1 Twin H.264 Video", fontsize=11.4, fontweight="bold", y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out_png = os.path.join(OUT, "fig11_pass17_browser_js_v12_shaky_twins.png")
    fig.savefig(out_png, dpi=160)
    print(f"Saved {out_png}", flush=True)


if __name__ == "__main__":
    main()
