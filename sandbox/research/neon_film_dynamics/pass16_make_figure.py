"""Generate Pass 16 2-panel summary figure (`outputs_v2/fig10_pass16_unwarped_frontal_and_browser_js.png`):
  Panel A: Pass 15 Card-Warped vs Pass 16 Unwarped Frontal Decoded H.264 Across All 5 Physics Families (N=80)
  Panel B: Pure-JS Browser M1+Drag vs Shipping learnFilm vs PyTorch M1 vs Stage-B Oracle (Accuracy + Fit Latency!)
"""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs_v2")


def main():
    d15 = json.load(open(os.path.join(OUT, "pass15_decoded_frontal_nonnewtonian.json")))
    d16 = json.load(open(os.path.join(OUT, "pass16_frontal_unwarped_and_js_fitter.json")))

    fig, axes = plt.subplots(1, 2, figsize=(14.4, 5.4), dpi=160)
    fig.patch.set_facecolor("#ffffff")

    laws = ["L0_constant", "L1_softening", "L5_hardening", "L2_threshold_spin", "L4_air_drag"]
    labs = ["L0 Const\n(16q)", "L1 Soft\n(16q)", "L5 Hard\n(16q)", "L2 Thresh\n(16q)", "L4 Drag\n(16q)", "All 5\n(80q)", "Non-Newt\n(64q)"]

    def get_acc(d, key, mn):
        src = d[key] if key in d else d["by_law"][key]
        return 100.0 * src["methods"][mn]["pass30"]

    keys = laws + ["overall_all_5_families", "non_newtonian_only_4_families"]

    # Panel A: Unwarped Frontal Mode Gain (Pass 15 Card-Warped vs Pass 16 Unwarped Frontal)
    ax = axes[0]
    or15 = [get_acc(d15, k, "P15_Visual_P0_Oracle") for k in keys]
    or16 = [get_acc(d16, k, "P16_PyTorch_Oracle") for k in keys]
    m115 = [get_acc(d15, k, "P15_Visual_P0_M1") for k in keys]
    m116 = [get_acc(d16, k, "P16_PyTorch_M1") for k in keys]
    x = np.arange(len(labs)); w = 0.20
    ax.bar(x - 1.5*w, m115, w, label="P15 M1 (Card-Warped)", color="#cbd5e1")
    ax.bar(x - 0.5*w, m116, w, label="P16 M1 (Unwarped Frontal)", color="#38bdf8")
    ax.bar(x + 0.5*w, or15, w, label="P15 Oracle (Card-Warped)", color="#fbbf24")
    ax.bar(x + 1.5*w, or16, w, label="P16 Oracle (Unwarped Frontal!)", color="#10b981")
    for i in range(len(labs)):
        ax.text(i + 1.5*w, or16[i] + 1.5, f"{or16[i]:.0f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#047857")
    ax.set_xticks(x); ax.set_xticklabels(labs, fontsize=8)
    ax.set_ylim(0, 106); ax.set_ylabel("Within 30 mm while visible (%)")
    ax.set_title(
        f"A. Unwarped Frontal Mode vs Card-Warped (40 Real Decoded H.264 MP4s)\n"
        f"All-5 Oracle: {or15[5]:.1f}% → {or16[5]:.1f}% | Non-Newt Headroom: {d16['non_newtonian_only_4_families']['headroom_Oracle_vs_PyTorch_M1_pp']:+.1f} pp",
        fontsize=9.2, fontweight="bold",
    )
    ax.legend(fontsize=7.5, loc="upper left"); ax.grid(axis="y", alpha=0.25)

    # Panel B: 4-Way Comparison Including 100% Pure-JS Browser-Loadable M1+Drag (~100 ms V8!)
    ax = axes[1]
    sh16 = [get_acc(d16, k, "Shipping_learnFilm_Strict_2Film") for k in keys]
    js16 = [get_acc(d16, k, "P16_BrowserJS_M1_Drag") for k in keys]
    ax.bar(x - 1.5*w, sh16, w, label="Shipping learnFilm + Verifier v3.2", color="#94a3b8")
    ax.bar(x - 0.5*w, js16, w, label=f"Pure-JS Browser M1+Drag ({d16['latency_ms']['BrowserJS_M1_Drag_median_ms']:.0f} ms!)", color="#0ea5e9")
    ax.bar(x + 0.5*w, m116, w, label=f"PyTorch M1 ({d16['latency_ms']['PyTorch_M1_median_ms']:.0f} ms)", color="#6366f1")
    ax.bar(x + 1.5*w, or16, w, label="Stage-B Oracle (Decoded H.264)", color="#10b981")
    for i in range(len(labs)):
        ax.text(i - 0.5*w, js16[i] + 1.5, f"{js16[i]:.0f}%", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#0369a1")
    ax.set_xticks(x); ax.set_xticklabels(labs, fontsize=8)
    ax.set_ylim(0, 106); ax.set_ylabel("Within 30 mm while visible (%)")
    js_ms = d16["latency_ms"]["BrowserJS_M1_Drag_median_ms"]
    py_ms = d16["latency_ms"]["PyTorch_M1_median_ms"]
    ax.set_title(
        f"B. Pure-JS Browser M1+Drag (11th ES Module) vs Shipping & PyTorch\n"
        f"V8 Median Fit: {js_ms:.0f} ms ({py_ms/max(1,js_ms):.0f}× faster than PyTorch!) | L4 Drag: {js16[4]:.1f}% vs Ship {sh16[4]:.1f}%",
        fontsize=9.2, fontweight="bold",
    )
    ax.legend(fontsize=7.5, loc="upper left"); ax.grid(axis="y", alpha=0.25)

    fig.suptitle("Afterimage Pass 16 — Dedicated Unwarped Frontal Mode & 100% Browser-JS Non-Newtonian M1+Drag Solver", fontsize=11.4, fontweight="bold", y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out_png = os.path.join(OUT, "fig10_pass16_unwarped_frontal_and_browser_js.png")
    fig.savefig(out_png, dpi=160)
    print(f"Saved {out_png}", flush=True)


if __name__ == "__main__":
    main()
