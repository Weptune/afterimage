"""Generate Figures 40 and 41 for the Delayed-Question Noisy RGB & Opaque Controls Ladder.

Runs on CPU with NumPy + Matplotlib only from archived docs/evidence/delayed-question-ladder/.
Matches the exact Afterimage visual system (NAVY, BLUE, RUST, TEAL, GREY; DejaVu Sans).
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch

DEST = Path("paper/figures")
EV = Path("docs/evidence/delayed-question-ladder")

NAVY, BLUE, RUST, TEAL, GREY = "#122D44", "#1763A0", "#A63F16", "#006D63", "#52667A"
AMBER = "#B86B00"
LIGHT_BG = "#F4F7FA"
GRID_COL = "#DCE4EC"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "pdf.fonttype": 42,
    "text.color": NAVY,
    "axes.labelcolor": NAVY,
    "xtick.color": NAVY,
    "ytick.color": NAVY,
})


def save(fig, name: str):
    fig.savefig(DEST / f"{name}.pdf", metadata={"CreationDate": None})
    fig.savefig(DEST / f"{name}.png", dpi=150)
    plt.close(fig)


def fig_dq_ladder_results():
    """Figure 40: Rungs 0-3 progression across visual shifts (Panel A) & opaque-control regimes (Panel B)."""
    d = json.loads((EV / "ladder_results.json").read_text(encoding="utf-8"))
    r0 = d["rung0_clean_exact"]["clean_4role_exact"]["2"]["equal_price"]
    r1 = d["rung1_noisy_rgb_known_map"]["shifts"]
    r2 = d["rung2_exact_opaque_map"]["equal_price_regimes"]
    r3 = d["rung3_noisy_rgb_opaque_map"]["shifts"]

    fig = plt.figure(figsize=(10.6, 4.45))

    # --- Panel A (Left): Visual-shift ladder on Rung 1 (known map) vs Rung 3 (opaque C=8), B=2 ---
    ax = fig.add_axes([0.070, 0.170, 0.435, 0.690])
    shifts = ["clean", "noise_stale", "jitter_illum", "combined_ood"]
    xlbl = ["Clean\nRGB", "Literal stale\n(σ=14)", "1-px jitter\n+ illum", "Unseen 4×4\noccluder"]
    xs = np.arange(len(shifts))

    # Plot Rung 1 (known map) and Rung 3 (opaque C=8) adaptive soft4 vs best fixed cal + Rung 3 hard
    y_r1_adp = [100.0 * r1[s]["by_budget"]["2"]["pu_soft4_cal"]["adaptive"]["delayed_norm"] for s in shifts]
    y_r1_fix = [100.0 * r1[s]["by_budget"]["2"]["pu_soft4_cal"]["best_fixed"]["delayed_norm"] for s in shifts]
    y_r3_s4  = [100.0 * r3[s]["regimes"]["sandbox_cal_c8"]["2"]["soft4"]["adaptive"]["delayed_norm"] for s in shifts]
    y_r3_fix = [100.0 * r3[s]["regimes"]["sandbox_cal_c8"]["2"]["soft4"]["best_fixed_cal"]["delayed_norm"] for s in shifts]
    y_r3_hd  = [100.0 * r3[s]["regimes"]["sandbox_cal_c8"]["2"]["hard"]["adaptive"]["delayed_norm"] for s in shifts]

    ax.axhline(100.0 * r0["adaptive"]["delayed_norm"], ls=":", lw=1.1, color=NAVY, alpha=0.55)
    ax.text(3.04, 100.0 * r0["adaptive"]["delayed_norm"] + 1.8, "Rung 0 clean exact (86.3%)",
            ha="right", fontsize=6.6, color=NAVY, alpha=0.75)

    ax.plot(xs, y_r1_adp, "-o", lw=2.0, ms=4.8, color=BLUE, label="Rung 1: Known map, adaptive (soft4)")
    ax.plot(xs, y_r1_fix, ":o", lw=1.3, ms=3.8, color=BLUE, alpha=0.65, label="Rung 1: Known map, best fixed (soft4)")
    ax.plot(xs, y_r3_s4,  "-D", lw=2.2, ms=5.0, color=TEAL, label="Rung 3: Opaque C=8, adaptive (soft4)")
    ax.plot(xs, y_r3_fix, "--s", lw=1.6, ms=4.2, color=GREY, label="Rung 3: Opaque C=8, best fixed (cal)")
    ax.plot(xs, y_r3_hd,  "--^", lw=1.7, ms=4.5, color=RUST, label="Rung 3: Opaque C=8, adaptive (hard)")

    ax.set_xticks(xs)
    ax.set_xticklabels(xlbl, fontsize=7.6)
    ax.set(ylim=(-2, 105), yticks=[0, 20, 40, 60, 80, 100],
           ylabel="Delayed-mixture normalized skill (%)")
    ax.set_title("A  Vision & opaque-control ladder (B=2, frozen cal)",
                 loc="left", weight="bold", fontsize=9.5, pad=10)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.22, color=GREY)
    ax.legend(loc="lower left", frameon=True, facecolor="white", edgecolor=GRID_COL, fontsize=6.5, framealpha=0.95)
    ax.tick_params(labelsize=8.0)

    # --- Panel B (Right): Mapping & calibration regimes on Rung 3 noise_stale (B=2, soft4) ---
    ax2 = fig.add_axes([0.620, 0.170, 0.355, 0.690])
    r3n = r3["noise_stale"]["regimes"]
    reg_specs = [
        ("Known map\n(C=0)",             "known_map",          NAVY),
        ("Sandbox cal\n(C=8, −0.40)",    "sandbox_cal_c8",     TEAL),
        ("Faulty-room cal\n(C=4, −0.20)","faulty_room_cal_c4", BLUE),
        ("Zero cal\n(C=0, unif. 24)",    "zero_cal",           AMBER),
        ("Remap after cal\n(deranged)",  "remap_after_cal",    RUST),
        ("Wrong map\n(frozen derang.)",  "wrong_map",          "#7A2812"),
    ]
    ys = np.arange(len(reg_specs))[::-1]
    adp_v = [100.0 * r3n[k]["2"]["soft4"]["adaptive"]["delayed_norm"] for _, k, _ in reg_specs]
    fix_v = [100.0 * r3n[k]["2"]["soft4"]["best_fixed_cal"]["delayed_norm"] for _, k, _ in reg_specs]
    q2_net = [r3n[k]["2"]["soft4"]["adaptive"]["q2_net"] for _, k, _ in reg_specs]

    h = 0.34
    ax2.axvline(0.0, lw=1.0, color=GREY, alpha=0.75)
    ax2.barh(ys + h / 2, adp_v, height=h, color=[c for _, _, c in reg_specs], alpha=0.92, label="Adaptive (soft4)")
    ax2.barh(ys - h / 2, fix_v, height=h, color=GRID_COL, edgecolor=GREY, lw=0.7, label="Best fixed (cal)")

    for y_i, av, qn in zip(ys, adp_v, q2_net):
        if av >= 0:
            ax2.text(av + 2.2, y_i + h / 2, f"{av:.1f}% (net {qn:.2f})",
                     va="center", ha="left", fontsize=6.8, color=NAVY, weight="bold")
        else:
            ax2.text(2.2, y_i + h / 2, f"{av:.1f}% (net {qn:.2f})",
                     va="center", ha="left", fontsize=6.8, color=RUST, weight="bold")

    ax2.set_yticks(ys)
    ax2.set_yticklabels([lbl for lbl, _, _ in reg_specs], fontsize=7.2)
    ax2.set(xlim=(-78, 166), xlabel="Delayed-mixture skill (%); (·): net Q2 after all fees")
    ax2.set_title("B  Rung 3 (noise_stale, B=2): mapping & cal price",
                  loc="left", weight="bold", fontsize=9.5, pad=10)
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.grid(axis="x", alpha=0.22, color=GREY)
    ax2.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=GRID_COL, fontsize=6.8)
    ax2.tick_params(labelsize=7.8)

    fig.text(0.070, 0.022,
             "Equal-price buttons (0.05 each; 0 price leakage). Rung 3 noise_stale B=2 sandbox C=8: +14.5 pp [+5.0, +23.5] vs fixed, +16.2 pp [+8.0, +24.1] vs replay.",
             fontsize=7.3, color=GREY)

    save(fig, "dq_ladder_results")


def fig_dq_ladder_frames():
    """Figure 41: Actual 36x36 simulator RGB traces — Rung 3 branching success & combined_ood failure."""
    d = json.loads((EV / "ladder_results.json").read_text(encoding="utf-8"))
    tr = d["rung3_noisy_rgb_opaque_map"]["matched_visual_traces"]
    art = np.load(EV / "matched_visual_traces.npz")

    fig = plt.figure(figsize=(10.6, 4.55))

    # --- Top row: Rung 3 noise_stale branching trace under held-out permutation ---
    fig.text(0.022, 0.945,
             "A  Rung 3 trace (noise_stale, σ=14, held-out map u0=Flash, u1=Cand0, u2=Cand1, u3=Excl): same step-1 board, opposite branch",
             weight="bold", fontsize=8.8, color=NAVY)

    top_panels = [
        (0.028, 0.565, art["trace_b_step1"], "1. Before u0 (Flash)", "Noisy 36×36\npost-cal map=50%", GREY),
        (0.205, 0.565, art["trace_a_moved"], "2A. After u0 (live)", "PU p=1.00 (bin 3)\n→ click u1 (Cand0)", TEAL),
        (0.382, 0.565, art["trace_a2_A"],    "3A. After u1 (still)", "Frozen state:\nQ2=Repair 0 ✓, Q3=Live ✓", TEAL),
        (0.610, 0.565, art["trace_a_still"], "2B. After u0 (dark)", "Same noise, p=0.35 (bin 0)\n→ flip to u3 (Excl)", BLUE),
        (0.788, 0.565, art["trace_a2_B"],    "3B. After u3 (still)", "Frozen state:\nQ2=Defer (0.70), p_alive=0.07", BLUE),
    ]
    for x0, y0, img, ttl, sub, col in top_panels:
        ax = fig.add_axes([x0, y0, 0.115, 0.270])
        ax.imshow(img, interpolation="nearest")
        ax.set_axis_off()
        ax.add_patch(Rectangle((-0.5, -0.5), 36, 36, lw=1.6, ec=col, fc="none"))
        fig.text(x0 + 0.0575, y0 + 0.282, ttl, ha="center", va="bottom", fontsize=7.4, weight="bold", color=col)
        fig.text(x0 + 0.0575, y0 - 0.015, sub, ha="center", va="top", fontsize=6.7, color=NAVY, linespacing=1.22)

    fig.text(0.172, 0.700, "→", ha="center", va="center", fontsize=14, color=TEAL)
    fig.text(0.350, 0.700, "→", ha="center", va="center", fontsize=14, color=TEAL)
    fig.text(0.558, 0.700, "vs.", ha="center", va="center", fontsize=9.5, weight="bold", color=GREY)
    fig.text(0.755, 0.700, "→", ha="center", va="center", fontsize=14, color=BLUE)

    # --- Bottom row: Concrete combined_ood 4x4 occluder failure & hard vs soft4 contrast ---
    fig.text(0.022, 0.425,
             "B  Held-out failure under unseen 4×4 occluder (combined_ood, literal stale camera): hard threshold misfires, soft 4-bin cushions",
             weight="bold", fontsize=8.8, color=RUST)

    bot_panels = [
        (0.028, 0.090, art["trace_fail_b"], "Before (stale, y=0)", "No physical motion\n(replayed + noise)", GREY),
        (0.205, 0.090, art["trace_fail_a"], "After (+4×4 patch)", "PU p=0.409 (occluder)\n> hard q96 (0.363)!", RUST),
    ]
    for x0, y0, img, ttl, sub, col in bot_panels:
        ax = fig.add_axes([x0, y0, 0.115, 0.265])
        ax.imshow(img, interpolation="nearest")
        ax.set_axis_off()
        ax.add_patch(Rectangle((-0.5, -0.5), 36, 36, lw=1.6, ec=col, fc="none"))
        fig.text(x0 + 0.0575, y0 + 0.277, ttl, ha="center", va="bottom", fontsize=7.4, weight="bold", color=col)
        fig.text(x0 + 0.0575, y0 - 0.015, sub, ha="center", va="top", fontsize=6.7, color=NAVY, linespacing=1.22)
    fig.text(0.172, 0.222, "→", ha="center", va="center", fontsize=14, color=RUST)

    # Right-bottom structured diagnostic summary box
    box = fig.add_axes([0.365, 0.065, 0.610, 0.315], facecolor="none")
    box.set(xlim=(0, 1), ylim=(0, 1))
    box.axis("off")
    box.add_patch(FancyBboxPatch((0.01, 0.03), 0.98, 0.94, boxstyle="round,pad=0.02,rounding_size=0.05",
                                 facecolor=LIGHT_BG, edgecolor=GRID_COL, lw=1.0))
    box.text(0.035, 0.88, "Why unseen occlusion breaks adaptive branching (frozen pooled_id channel):",
             fontsize=7.9, weight="bold", color=NAVY, va="top")
    box.text(0.035, 0.67,
             "• Hard binary (q96=0.363): occluder score p=0.409 fires a false positive (28% OOD FP vs 4% cal).\n"
             "  → Rung 3 combined_ood collapses to 4.6% skill (12.4% wrong repairs, Q3=86.3%).\n"
             "• Soft 4-bin ([0.354, 0.363, 0.90]): p=0.409 lands in weak bin 2 (<0.90), not confident bin 3.\n"
             "  → Recovers Rung 3 to 40.2% (1.3% wrong, Q3=94.7%), yet on Rung 1 adaptive (40.3%) still\n"
             "     loses to fixed (53.4%, −13.1 pp) because calibration shift misdirects step-1 branching.",
             fontsize=6.9, color=NAVY, va="top", linespacing=1.42)

    save(fig, "dq_ladder_frames")


if __name__ == "__main__":
    DEST.mkdir(parents=True, exist_ok=True)
    fig_dq_ladder_results()
    fig_dq_ladder_frames()
    print("Generated Figures 40 and 41 cleanly.")
