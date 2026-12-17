"""Generate 3 Clean, Minimalist Decision Figures for Afterimage Gate B1 (from archived evidence JSONs + sample RGB).

Produces under `docs/evidence/afterimage-wm-gate-b1/`:
  1. `fig_b1_1_task_and_accuracy.png`: Real held-out MuJoCo storyboard + 6-model & 2-baseline accuracy across 4 splits.
  2. `fig_b1_2_causal_interventions.png`: Causal memory erasure/swap, residual clear/swap, forced-mask & phase telemetry.
  3. `fig_b1_3_speed_vram_tradeoff.png`: End-to-end trained-pipeline RTX 3050 latency, VRAM & Pareto frontier.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

EVIDENCE_DIR = Path("docs/evidence/afterimage-wm-gate-b1")
DATA_DIR = Path("runs/gate-b1/data")

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.22,
    "grid.linestyle": "--",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

MODEL_ORDER = [
    ("dense_mem", "Dense + Mem\n(k=196)", "#1f3b73"),
    ("dense_nomem", "Dense\n(No Mem)", "#7c8ea6"),
    ("persistent_mem", "Afterimage\nPersist+Mem (k=32)", "#0e7c7b"),
    ("strict_mem", "Strict-Reset\n+ Mem (k=32)", "#2b9348"),
    ("active_only_mem", "Active-Only\n+ Mem (k=32)", "#e07a5f"),
    ("persistent_nomem", "Persist-Only\n(No Mem, k=32)", "#b56576"),
]


def make_fig1(summ: dict) -> None:
    fig = plt.figure(figsize=(12.6, 8.8), dpi=200)
    gs = fig.add_gridspec(2, 1, height_ratios=[1.05, 1.35], hspace=0.32)

    # Top panel: Real held-out MuJoCo storyboard strip
    ax_top = fig.add_subplot(gs[0])
    ax_top.axis("off")
    sample_p = DATA_DIR / "sample_heldout_rgb.npz"
    if sample_p.exists():
        npz = np.load(sample_p)
        b0, b1 = npz["pair0_b0"], npz["pair0_b1"]
        meta = json.loads(str(npz["pair0_meta"]))
        delay = int(meta["delay"])
        ts = [0, 1, 6, 6 + delay, len(b0) - 1]
        t_labels = ["t=0 (Shared Root)", "t=1 (Forked Push)", "t=6 (Silent Delay Start)", f"t={6+delay} (Silent Cut, 0px Diff)", f"t={len(b0)-1} (Same Shot & Reveal)"]
        sub_gs = gs[0].subgridspec(2, 5, wspace=0.04, hspace=0.08)
        for ri, (arr, rlbl) in enumerate([(b0, "Sibling A"), (b1, "Sibling B")]):
            for ci, t in enumerate(ts):
                ax = fig.add_subplot(sub_gs[ri, ci])
                ax.imshow(arr[t])
                ax.set_xticks([]); ax.set_yticks([])
                for sp in ax.spines.values():
                    sp.set_visible(True); sp.set_linewidth(0.8); sp.set_color("#cbd5e1")
                if ri == 0:
                    ax.set_title(t_labels[ci], fontsize=8.8, fontweight="bold", pad=4)
                if ci == 0:
                    ax.set_ylabel(rlbl, fontsize=9, fontweight="bold", rotation=90, labelpad=6)
        ax_top.set_title("A. Held-Out Counterfactual Pair (Bit-Exact Identical Silent Delay, 0 Visible Target Pixels)", fontsize=10.5, fontweight="bold", loc="left", pad=22)

    # Bottom panel: 6 models + 2 simple baselines across 4 held-out splits
    ax = fig.add_subplot(gs[1])
    splits = [
        ("test_t2_in_delay", "T2: Imagined Fork\n(In-Delay D=4,6,8)"),
        ("test_t2_long12", "T2: Long Delay\n(Unseen D=12)"),
        ("test_t2_heldout_action", "T2: Held-Out\nAction Family"),
        ("test_t1_matched_action", "T1: Observed Event\n(Matched Actions)"),
    ]
    entries = [
        ("dense_mem", "Dense+Mem", "#1f3b73", "model"),
        ("persistent_mem", "Persist+Mem (k=32)", "#0e7c7b", "model"),
        ("strict_mem", "Strict+Mem (k=32)", "#2b9348", "model"),
        ("active_only_mem", "ActiveOnly+Mem (k=32)", "#e07a5f", "model"),
        ("dense_nomem", "Dense No-Mem", "#7c8ea6", "model"),
        ("persistent_nomem", "Persist No-Mem", "#b56576", "model"),
        ("action_only_gru", "Action-Only GRU", "#9ca3af", "base"),
        ("last_seen_visual_tracker", "Last-Seen Tracker", "#d4a373", "base"),
    ]
    x = np.arange(len(splits))
    w = 0.095
    offs = (np.arange(len(entries)) - (len(entries) - 1) / 2.0) * w

    for idx, (key, lbl, col, kind) in enumerate(entries):
        vals, lo_e, hi_e, probes = [], [], [], []
        for sk, _ in splits:
            d = summ["models"][key]["splits"][sk] if kind == "model" else summ["simple_baselines"][key][sk]
            v = d["both_correct_pair_acc"] * 100.0
            ci = d["both_correct_pair_ci95"]
            vals.append(v)
            lo_e.append(max(0.0, v - ci[0] * 100.0))
            hi_e.append(max(0.0, ci[1] * 100.0 - v))
            probes.append(d.get("frozen_probe_pair_both", None))
        bars = ax.bar(x + offs[idx], vals, width=w * 0.90, color=col, label=lbl, edgecolor="white", linewidth=0.5, zorder=3)
        ax.errorbar(x + offs[idx], vals, yerr=[lo_e, hi_e], fmt="none", ecolor="#1e293b", elinewidth=0.9, capsize=2.0, zorder=4)
        # Mark independent Frozen DINOv2 Visual Probe as white diamond on neural models
        for si, pv in enumerate(probes):
            if pv is not None:
                ax.scatter(x[si] + offs[idx], pv * 100.0, marker="D", s=16, facecolor="white", edgecolor="#0f172a", linewidth=0.8, zorder=5)

    ax.scatter([], [], marker="D", s=22, facecolor="white", edgecolor="#0f172a", linewidth=0.9, label="Frozen DINOv2 Visual Probe")
    ax.set_xticks(x)
    ax.set_xticklabels([s[1] for s in splits], fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Both-Correct Pair Accuracy (%)", fontsize=10, fontweight="bold")
    ax.set_ylim(-2, 114)
    ax.set_title("B. 100% Autoregressive Held-Out Pair Accuracy (95% Scene-Clustered Bootstrap CIs)", fontsize=10.5, fontweight="bold", loc="left", pad=8)
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.20), frameon=False, fontsize=8.8)

    fig.subplots_adjust(left=0.06, right=0.98, top=0.94, bottom=0.18)
    fig.savefig(EVIDENCE_DIR / "fig_b1_1_task_and_accuracy.png", dpi=200)
    plt.close(fig)


def make_fig2(summ: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.1), dpi=200, gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Left: Causal interventions on Primary T2 (Imagined Fork)
    mem_models = [
        ("dense_mem", "Dense+Mem\n(k=196)"),
        ("persistent_mem", "Persist+Mem\n(k=32)"),
        ("strict_mem", "Strict+Mem\n(k=32)"),
        ("active_only_mem", "ActiveOnly+Mem\n(k=32)"),
    ]
    conds = [
        ("Normal (Correct)", "#0e7c7b"),
        ("Erase Mem (M=0)", "#d62828"),
        ("Swap Mem (Donor)", "#f77f00"),
        ("Clear Delta (d=0)", "#457b9d"),
        ("Swap Delta (Donor)", "#9b5de5"),
        ("Force-Mask Arch", "#2a9d8f"),
    ]
    x = np.arange(len(mem_models))
    w = 0.13
    offs = (np.arange(len(conds)) - (len(conds) - 1) / 2.0) * w

    for ci, (clbl, col) in enumerate(conds):
        vals = []
        for mk, _ in mem_models:
            m = summ["models"][mk]
            ivs = m["interventions_t2"]
            if ci == 0:
                v = m["splits"]["test_t2_in_delay"]["both_correct_pair_acc"] * 100.0
            elif ci == 1:
                v = ivs["erase_mem"]["vs_original"]["both_correct_pair_acc"] * 100.0
            elif ci == 2:
                v = ivs["swap_mem"]["vs_donor"]["both_correct_pair_acc"] * 100.0
            elif ci == 3:
                v = ivs["clear_delta"]["vs_original"]["both_correct_pair_acc"] * 100.0 if "clear_delta" in ivs else np.nan
            elif ci == 4:
                v = ivs["swap_delta"]["vs_donor"]["both_correct_pair_acc"] * 100.0 if "swap_delta" in ivs else np.nan
            else:
                v = ivs["force_mask_arch"]["vs_original"]["both_correct_pair_acc"] * 100.0 if "force_mask_arch" in ivs else np.nan
            vals.append(v)
        valid = [(x[i] + offs[ci], vals[i]) for i in range(len(vals)) if not np.isnan(vals[i])]
        if valid:
            xs_v, ys_v = zip(*valid)
            bars = ax1.bar(xs_v, ys_v, width=w * 0.90, color=col, label=clbl, edgecolor="white", linewidth=0.5, zorder=3)
            for bx, by in zip(xs_v, ys_v):
                ax1.text(bx, by + 2.0, f"{by:.0f}", ha="center", va="bottom", fontsize=7.0, color="#1e293b")

    ax1.set_xticks(x)
    ax1.set_xticklabels([m[1] for m in mem_models], fontsize=9, fontweight="bold")
    ax1.set_ylabel("Pair-Both Accuracy / Donor-Aligned Rate (%)", fontsize=9.5, fontweight="bold")
    ax1.set_ylim(0, 114)
    ax1.set_title("A. Causal Interventions at Silent Cut on Primary T2 (Imagined Fork)", fontsize=10.2, fontweight="bold", loc="left", pad=8)
    ax1.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.17), frameon=False, fontsize=8.0)

    # Right: Causal Memory Interventions on T1 (Observed Matched-Action)
    conds_t1 = [
        ("Normal (Correct)", "#0e7c7b"),
        ("Erase Mem (M=0)", "#d62828"),
        ("Swap Mem (Donor)", "#f77f00"),
    ]
    w1 = 0.24
    offs1 = (np.arange(len(conds_t1)) - 1.0) * w1
    for ci, (clbl, col) in enumerate(conds_t1):
        vals = []
        for mk, _ in mem_models:
            m = summ["models"][mk]
            if ci == 0:
                v = m["splits"]["test_t1_matched_action"]["both_correct_pair_acc"] * 100.0
            elif ci == 1:
                v = m["interventions_t1"]["erase_mem"]["vs_original"]["both_correct_pair_acc"] * 100.0
            else:
                v = m["interventions_t1"]["swap_mem"]["vs_donor"]["both_correct_pair_acc"] * 100.0
            vals.append(v)
        bars = ax2.bar(x + offs1[ci], vals, width=w1 * 0.90, color=col, label=clbl, edgecolor="white", linewidth=0.5, zorder=3)
        for bx, by in zip(x + offs1[ci], vals):
            ax2.text(bx, by + 2.0, f"{by:.0f}", ha="center", va="bottom", fontsize=7.8, color="#1e293b")

    ax2.set_xticks(x)
    ax2.set_xticklabels([m[1] for m in mem_models], fontsize=9, fontweight="bold")
    ax2.set_ylabel("Pair-Both / Donor-Aligned Rate (%)", fontsize=9.5, fontweight="bold")
    ax2.set_ylim(0, 114)
    ax2.set_title("B. Causal Memory Swap & Erasure on T1 (Matched Actions)", fontsize=10.2, fontweight="bold", loc="left", pad=8)
    ax2.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.17), frameon=False, fontsize=8.0)

    fig.tight_layout(rect=[0, 0.12, 1, 1])
    fig.savefig(EVIDENCE_DIR / "fig_b1_2_causal_interventions.png", dpi=200)
    plt.close(fig)


def make_fig3(summ: dict) -> None:
    bench = summ.get("cuda_benchmark", {}).get("models", {})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8), dpi=200)

    batches = [16, 64, 128, 256]
    for mk, lbl, col in MODEL_ORDER:
        if mk not in bench:
            continue
        xs, ys = [], []
        for b in batches:
            rec = bench[mk].get(f"B={b}", {})
            if not rec.get("oom") and "p50_ms" in rec:
                xs.append(b); ys.append(rec["p50_ms"])
        ls = "--" if "nomem" in mk else "-"
        mk_s = "s" if "nomem" in mk else "o"
        ax1.plot(xs, ys, marker=mk_s, linestyle=ls, linewidth=2.0, markersize=5.5, color=col, label=lbl.replace("\n", " "))
    ax1.set_xticks(batches)
    ax1.set_xlabel("Parallel Imagined Futures (B, Horizon H=19)", fontsize=9.5, fontweight="bold")
    ax1.set_ylabel("End-to-End p50 Latency (ms, RTX 3050)", fontsize=9.5, fontweight="bold")
    ax1.set_title("A. Trained Pipeline End-to-End GPU Latency", fontsize=10.2, fontweight="bold", loc="left", pad=8)
    ax1.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.9, fontsize=7.8)

    # Right: Accuracy vs Speed & VRAM Pareto (at B=256) with explicit non-overlapping callouts
    callout = {
        "dense_mem": (-18, -32, "right"),
        "dense_nomem": (16, 16, "left"),
        "persistent_mem": (22, -2, "left"),
        "strict_mem": (58, -14, "left"),
        "active_only_mem": (22, 26, "left"),
        "persistent_nomem": (14, -56, "left"),
    }
    for mk, lbl, col in MODEL_ORDER:
        if mk not in bench:
            continue
        rec256 = bench[mk].get("B=256", {})
        if rec256.get("oom"):
            continue
        lat = rec256["p50_ms"]
        vram = rec256["peak_vram_mib"]
        sp = summ["models"][mk]["splits"]
        avg_acc = 100.0 * np.mean([
            sp["test_t2_in_delay"]["both_correct_pair_acc"],
            sp["test_t2_long12"]["both_correct_pair_acc"],
            sp["test_t2_heldout_action"]["both_correct_pair_acc"],
            sp["test_t1_matched_action"]["both_correct_pair_acc"],
        ])
        ax2.scatter(lat, avg_acc, s=max(70, vram * 0.28), color=col, edgecolor="#0f172a", linewidth=1.0, alpha=0.90, zorder=4)
        short = lbl.replace("\n", " ")
        dx, dy, ha = callout[mk]
        ax2.annotate(
            f"{short}\n{lat:.0f} ms · {vram:.0f} MiB · {avg_acc:.1f}%",
            (lat, avg_acc),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.8,
            fontweight="bold",
            color=col,
            ha=ha,
            va="center",
            arrowprops={"arrowstyle": "-", "color": col, "lw": 0.9, "alpha": 0.7},
            zorder=5,
        )

    ax2.set_xlabel("B=256 End-to-End Latency (ms, lower is faster)", fontsize=9.5, fontweight="bold")
    ax2.set_ylabel("Mean 4-Split Pair-Both Accuracy (%)", fontsize=9.5, fontweight="bold")
    ax2.set_xlim(400, 2140)
    ax2.set_ylim(54, 106)
    ax2.set_title("B. Speed–Accuracy–VRAM Frontier (Bubble Size = Peak VRAM)", fontsize=10.2, fontweight="bold", loc="left", pad=8)

    fig.tight_layout()
    fig.savefig(EVIDENCE_DIR / "fig_b1_3_speed_vram_tradeoff.png", dpi=200)
    plt.close(fig)


def main() -> None:
    summ = json.loads((EVIDENCE_DIR / "gate_b1_full_summary.json").read_text(encoding="utf-8"))
    make_fig1(summ)
    make_fig2(summ)
    make_fig3(summ)
    print("[Gate B1 Figures] Generated all 3 figures under", EVIDENCE_DIR)


if __name__ == "__main__":
    main()
