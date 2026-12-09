"""Generate minimalist figure and evidence README for dev25 natural own-history recurrence."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SUMMARY_PATH = Path("docs/evidence/natural-recurrence-20261209/summary.json")
OUT_DIR = SUMMARY_PATH.parent

C_INK = "#181b20"
C_MUTED = "#6b7280"
C_SPINE = "#d0d5dd"
C_GRID = "#eef0f4"
C_RED = "#c93b3b"
C_PURP = "#7d4e8d"
C_TEAL = "#1f8a7a"
C_BLUE = "#2563a8"
C_GREEN = "#36855b"
C_CYAN = "#2d92c4"

ORDER = [
    ("transformer-blind", "Ordinary Transformer", C_RED),
    ("transformer-tagged-redark", "Tagged + Redark", C_PURP),
    ("transformer-l0gate", "Native L0-Gate", C_TEAL),
    ("transformer-blind-l0_flush", "L0-Flush (inference)", C_CYAN),
    ("transformer-blind-kv_flush", "KV-Flush (inference)", C_BLUE),
    ("blind-gru", "Blind-GRU", C_GREEN),
]


def _style() -> None:
    plt.rcParams.update({
        "figure.facecolor": "#ffffff",
        "axes.facecolor": "#ffffff",
        "axes.edgecolor": C_SPINE,
        "axes.linewidth": 0.8,
        "axes.labelcolor": C_INK,
        "axes.titlecolor": C_INK,
        "axes.titlesize": 10.5,
        "axes.titleweight": "semibold",
        "xtick.color": C_MUTED,
        "ytick.color": C_INK,
        "xtick.labelsize": 8.6,
        "ytick.labelsize": 8.8,
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def make_figure(data: dict) -> None:
    _style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.5), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Panel A: Conditional vs Unconditional natural recurrence (h <= 8) across models
    ys = np.arange(len(ORDER))[::-1]
    cond = [data["models"][k]["pooled_totals"]["cond_recurrence_any_h8_pooled"] * 100 for k, _, _ in ORDER]
    uncond = [data["models"][k]["pooled_totals"]["uncond_recurrence_any_h8_pooled"] * 100 for k, _, _ in ORDER]
    h = 0.34
    for y, (key, lbl, col), cv, uv in zip(ys, ORDER, cond, uncond):
        pt = data["models"][key]["pooled_totals"]
        ax1.barh(y + h / 2, cv, height=h, color=col, alpha=0.88, label="Given corrected error" if y == ys[0] else None)
        ax1.barh(y - h / 2, uv, height=h, color=col, alpha=0.30, edgecolor=col, lw=1.0, label="Unconditional (all 2,500)" if y == ys[0] else None)
        ax1.text(cv + 0.8, y + h / 2, f"{cv:.1f}% ({pt['n_recurred_any_h8']}/{pt['n_corrected']})", va="center", ha="left", fontsize=7.9, color=C_INK)
        ax1.text(uv + 0.8, y - h / 2, f"{uv:.2f}% ({pt['n_recurred_any_h8']}/2500)", va="center", ha="left", fontsize=7.6, color=C_MUTED)

    ax1.set_yticks(ys)
    ax1.set_yticklabels([lbl for _, lbl, _ in ORDER])
    max_x = max(cond) * 1.42 if cond else 60
    ax1.set_xlim(0, max(55, max_x))
    ax1.set_xlabel("Natural own-history recurrence rate (%) within dark steps h = 1..8")
    ax1.set_title("A. Natural error recurrence funnel (own history, zero donor)", loc="left", pad=34)
    ax1.grid(axis="x", color=C_GRID, lw=0.7)
    from matplotlib.patches import Patch
    ax1.legend(
        handles=[
            Patch(facecolor="#475569", alpha=0.88, label="Conditional (recurred / corrected)"),
            Patch(facecolor="#475569", alpha=0.28, edgecolor="#475569", lw=1.0, label="Unconditional (recurred / 2,500)"),
        ],
        frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.005), ncol=2, fontsize=8.0, handletextpad=0.35, columnspacing=0.9,
    )

    # Panel B: First-return step cumulative curve (h=1..12, % of corrected errors) for 4 core models
    hs = np.arange(1, 13)
    core = [
        ("transformer-blind", "Ordinary Transformer", C_RED, "-"),
        ("transformer-tagged-redark", "Tagged + Redark", C_PURP, "--"),
        ("transformer-l0gate", "Native L0-Gate", C_TEAL, "-"),
        ("blind-gru", "Blind-GRU", C_GREEN, ":"),
    ]
    for key, lbl, col, ls in core:
        pt = data["models"][key]["pooled_totals"]
        nc = max(1, pt["n_corrected"])
        hist = [pt["first_return_step_hist"][str(step)] for step in hs]
        cum = np.cumsum(hist) / nc * 100.0
        ax2.plot(hs, cum, color=col, ls=ls, lw=2.2, marker="o", ms=3.8, label=lbl)
        ax2.text(12.25, cum[-1], f"{cum[-1]:.1f}%", va="center", ha="left", fontsize=8.0, color=col, fontweight="semibold")

    ax2.axvline(8, color=C_SPINE, ls="--", lw=1.0)
    ax2.text(8.15, 2.0, "primary h=8", fontsize=7.6, color=C_MUTED, va="bottom")
    ax2.set_xticks([1, 2, 4, 6, 8, 10, 12])
    ax2.set_xlim(0.7, 13.8)
    ax2.set_ylim(0, max(50, max(cond) * 1.25))
    ax2.set_xlabel("Dark step h after real sensory correction")
    ax2.set_ylabel("Cumulative natural recurrence (% of corrected)")
    ax2.set_title("B. Timing of first natural error return", loc="left", pad=34)
    ax2.grid(color=C_GRID, lw=0.7)
    ax2.legend(frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=2, fontsize=7.9, handletextpad=0.35, columnspacing=0.9)

    fig.tight_layout(w_pad=2.4)
    for ext in ("png", "svg"):
        fig.savefig(OUT_DIR / f"natural_recurrence.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)


def write_readme(data: dict) -> None:
    lines = [
        "# Natural Own-History Error Recurrence Funnel (`dev25_natural_recurrence`)",
        "",
        "Pure own-history evaluation (zero donor swap, zero synthetic state edit) on `500` fresh unique worlds",
        "per seed (`1993000..1993499`, `2,500` model-world trials per 5-seed family).",
        "",
        "Each model observes `4` steps, drifts blind for `12` steps, receives its own real frame (`R = 1`), and",
        "then loses vision again for stationary dark rollout (`h = 1..12`) and closed-loop executed navigation (`T_exec = 20`).",
        "",
        "![Natural recurrence funnel](natural_recurrence.png)",
        "",
        "## Full Pooled Funnel (5 seeds × 500 worlds = 2,500 trials per family)",
        "",
        "| Model / Policy | Tested | Initial error | Corrected at `r0` | Recurred (`h<=8`) | Cond. rec (`h<=8`) | Uncond. rec (`h<=8`) | Recurred (`h<=12`) | Action flipped | Recurred + exec fail |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, label, _ in ORDER:
        pt = data["models"][key]["pooled_totals"]
        lines.append(
            f"| {label} | {pt['n_tested']} | {pt['n_initial_error']} ({pt['initial_error_rate']*100:.1f}%) "
            f"| {pt['n_corrected']} ({pt['correction_rate_given_error']*100:.1f}%) "
            f"| {pt['n_recurred_any_h8']} | {pt['cond_recurrence_any_h8_pooled']*100:.1f}% "
            f"| {pt['uncond_recurrence_any_h8_pooled']*100:.2f}% "
            f"| {pt['n_recurred_any_h12']} ({pt['cond_recurrence_any_h12_pooled']*100:.1f}%) "
            f"| {pt['n_action_flipped']} ({pt['uncond_action_flipped_pooled']*100:.2f}%) "
            f"| {pt['n_recurred_and_exec_fail']} ({pt['uncond_recurred_and_exec_fail_pooled']*100:.2f}%) |"
        )

    lines += [
        "",
        "## Secondary Readouts & Unconditional All-Worlds Quality (5-seed means)",
        "",
        "| Model / Policy | Pixel cond. rec (`h<=8`) | Pixel uncond. rec (`h<=8`) | All-worlds dark err `h=4` | All-worlds exec collision | All-worlds exec net success |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for key, label, _ in ORDER:
        pm = data["models"][key]["per_seed_means"]
        lines.append(
            f"| {label} | {pm['pixel_cond_recurrence_h8']*100:.1f}% | {pm['pixel_uncond_recurrence_h8']*100:.2f}% "
            f"| {pm['all_dark_err_h4']*100:.1f}% | {pm['all_exec_collision_rate']*100:.1f}% | {pm['all_exec_net_success']*100:.1f}% |"
        )

    lines += [
        "",
        "## Paired Common-World Comparisons (`B minus A`, 5 seeds × 500 identical worlds)",
        "",
        "| Comparison (`B - A`) | Δ Uncond. rec `h<=8` (negCI / posCI) | Common corrected `n` | Common-corr rec `A -> B` (negCI) | Δ All-worlds dark err `h=4` | Δ All-worlds exec net success |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, pc in data.get("paired_comparisons", {}).items():
        lines.append(
            f"| `{pc['b']}` − `{pc['a']}` "
            f"| {pc['all_delta_uncond_rec_h8_mean']*100:+.2f} pp ({pc['all_delta_uncond_rec_h8_neg_ci']}/5, {pc['all_delta_uncond_rec_h8_pos_ci']}/5) "
            f"| {pc['n_both_corrected_total']} "
            f"| {pc['both_corrected_a_rec_h8_mean']*100:.1f}% -> {pc['both_corrected_b_rec_h8_mean']*100:.1f}% ({pc['both_corrected_delta_rec_h8_neg_ci']}/5) "
            f"| {pc['all_delta_dark_err_h4_mean']*100:+.2f} pp "
            f"| {pc['all_delta_exec_net_success_mean']*100:+.2f} pp |"
        )

    lines += [
        "",
        "## Reproduction",
        "",
        "```powershell",
        "$env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'",
        "& .\\.venv-cpu\\Scripts\\python.exe -m scripts.natural_recurrence_assay --aggregate-pairs",
        "& .\\.venv-cpu\\Scripts\\python.exe -m scripts.report_natural_recurrence",
        "```",
        "",
    ]
    (OUT_DIR / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    data = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    make_figure(data)
    write_readme(data)
    print(f"Wrote {OUT_DIR / 'natural_recurrence.png'} and {OUT_DIR / 'README.md'}")


if __name__ == "__main__":
    main()
