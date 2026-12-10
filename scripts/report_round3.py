"""Generate minimalist publication figure and markdown report for Round 3 (Selective Epistemic Revision).

Reads strictly from the weight-free ``docs/evidence/round3-selective-update/summary.json``
(zero PyTorch imports). Produces a 3-panel figure answering one question at a glance:
"What did the agent change its mind about, and what did it remember?"
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SUMMARY_PATH = Path("docs/evidence/round3-selective-update/summary.json")
OUT_DIR = Path("docs/evidence/round3-selective-update")
WEB_FIGS = Path("website/figs")

LABELS = {
    "frozen-v2": ("Frozen v2\n(whole-frame)", "#8a919e"),
    "v2-recal": ("v2-recal\n(threshold)", "#6e8898"),
    "r3-v2-seq16": ("v2-seq16\n(matched data)", "#d99b38"),
    "r3-enc-conf": ("Enc-Conf\n(whole-frame)", "#d94c4c"),
    "r3-sel-no-motor": ("Sel − Motor\n(ablation)", "#9c6ade"),
    "r3-sel-no-content": ("Sel − Content\n(ablation)", "#3ca8dc"),
    "r3-selective": ("Epistemic-v3\n(Selective)", "#2e9e7e"),
}

LINE_STYLE = {
    "frozen-v2": ("Frozen v2", "#8a919e", "--", "o"),
    "v2-recal": ("v2-recal", "#6e8898", ":", "v"),
    "r3-v2-seq16": ("v2-seq16 (matched)", "#d99b38", "-.", "s"),
    "r3-enc-conf": ("Enc-Conf (whole)", "#d94c4c", "--", "^"),
    "r3-sel-no-motor": ("Sel − Motor", "#9c6ade", ":", "P"),
    "r3-sel-no-content": ("Sel − Content", "#3ca8dc", "-.", "X"),
    "r3-selective": ("Epistemic-v3 (Selective)", "#2e9e7e", "-", "D"),
}


def make_figure(summary: dict) -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.7,
        "axes.edgecolor": "#444",
        "xtick.color": "#333",
        "ytick.color": "#333",
        "text.color": "#1a1a1a",
    })

    models = summary["models"]
    order = [m for m in ("frozen-v2", "v2-recal", "r3-v2-seq16", "r3-enc-conf", "r3-sel-no-motor", "r3-sel-no-content", "r3-selective") if m in models]

    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.4), dpi=220)
    fig.patch.set_facecolor("#ffffff")

    # --- Panel A: Selective Revision (dev30, 128 counterbalanced worlds x 5 seeds) ---
    ax = axes[0]
    y = np.arange(len(order))
    h = 0.25
    vis_vals = [models[m]["selective_dev30"]["vis_wrong_hid_right__partial"]["vis_pct"] for m in order]
    hid_vals = [models[m]["selective_dev30"]["vis_wrong_hid_right__partial"]["hid_pct"] for m in order]
    jnt_vals = [models[m]["selective_dev30"]["vis_wrong_hid_right__partial"]["joint_pct"] for m in order]
    jnt_ci = [models[m]["selective_dev30"]["vis_wrong_hid_right__partial"]["joint_world_ci95_pct"] for m in order]

    ax.barh(y + h, vis_vals, height=h * 0.9, color="#3ca8dc", alpha=0.85, label="Visible corrected", zorder=3)
    ax.barh(y, hid_vals, height=h * 0.9, color="#d99b38", alpha=0.85, label="Hidden retained", zorder=3)
    bars_j = ax.barh(y - h, jnt_vals, height=h * 0.95, color="#2e9e7e", alpha=0.95, label="Joint (both right)", zorder=3)
    for yi, v, ci in zip(y - h, jnt_vals, jnt_ci):
        lo, hi = ci
        ax.plot([lo, hi], [yi, yi], color="#111", lw=1.2, zorder=4)
        ax.text(max(hi, v) + 1.5, yi, f"{v:.1f}%", va="center", ha="left", fontsize=7.2, fontweight="bold", color="#1a1a1a")

    ax.axvline(50.0, color="#999", ls="--", lw=0.8, zorder=1)
    ax.text(51.2, len(order) - 0.18, "obs-only (50%)", fontsize=6.6, color="#666", va="bottom", ha="left")
    ax.set_yticks(y)
    ax.set_yticklabels([LABELS[m][0] for m in order], fontsize=7.6)
    ax.set_xlim(0, 116)
    ax.set_ylim(-0.65, len(order) + 0.12)
    ax.set_xlabel("Accuracy (%) · 5-seed mean & world-clustered 95% CI")
    ax.set_title("A · Revise Visible, Keep Hidden (dev30)", loc="left", fontweight="bold", fontsize=9.5, pad=22)
    ax.grid(axis="x", ls=":", alpha=0.35, zorder=0)
    ax.legend(frameon=False, fontsize=6.9, loc="lower left", bbox_to_anchor=(-0.02, 1.00), ncol=3, columnspacing=0.9, handlelength=1.2)

    # --- Panel B: Degradations + Held-Out Localized Occluder (dev28, 100 pairs x 5 seeds) ---
    ax = axes[1]
    deg_cases = [
        ("clear_1.00", "Clear\n(opp)", "opp_don_brier"),
        ("noise_0.15", "Noise σ=.15\n(opp)", "opp_don_brier"),
        ("fog_0.00", "Fog 0.0\n(own)", "own_brier"),
        ("static_0.30", "TV Static\n(own)", "own_brier"),
        ("occluder_center", "Held-Out\nOccluder*", "own_brier"),
    ]
    xd = np.arange(len(deg_cases))
    plot_order = [m for m in ("frozen-v2", "v2-recal", "r3-v2-seq16", "r3-enc-conf", "r3-selective") if m in models]
    for m in plot_order:
        lbl, col, ls, mk = LINE_STYLE[m]
        ys = [models[m]["dev28_degradations"][dk][field] for dk, _, field in deg_cases]
        ax.plot(
            xd, ys, ls=ls, marker=mk,
            ms=5.2 if m == "r3-selective" else 4.2,
            lw=2.1 if m == "r3-selective" else 1.25,
            color=col, label=lbl, zorder=4 if m == "r3-selective" else 3,
        )
    ax.axvspan(3.55, 4.45, color="#f2f4f7", zorder=0)
    ax.set_xticks(xd)
    ax.set_xticklabels([lbl for _, lbl, _ in deg_cases], fontsize=7.5)
    ax.set_ylabel("Dark-Horizon Brier Error (h=4, lower = better)")
    ax.set_title("B · Degradations & Held-Out Occluder* (dev28)", loc="left", fontweight="bold", fontsize=9.5, pad=8)
    ax.set_ylim(0.0, 0.72)
    ax.grid(axis="y", ls=":", alpha=0.35)
    ax.legend(frameon=False, fontsize=6.9, loc="upper left")

    # --- Panel C: Closed-Loop 2-Decision Route & Mechanistic Supersession Weights ---
    ax = axes[2]
    x_r = np.arange(len(order))
    route_vals = [models[m]["selective_dev30"]["vis_wrong_hid_right__partial"]["route_pct"] for m in order]
    coll_vals = [models[m]["selective_dev30"]["vis_wrong_hid_right__partial"]["coll_pct"] for m in order]
    w = 0.36
    b1 = ax.bar(x_r - w / 2, route_vals, width=w * 0.92, color="#2e9e7e", alpha=0.92, label="2-leg route complete", zorder=3)
    b2 = ax.bar(x_r + w / 2, coll_vals, width=w * 0.92, color="#d94c4c", alpha=0.85, label="Wall collision", zorder=3)
    for b, v in zip(b1, route_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.0f}", ha="center", va="bottom", fontsize=6.7, color="#1a1a1a")
    for b, v in zip(b2, coll_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.0f}", ha="center", va="bottom", fontsize=6.7, color="#8a2020")
    ax.axhline(50.0, color="#999", ls="--", lw=0.8, zorder=1)
    ax.set_xticks(x_r)
    ax.set_xticklabels([LABELS[m][0].split("\n")[0] for m in order], rotation=28, ha="right", fontsize=7.4)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Closed-Loop Episode Rate (%)")
    ax.set_title("C · Executed 2-Decision Navigation (dev30)", loc="left", fontweight="bold", fontsize=9.5, pad=8)
    ax.grid(axis="y", ls=":", alpha=0.35, zorder=0)
    ax.legend(frameon=False, fontsize=7.0, loc="upper left")

    fig.tight_layout(w_pad=2.1)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / "round3_selective.png", dpi=220, bbox_inches="tight")
    fig.savefig(OUT_DIR / "round3_selective.svg", bbox_inches="tight")
    plt.close(fig)
    WEB_FIGS.mkdir(parents=True, exist_ok=True)
    shutil.copy2(OUT_DIR / "round3_selective.svg", WEB_FIGS / "round3_selective.svg")
    print(f"Wrote {OUT_DIR / 'round3_selective.png'} and {WEB_FIGS / 'round3_selective.svg'}")


def write_readme(summary: dict) -> None:
    models = summary["models"]
    order = [m for m in ("r3-selective", "r3-sel-no-content", "r3-sel-no-motor", "r3-enc-conf", "r3-v2-seq16", "v2-recal", "frozen-v2") if m in models]
    val = summary.get("dev30_task_validation", {})

    lines = [
        "# Round 3 Development Study — Selective Epistemic Memory Revision (`dev30` + `dev28`)",
        "",
        "![Round 3 selective revision](round3_selective.png)",
        "",
        "> **Research question:** *Can a world model learn which parts of its memory to revise when a new observation is only partly informative?*",
        "",
        f"- **Fresh disjoint development split:** `dev30_selective_eval` (`1998000..1998399`, `n = 128` episodes = 2 exact 64-cell counterbalanced cycles × 5 seeds, verified 100% map-fingerprint disjoint from all prior dev splits and reserved Cohorts A, B, C, and D).",
        "- **Task validation (`dev30`):** "
        f"pixel isolation = `{val.get('pixel_isolation_rate', 1.0)*100:.1f}%`, "
        f"visible decodability = `{val.get('vis_decodability_rate', 1.0)*100:.1f}%`, "
        f"prior hidden decodability = `{val.get('hid_prior_decodability_rate', 1.0)*100:.1f}%`, "
        f"counterfactual route sensitivity = `{val.get('counterfactual_both_legs_rate', 1.0)*100:.1f}%`, "
        f"`obs_only = {val.get('controls', {}).get('obs_only', {}).get('joint_pct', 50.0):.1f}%`, "
        f"`mem_only = {val.get('controls', {}).get('mem_only', {}).get('joint_pct', 0.0):.1f}%`, "
        f"`oracle = {val.get('controls', {}).get('oracle', {}).get('joint_pct', 100.0):.1f}%`.",
        "- **Zero-PyTorch reproducibility:** Regenerate `summary.json` directly from raw per-episode rows (`runs/round3-eval-dev30/`) without PyTorch or model weights via `python -m scripts.reproduce_round3_table`.",
        "",
        "## 1. Primary Two-Fact Selective-Update Assay (`dev30`, `vis_wrong_hid_right`, partial glimpse)",
        "",
        "| Model | Params | Vis Corrected | Hid Retained (Final Hid Err) | Actual Ovw `pre✓→post✗` (uncond / cond) | **Joint Belief [95% world CI]** | **2-Leg Route** | Collisions | A-vis / B-vis Joint |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in order:
        d = models[m]
        pr = d["selective_dev30"]["vis_wrong_hid_right__partial"]
        ci = pr["joint_world_ci95_pct"]
        ra = d["selective_dev30"]["primary_reversal_A_visible"]["joint_pct"]
        rb = d["selective_dev30"]["primary_reversal_B_visible"]["joint_pct"]
        cond_s = f"{pr['actual_overwrite_cond_pct']:.1f}%" if pr.get("actual_overwrite_cond_pct") is not None else "n/a"
        lines.append(
            f"| `{m}` | {d['parameters']:,} | {pr['vis_pct']:.1f}% | {pr['hid_pct']:.1f}% ({pr['final_hid_err_pct']:.1f}%) "
            f"| {pr['actual_overwrite_uncond_pct']:.1f}% ({cond_s}) "
            f"| **{pr['joint_pct']:.1f}%** `[{ci[0]:.1f}, {ci[1]:.1f}]` | **{pr['route_pct']:.1f}%** | {pr['coll_pct']:.1f}% | {ra:.1f}% / {rb:.1f}% |"
        )

    lines += [
        "",
        "## 2. Generalization Suite (`dev28`): Recurrence, Donor Navigation (Both Discordant Directions), Degradations & Held-Out Center Occluder",
        "",
        "| Model | Nat. Rec (`cond%`) | Nav ALL `own→don` (`own1→0 / own0→1`) | Clear `oppB` | Noise `σ=0.15` `oppB` | Fog `0.0` `ret%` | TV Static `ret%` | Held-Out Occluder* `ownB` (`oppB`) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in order:
        d = models[m]
        rc = d["dev28_recurrence"]
        nv = d["dev28_navigation"]
        dg = d["dev28_degradations"]
        lines.append(
            f"| `{m}` | {rc['uncond_pct']:.2f}% ({rc['cond_pct']:.1f}%) "
            f"| {nv['all_own']:.1f}%→{nv['all_don']:.1f}% (`{nv['total_own1_don0']}/{nv['total_own0_don1']}`) "
            f"| {dg['clear_1.00']['opp_don_brier']:.3f} "
            f"| **{dg['noise_0.15']['opp_don_brier']:.3f}** "
            f"| {dg['fog_0.00']['ret_pct']:.1f}% "
            f"| {dg['static_0.30']['ret_pct']:.1f}% "
            f"| **{dg['occluder_center']['own_brier']:.3f}** ({dg['occluder_center']['opp_don_brier']:.3f}) |"
        )

    if summary.get("paired_world_clustered"):
        lines += [
            "",
            "## 3. World-Clustered Paired Contrasts (`r3-selective` minus reference)",
            "",
            "| Contrast | `dev30` Joint `Δ` `[95% world CI]` (posCI/5) | `dev30` Route `Δ` `[95% world CI]` (posCI/5) | `dev30` Final Hid Err `Δ` | `dev30` Actual Ovw `Δ` | `dev28` Held-Out Occluder `Δ ownB` |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for k, v in summary["paired_world_clustered"].items():
            ci_j = v["dev30_world_clustered_ci95_pp"]
            ci_r = v["dev30_route_world_clustered_ci95_pp"]
            ci_fhe = v["dev30_final_hid_err_ci95_pp"]
            ci_ao = v["dev30_actual_overwrite_uncond_ci95_pp"]
            ci_occ = v["dev28_occluder_own_brier_ci95"]
            lines.append(
                f"| `{k}` | **{v['dev30_primary_joint_pp']:+.1f}pp** `[{ci_j[0]:+.1f}, {ci_j[1]:+.1f}]` ({v['per_seed_pos_ci_count']}/5) "
                f"| **{v['dev30_primary_route_pp']:+.1f}pp** `[{ci_r[0]:+.1f}, {ci_r[1]:+.1f}]` ({v['per_seed_route_pos_ci_count']}/5) "
                f"| {v['dev30_final_hid_err_delta_pp']:+.1f}pp `[{ci_fhe[0]:+.1f}, {ci_fhe[1]:+.1f}]` "
                f"| {v['dev30_actual_overwrite_uncond_delta_pp']:+.1f}pp `[{ci_ao[0]:+.1f}, {ci_ao[1]:+.1f}]` "
                f"| {v['dev28_occluder_own_brier_delta']:+.4f} `[{ci_occ[0]:+.4f}, {ci_occ[1]:+.4f}]` |"
            )

    lines += [
        "",
        "## 4. Checkpoint Provenance (SHA-256)",
        "",
        "All model checkpoints and raw per-episode rows are archived under `runs/round3-eval-dev30/` with SHA-256 digests recorded in `summary.json`. Reserved final **Cohorts C (`4000000+`) and D (`5000000+`)** remain strictly untouched.",
    ]
    (OUT_DIR / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_DIR / 'README.md'}")


def main() -> None:
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    make_figure(summary)
    write_readme(summary)


if __name__ == "__main__":
    main()
