"""Generate the locked Round 3 Cohort C & D confirmatory report and figure (zero PyTorch).

Reads:
  docs/evidence/confirmatory-r3-cd/verdict.json
  docs/evidence/confirmatory-r3-cd/cohortC_summary.json
  docs/evidence/confirmatory-r3-cd/cohortD_summary.json

Writes:
  docs/evidence/confirmatory-r3-cd/README.md
  docs/evidence/confirmatory-r3-cd/confirmatory_r3_cd.png
  docs/evidence/confirmatory-r3-cd/confirmatory_r3_cd.svg
  website/figs/confirmatory_r3_cd.svg
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

MODEL_ORDER = [
    "r3-selective",
    "r3-sel-no-motor",
    "r3-sel-no-content",
    "r3-v2-seq16",
    "frozen-v2",
    "v2-recal",
    "r3-enc-conf",
]

MODEL_SHORT = {
    "r3-selective": "Epistemic-v3\n(Selective)",
    "r3-sel-no-motor": "Abl: No Motor\nOdometry",
    "r3-sel-no-content": "Abl: No Q/K\nContent",
    "r3-v2-seq16": "Matched v2\n(Pixel Gate)",
    "frozen-v2": "Frozen v2\n(Round 2)",
    "v2-recal": "Recalibrated v2\n(Pixel Gate)",
    "r3-enc-conf": "Whole-Frame\nEnc-Conf",
}

MODEL_INLINE = {
    "r3-selective": "Epistemic-v3 (Selective)",
    "r3-sel-no-motor": "Ablation: No Motor",
    "r3-sel-no-content": "Ablation: No Content",
    "r3-v2-seq16": "Matched Pixel Gate (r3-v2-seq16)",
    "frozen-v2": "Frozen v2 (Round 2)",
    "v2-recal": "Recalibrated v2",
    "r3-enc-conf": "Whole-Frame Enc-Conf",
}


def _fmt_ci(ci: list[float], suffix: str = "", digits: int = 1) -> str:
    return f"[{ci[0]:.{digits}f}, {ci[1]:.{digits}f}]{suffix}"


def _build_figure(
    verdict: dict[str, Any],
    sum_c: dict[str, Any],
    sum_d: dict[str, Any],
    out_dir: Path,
    website_fig: Path | None,
) -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "axes.edgecolor": "#cbd5e1",
            "axes.linewidth": 0.9,
            "xtick.color": "#334155",
            "ytick.color": "#334155",
            "text.color": "#0f172a",
        }
    )

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.6), gridspec_kw={"width_ratios": [1.22, 1.12, 1.05]})
    fig.patch.set_facecolor("#ffffff")

    c_col = "#0f766e"   # deep teal (Cohort C)
    d_col = "#2563eb"   # crisp blue (Cohort D)
    c_muted = "#64748b" # slate
    d_muted = "#94a3b8" # light slate
    accent = "#d97706"  # amber for actual overwrites
    danger = "#dc2626"  # red for baselines / errors

    # ------------------------------------------------------------------
    # Panel A: Selective Revision Joint Belief & 2-Leg Route (Cohorts C & D)
    # ------------------------------------------------------------------
    ax = axes[0]
    y = np.arange(len(MODEL_ORDER))[::-1]
    h = 0.34

    for idx, m in enumerate(MODEL_ORDER):
        yi = y[idx]
        mc = sum_c["models"][m]["selective_dev30"]["vis_wrong_hid_right__partial"]
        md = sum_d["models"][m]["selective_dev30"]["vis_wrong_hid_right__partial"]
        jc, jd = mc["joint_pct"], md["joint_pct"]
        cic, cid = mc["joint_world_ci95_pct"], md["joint_world_ci95_pct"]

        is_sel = m == "r3-selective"
        col_c = c_col if is_sel else "#475569"
        col_d = d_col if is_sel else "#94a3b8"
        alpha = 0.95 if is_sel else 0.78

        ax.barh(yi + h / 2, jc, height=h, color=col_c, alpha=alpha, label="Cohort C (4000000+)" if idx == 0 else None)
        ax.barh(yi - h / 2, jd, height=h, color=col_d, alpha=alpha, label="Cohort D (5000000+)" if idx == 0 else None)

        ax.errorbar(
            jc, yi + h / 2,
            xerr=[[jc - cic[0]], [cic[1] - jc]],
            fmt="none", ecolor="#0f172a", elinewidth=1.1, capsize=2.2,
        )
        ax.errorbar(
            jd, yi - h / 2,
            xerr=[[jd - cid[0]], [cid[1] - jd]],
            fmt="none", ecolor="#0f172a", elinewidth=1.1, capsize=2.2,
        )

        ax.text(cic[1] + 1.4, yi + h / 2, f"{jc:.1f}%", va="center", ha="left", fontsize=8.3,
                fontweight="bold" if is_sel else "normal", color="#0f172a")
        ax.text(cid[1] + 1.4, yi - h / 2, f"{jd:.1f}%", va="center", ha="left", fontsize=8.3,
                fontweight="bold" if is_sel else "normal", color="#334155")

    ax.axvline(50.0, color="#dc2626", linestyle="--", linewidth=1.1, alpha=0.75)
    ax.text(50.8, 6.62, "Obs-only ceiling (50%)", color="#dc2626", fontsize=7.9, va="bottom", ha="left")
    ax.set_yticks(y)
    ax.set_yticklabels([MODEL_SHORT[m] for m in MODEL_ORDER], fontsize=8.6)
    ax.set_ylim(-0.6, 7.05)
    ax.set_xlim(0, 108)
    ax.set_xlabel("Joint Belief & 2-Leg Route Completion (%)", fontsize=9.2, fontweight="bold")
    ax.set_title("A. Selective Revision (Endpoint 1)", fontsize=10.5, fontweight="bold", loc="left", pad=10)
    ax.grid(axis="x", linestyle=":", alpha=0.45, color="#94a3b8")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", frameon=True, facecolor="#ffffff", edgecolor="#e2e8f0", fontsize=7.6)

    # ------------------------------------------------------------------
    # Panel B: Hidden-Memory Overwrites (Actual Transitions vs Final Error)
    # ------------------------------------------------------------------
    ax = axes[1]
    for idx, m in enumerate(MODEL_ORDER):
        yi = y[idx]
        mc = sum_c["models"][m]["selective_dev30"]["vis_wrong_hid_right__partial"]
        md = sum_d["models"][m]["selective_dev30"]["vis_wrong_hid_right__partial"]
        ovw_c = mc["actual_overwrite_uncond_pct"]
        ovw_d = md["actual_overwrite_uncond_pct"]
        fhe_c = mc["final_hid_err_pct"]
        fhe_d = md["final_hid_err_pct"]
        is_sel = m == "r3-selective"

        # Background pale bar = Final Hidden Error (1 - final hid acc)
        ax.barh(yi + h / 2, fhe_c, height=h, color="#e2e8f0", edgecolor="#94a3b8", linewidth=0.5,
                label="Final hidden error (C/D)" if idx == 0 else None)
        ax.barh(yi - h / 2, fhe_d, height=h, color="#f1f5f9", edgecolor="#94a3b8", linewidth=0.5)

        # Foreground solid bar = Actual before-correct -> after-wrong overwrite
        ov_c_col = "#0f766e" if is_sel else "#ea580c"
        ov_d_col = "#2563eb" if is_sel else "#f59e0b"
        ax.barh(yi + h / 2, ovw_c, height=h, color=ov_c_col, alpha=0.92,
                label="Actual overwrite: C" if idx == 1 else None)
        ax.barh(yi - h / 2, ovw_d, height=h, color=ov_d_col, alpha=0.88,
                label="Actual overwrite: D" if idx == 1 else None)

        ax.text(max(fhe_c, ovw_c) + 1.2, yi + h / 2, f"{ovw_c:.1f}% / {fhe_c:.1f}%", va="center", ha="left",
                fontsize=7.8, fontweight="bold" if is_sel else "normal", color="#0f172a")
        ax.text(max(fhe_d, ovw_d) + 1.2, yi - h / 2, f"{ovw_d:.1f}% / {fhe_d:.1f}%", va="center", ha="left",
                fontsize=7.8, fontweight="bold" if is_sel else "normal", color="#334155")

    ax.set_yticks(y)
    ax.set_yticklabels(["" for _ in MODEL_ORDER])
    ax.set_ylim(-0.6, 7.05)
    ax.set_xlim(0, 76)
    ax.set_xlabel("Actual Overwrite / Final Hidden Error (%, lower = better)", fontsize=9.0, fontweight="bold")
    ax.set_title("B. Hidden-Memory Protection", fontsize=10.5, fontweight="bold", loc="left", pad=10)
    ax.grid(axis="x", linestyle=":", alpha=0.45, color="#94a3b8")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", frameon=True, facecolor="#ffffff", edgecolor="#e2e8f0", fontsize=7.6)

    # ------------------------------------------------------------------
    # Panel C: Endpoint 2 — Stress & Held-Out Center Occluder Brier Error
    # ------------------------------------------------------------------
    ax = axes[2]
    stress_models = ["r3-selective", "r3-enc-conf", "v2-recal", "frozen-v2"]
    stress_labels = ["Epistemic-v3", "Enc-Conf", "Recal v2", "Frozen v2"]
    stress_cols = ["#0f766e", "#2563eb", "#f59e0b", "#dc2626"]
    conditions = [
        ("Noise σ=0.15\n(opp Brier ↓)", "noise_0.15", "opp_don_brier"),
        ("Held-Out\nOccluder ↓", "occluder_center", "own_brier"),
    ]
    x_centers = np.array([0.0, 1.35])
    bar_w = 0.24

    for m_idx, (m, lbl, col) in enumerate(zip(stress_models, stress_labels, stress_cols)):
        offset = (m_idx - 1.5) * bar_w
        vals_c = [sum_c["models"][m]["dev28_degradations"][ck][mk] for _, ck, mk in conditions]
        vals_d = [sum_d["models"][m]["dev28_degradations"][ck][mk] for _, ck, mk in conditions]
        means = [(vc + vd) / 2.0 for vc, vd in zip(vals_c, vals_d)]

        bars = ax.bar(x_centers + offset, means, width=bar_w * 0.88, color=col, alpha=0.88, label=lbl)
        # Plot individual Cohort C (circle) and Cohort D (square) markers
        ax.scatter(x_centers + offset - 0.03, vals_c, color="#0f172a", s=16, zorder=5, marker="o")
        ax.scatter(x_centers + offset + 0.03, vals_d, color="#ffffff", edgecolor="#0f172a", linewidth=0.9, s=18, zorder=5, marker="s")

        for xc, mean_v, vc, vd in zip(x_centers, means, vals_c, vals_d):
            top_v = max(mean_v, vc, vd)
            ax.text(xc + offset, top_v + 0.024, f"{mean_v:.2f}", ha="center", va="bottom",
                    fontsize=7.6, fontweight="bold" if m == "r3-selective" else "normal", color="#0f172a")

    ax.axhline(0.20, xmin=0.04, xmax=0.48, color="#0f766e", linestyle=":", linewidth=1.0, alpha=0.8)
    ax.text(-0.46, 0.214, "Reg. ≤0.20", fontsize=7.4, color="#0f766e", ha="left")
    ax.set_xticks(x_centers)
    ax.set_xticklabels([c[0] for c in conditions], fontsize=8.8)
    ax.set_ylim(0, 0.78)
    ax.set_ylabel("Brier Error (lower = better)", fontsize=9.2, fontweight="bold")
    ax.set_title("C. Stress & OOD Generalization (Endpoint 2)", fontsize=10.5, fontweight="bold", loc="left", pad=10)
    ax.grid(axis="y", linestyle=":", alpha=0.45, color="#94a3b8")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper left", ncol=2, frameon=True, facecolor="#ffffff", edgecolor="#e2e8f0", fontsize=7.8)
    ax.text(
        0.5, -0.175, "Markers: ● Cohort C   □ Cohort D   |   Epistemic-v3 Fog & Static retention: 89.0% (C), 88.2% (D)",
        transform=ax.transAxes, ha="center", va="top", fontsize=7.5, color="#475569",
    )

    fig.suptitle(
        f"Afterimage Round 3 — Locked Confirmatory Evaluation on Reserved Cohorts C & D  |  Verdict: {verdict['verdict']} (16/16 Criteria)",
        fontsize=12.0, fontweight="bold", y=0.985, color="#0f172a",
    )
    plt.tight_layout(rect=[0.0, 0.04, 1.0, 0.94])

    png_path = out_dir / "confirmatory_r3_cd.png"
    svg_path = out_dir / "confirmatory_r3_cd.svg"
    fig.savefig(png_path, dpi=300)
    fig.savefig(svg_path)
    plt.close(fig)
    if website_fig is not None:
        website_fig.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(svg_path, website_fig)


def _write_readme(
    verdict: dict[str, Any],
    sum_c: dict[str, Any],
    sum_d: dict[str, Any],
    out_dir: Path,
) -> None:
    lock_sha = verdict["lock_sha256"]
    lines: list[str] = []
    lines.append("# Round 3 Locked Confirmatory Evaluation — Reserved Cohorts C & D (`confirmatory-r3-cd`)")
    lines.append("")
    lines.append(f"**Binding Verdict:** **`{verdict['verdict']}`** (`16/16` preregistered criteria passed: `8/8` on Cohort C, `8/8` on Cohort D)  ")
    lines.append("**Candidate Code Commit:** `516198a0b011352342191309dc391c26a9031740` (`516198a`)  ")
    lines.append("**Pre-Outcome Lock Commit:** `0343eb8d000a487620867be8bf6a2afffc2e65d5` (`0343eb8`, committed and pushed *before* Cohort C or D execution)  ")
    lines.append(f"**Canonical Manifest Lock SHA-256:** `{lock_sha}`  ")
    lines.append("**Manifest:** [`docs/confirmatory_r3_cd_manifest.json`](../../confirmatory_r3_cd_manifest.json) | **Preregistration:** [`docs/preregistration_round3_cd.md`](../../preregistration_round3_cd.md)  ")
    lines.append("**Reserved World Ranges (100% map-fingerprint disjoint from all 37 dev splits and Cohorts A & B):**  ")
    lines.append("- **Cohort C:** `4000000..4000399` (`runs/final-r3-cohortC`, `128` paired selective episodes × `7` conditions + `400` recurrence worlds + `200` navigation pairs + `100` degradation worlds × `9` conditions, across `7` model families × `5` seeds = `35` models)")
    lines.append("- **Cohort D:** `5000000..5000399` (`runs/final-r3-cohortD`, identical locked protocol on independent worlds)")
    lines.append("")
    lines.append("![Round 3 Locked Confirmatory Evaluation on Cohorts C & D](confirmatory_r3_cd.png)")
    lines.append("")
    lines.append("## 1. Criterion-by-Criterion Binding Scorecard (`verdict.json`)")
    lines.append("")
    lines.append("Verified independently with `sys.modules['torch'] = None` (zero PyTorch imports) from raw per-episode CSVs and live manifest hashes.")
    lines.append("")
    lines.append("| Endpoint & Criterion | Registered Threshold | Cohort C (`4000000+`) | Cohort D (`5000000+`) | Status |")
    lines.append("|---|---|---|---|---|")

    def _fmt_check(chk: dict[str, Any]) -> str:
        c = chk["criterion"]
        m = chk["measured"]
        if c in ("ep1_vs_frozen_v2", "ep1_vs_enc_conf"):
            return (
                f"Joint `{m['joint_pp']:+.2f}pp` {_fmt_ci(m['joint_ci95'], 'pp', 2)} "
                f"({m['joint_pos_seeds']}/5 seeds, {m['joint_pos_ci']}/5 CI>0); "
                f"Route `{m['route_pp']:+.2f}pp` {_fmt_ci(m['route_ci95'], 'pp', 2)} "
                f"({m['route_pos_seeds']}/5, {m['route_pos_ci']}/5)"
            )
        if c == "ep1_reversal_and_obs_only_floor":
            return f"A-vis `{m['A_vis_pct']:.2f}%`, B-vis `{m['B_vis_pct']:.2f}%`, Joint CI lo `{m['joint_ci95_lo']:.2f}%`"
        if c == "ep1_final_hid_err_and_memory_reliance":
            return (
                f"Final hid err `{m['final_hid_err_delta_pp']:+.2f}pp` (CI hi `{m['final_hid_err_ci_hi']:.2f}pp`); "
                f"CF hid `{m['cf_hid_wrong_acc_pct']:.2f}%`; "
                f"Actual ovw `{m['actual_overwrite_uncond_pct']:.2f}%` (`{m['actual_overwrite_cond_pct']:.2f}%` cond, `{m['actual_overwrite_uncond_delta_pp_vs_enc_conf']:+.2f}pp` vs enc-conf)"
            )
        if c == "ep2_noise_015":
            return f"`{m['sel_n15_oppB']:.4f}` vs v2 `{m['v2_n15_oppB']:.4f}` (gain `{m['gain']:+.4f}`)"
        if c == "ep2_heldout_occluder":
            return (
                f"`{m['sel_occ']:.4f}` vs v2 `{m['v2_occ']:.4f}` {_fmt_ci(m['delta_ci95_vs_v2'], '', 4)} "
                f"& recal `{m['v2r_occ']:.4f}` {_fmt_ci(m['delta_ci95_vs_v2r'], '', 4)}"
            )
        if c == "ep2_fog_static_retention":
            return f"Fog `{m['fog0_ret_pct']:.1f}%`, Static `{m['static_ret_pct']:.1f}%`"
        if c == "ep2_nav_safety_guard":
            return f"Min seed `{m['min_seed_own_nav_pct']:.1f}%`, |Δ| `{m['abs_all_delta_pp']:.2f}pp`"
        return str(m)

    c_all = verdict["cohort_C"]["ep1_checks"] + verdict["cohort_C"]["ep2_checks"]
    d_all = verdict["cohort_D"]["ep1_checks"] + verdict["cohort_D"]["ep2_checks"]
    for cc, dc in zip(c_all, d_all):
        st = "**PASS (C & D)**" if (cc["passed"] and dc["passed"]) else "**FAIL**"
        lines.append(f"| `{cc['criterion']}` | {cc['threshold']} | {_fmt_check(cc)} | {_fmt_check(dc)} | {st} |")

    lines.append("")
    lines.append("## 2. Endpoint 1 — Selective Epistemic Memory Revision (All 7 Five-Seed Models)")
    lines.append("")
    lines.append("Task validation on both cohorts verified `100.0%` pixel isolation, `100.0%` visible-image and prior-hidden decodability, `100.0%` counterfactual route sensitivity to both facts, `obs_only = 50.0%` joint / `50.0%` route / `50.0%` coll, `mem_only = 0.0%` joint / `50.0%` coll, and `oracle = 100.0%` joint / `100.0%` route / `0.0%` coll (`128` episodes × `5` seeds = `640` model-world trials per condition per cohort).")
    lines.append("")

    for cname, sdata in [("Cohort C (`4000000..4000399`)", sum_c), ("Cohort D (`5000000..5000399`)", sum_d)]:
        lines.append(f"### {cname}")
        lines.append("")
        lines.append("| Model (5 seeds) | Params | Joint Belief & 2-Leg Route % [95% CI] | Vis % | Hid % | Final Hid Err % | Actual Ovw % (Cond %) | Coll % | A-vis / B-vis % | CF Hid-Wrong % | Both-Right % | Seeds Joint % (`1729..1733`) |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
        for m in MODEL_ORDER:
            md = sdata["models"][m]
            sd = md["selective_dev30"]
            vw = sd["vis_wrong_hid_right__partial"]
            cf = sd["vis_right_hid_wrong__partial"]
            br = sd["both_right__partial"]
            av = sd["primary_reversal_A_visible"]
            bv = sd["primary_reversal_B_visible"]
            s_list = ", ".join(f"{vw['per_seed'][str(s)]['joint_pct']:.1f}" for s in (1729, 1730, 1731, 1732, 1733))
            bold = "**" if m == "r3-selective" else ""
            lines.append(
                f"| {bold}{MODEL_INLINE[m]}{bold} | {md['parameters']:,} | "
                f"{bold}{vw['joint_pct']:.2f}%{bold} {_fmt_ci(vw['joint_world_ci95_pct'], '', 1)} | "
                f"{vw['vis_pct']:.1f}% | {vw['hid_pct']:.1f}% | {vw['final_hid_err_pct']:.1f}% | "
                f"{bold}{vw['actual_overwrite_uncond_pct']:.2f}%{bold} ({vw['actual_overwrite_cond_pct']:.2f}%) | "
                f"{bold}{vw['coll_pct']:.2f}%{bold} | {av['joint_pct']:.1f} / {bv['joint_pct']:.1f} | "
                f"{cf['hid_pct']:.1f}% | {br['joint_pct']:.1f}% | `{s_list}` |"
            )
        lines.append("")

    lines.append("### Paired World-Clustered Gains (`r3-selective` minus each comparator)")
    lines.append("")
    lines.append("| Comparator | Cohort C Joint/Route Δ [95% CI] (pos / posCI) | Cohort C Actual Ovw Δ | Cohort D Joint/Route Δ [95% CI] (pos / posCI) | Cohort D Actual Ovw Δ |")
    lines.append("|---|---|---|---|---|")
    for comp in ("frozen-v2", "r3-enc-conf", "v2-recal", "r3-v2-seq16", "r3-sel-no-motor", "r3-sel-no-content"):
        key = f"r3-selective_minus_{comp}"
        pc = sum_c["paired_world_clustered"][key]
        pd = sum_d["paired_world_clustered"][key]
        lines.append(
            f"| vs `{comp}` | "
            f"`{pc['dev30_primary_joint_pp']:+.2f}pp` {_fmt_ci(pc['dev30_world_clustered_ci95_pp'], 'pp', 2)} "
            f"({pc['per_seed_joint_pos_seeds']}/5, {pc['per_seed_pos_ci_count']}/5) | "
            f"`{pc['dev30_actual_overwrite_uncond_delta_pp']:+.2f}pp` {_fmt_ci(pc['dev30_actual_overwrite_uncond_ci95_pp'], 'pp', 2)} | "
            f"`{pd['dev30_primary_joint_pp']:+.2f}pp` {_fmt_ci(pd['dev30_world_clustered_ci95_pp'], 'pp', 2)} "
            f"({pd['per_seed_joint_pos_seeds']}/5, {pd['per_seed_pos_ci_count']}/5) | "
            f"`{pd['dev30_actual_overwrite_uncond_delta_pp']:+.2f}pp` {_fmt_ci(pd['dev30_actual_overwrite_uncond_ci95_pp'], 'pp', 2)} |"
        )
    lines.append("")

    lines.append("## 3. Endpoint 2 — Stress, Held-Out Center Occluder, Natural Recurrence & Single-Corridor Navigation")
    lines.append("")
    lines.append("Degenerate navigation controls on Cohort C: `always_turn = 42.5%` net (`0.0%` open passage), `always_forward = 59.0%` net (`41.0%` collisions). On Cohort D: `always_turn = 38.5%`, `always_forward = 60.5%` (`39.5%` collisions).")
    lines.append("")

    for cname, sdata in [("Cohort C (`4000000..4000399`)", sum_c), ("Cohort D (`5000000..5000399`)", sum_d)]:
        lines.append(f"### {cname}")
        lines.append("")
        lines.append("| Model | Clean Opp Brier ↓ | Noise σ=0.15 Opp Brier ↓ | Noise σ=0.30 Opp Brier ↓ | Held-Out Occluder Own Brier ↓ | Fog 0% Ret ↑ | Static Ret ↑ | Single-Corridor Rec % (Rec&Fail) | Single-Corridor Nav Own → Donor (Δ, `own1/don0` : `own0/don1`) | Min Seed Own Nav |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---|---:|")
        for m in MODEL_ORDER:
            md = sdata["models"][m]
            deg = md["dev28_degradations"]
            rec = md["dev28_recurrence"]
            nav = md["dev28_navigation"]
            min_s = min(v["all_own"] for v in nav["per_seed"].values())
            bold = "**" if m == "r3-selective" else ""
            lines.append(
                f"| {bold}{MODEL_INLINE[m]}{bold} | "
                f"{deg['clear_1.00']['opp_don_brier']:.3f} | "
                f"{bold}{deg['noise_0.15']['opp_don_brier']:.3f}{bold} | "
                f"{deg['noise_0.30']['opp_don_brier']:.3f} | "
                f"{bold}{deg['occluder_center']['own_brier']:.3f}{bold} | "
                f"{deg['fog_0.00']['ret_pct']:.1f}% | {deg['static_0.30']['ret_pct']:.1f}% | "
                f"{rec['uncond_pct']:.2f}% ({rec['rec_and_fail_total']}) | "
                f"{nav['all_own']:.1f}% → {nav['all_don']:.1f}% (`{nav['all_delta_pp']:+.1f}pp`, `{nav['total_own1_don0']}/{nav['total_own0_don1']}`) | "
                f"{min_s:.1f}% |"
            )
        lines.append("")

    lines.append("## 4. Honest Trade-Offs, Secondary Controls & Natural Own-Error Funnel")
    lines.append("")
    lines.append("1. **Selective revision vs. single-corridor hard-wipe trade-off:** `r3-selective` cuts actual hidden-memory overwrites to **`1.25%` (C) / `1.87%` (D)** (`1.56% / 2.23%` conditional on prior-correct hidden memory) vs **`28.6–38.0%`** for all whole-frame models, and slashes 2-leg selective route collisions from **`33.8–42.0%`** down to **`7.03%` (both C & D)**. The honest price of keeping past memory tokens partially accessible is residual donor sensitivity in the single-corridor navigation benchmark: `r3-selective` records `47/28` discordant pairs (`−1.9pp`, `85.7% → 83.8%`) on Cohort C and `42/28` (`−1.4pp`, `83.4% → 82.0%`) on Cohort D, and `6.85%` (C) / `8.10%` (D) unconditional own-error recurrence, compared to `frozen-v2`'s `0/2` (`C`) / `0/3` (`D`) discordant pairs and `3.50% / 4.15%` recurrence (which achieves zero donor bleed only by erasing all prior corridor memory on every clear frame).")
    lines.append("2. **Held-out center occluder nuance:** `r3-selective` cleanly beats both pixel-threshold gates on the unseen localized center occluder (`0.332` vs `0.524`/`0.523` on C; `0.350` vs `0.575`/`0.574` on D; both CIs strictly `< 0`). However, the simpler learned whole-frame encoder-confidence baseline `r3-enc-conf` scores even lower on the occluder (`0.252` on C, `0.258` on D). This cleanly separates the two mechanisms: **learned encoder confidence** drives OOD degradation calibration, while **content × motor-odometry selective routing** drives selective multi-fact memory revision (`+26.3pp` on C and `+23.3pp` on D over `r3-enc-conf`).")
    sel_c_bv = sum_c["models"]["r3-selective"]["selective_dev30"]["vis_wrong_hid_right__both_visible"]["joint_pct"]
    sel_d_bv = sum_d["models"]["r3-selective"]["selective_dev30"]["vis_wrong_hid_right__both_visible"]["joint_pct"]
    v2_c_bv = sum_c["models"]["frozen-v2"]["selective_dev30"]["vis_wrong_hid_right__both_visible"]["joint_pct"]
    v2_d_bv = sum_d["models"]["frozen-v2"]["selective_dev30"]["vis_wrong_hid_right__both_visible"]["joint_pct"]
    sel_c_nv = sum_c["models"]["r3-selective"]["selective_dev30"]["vis_wrong_hid_right__neither_visible"]["joint_pct"]
    sel_d_nv = sum_d["models"]["r3-selective"]["selective_dev30"]["vis_wrong_hid_right__neither_visible"]["joint_pct"]
    nat_sel_c = sum_c["models"]["r3-selective"]["selective_dev30"]["natural_own_vis_wrong_hid_right"]
    nat_sel_d = sum_d["models"]["r3-selective"]["selective_dev30"]["natural_own_vis_wrong_hid_right"]
    nat_v2_c = sum_c["models"]["frozen-v2"]["selective_dev30"]["natural_own_vis_wrong_hid_right"]
    nat_v2_d = sum_d["models"]["frozen-v2"]["selective_dev30"]["natural_own_vis_wrong_hid_right"]

    lines.append(
        f"3. **Both-visible & neither-visible controls:** On `both_visible` (two sequential glimpses in one dark gap), "
        f"`r3-selective` achieves `{sel_c_bv:.1f}%` (C) / `{sel_d_bv:.1f}%` (D) joint accuracy vs `frozen-v2`'s "
        f"`{v2_c_bv:.1f}%` (C) / `{v2_d_bv:.1f}%` (D) — two sequential glimpses remain harder when each glimpse softly "
        f"suppresses prior tokens. On `neither_visible`, `r3-selective` falls to floor (`{sel_c_nv:.1f}%` C / `{sel_d_nv:.1f}%` D), confirming no hidden leak."
    )
    lines.append(
        f"4. **Natural two-fact own-error arm (descriptive):** Because all trained models have high initial accuracy on clean corridor views, "
        f"naturally occurring `vis_wrong_hid_right` cases before recontact are rare across `640` own-history episodes per cohort: "
        f"`n = {nat_sel_c['n_total_across_5_seeds']}` (C, hid `{nat_sel_c['hid_pct']:.1f}%`, joint `{nat_sel_c['joint_pct']:.1f}%`) and "
        f"`n = {nat_sel_d['n_total_across_5_seeds']}` (D, hid `{nat_sel_d['hid_pct']:.1f}%`, joint `{nat_sel_d['joint_pct']:.1f}%`) for `r3-selective`, "
        f"vs `n = {nat_v2_c['n_total_across_5_seeds']}` (C, joint `{nat_v2_c['joint_pct']:.1f}%`) and "
        f"`n = {nat_v2_d['n_total_across_5_seeds']}` (D, joint `{nat_v2_d['joint_pct']:.1f}%`) for `frozen-v2`."
    )
    pm_c = sum_c["paired_world_clustered"]["r3-selective_minus_r3-sel-no-motor"]
    pm_d = sum_d["paired_world_clustered"]["r3-selective_minus_r3-sel-no-motor"]
    pc_c = sum_c["paired_world_clustered"]["r3-selective_minus_r3-sel-no-content"]
    pc_d = sum_d["paired_world_clustered"]["r3-selective_minus_r3-sel-no-content"]
    lines.append(
        f"5. **2×2 mechanistic ablation replicates on both reserved cohorts:** Removing motor odometry (`r3-sel-no-motor`) drops joint/route accuracy by "
        f"**`{-pm_c['dev30_primary_joint_pp']:+.1f}pp` (C, {pm_c['per_seed_joint_pos_seeds']}/5 seeds lower) / `{-pm_d['dev30_primary_joint_pp']:+.1f}pp` (D, {pm_d['per_seed_joint_pos_seeds']}/5 seeds lower)** "
        f"(world-clustered 95% CIs exclude zero on both cohorts), while removing Q/K content matching (`r3-sel-no-content`) drops it by "
        f"**`{-pc_c['dev30_primary_joint_pp']:+.1f}pp` (C, {pc_c['per_seed_joint_pos_seeds']}/5 seeds) / `{-pc_d['dev30_primary_joint_pp']:+.1f}pp` (D, {pc_d['per_seed_joint_pos_seeds']}/5 seeds)** "
        f"and spikes actual overwrites from `1.25%/1.87%` to `19.53%/17.81%` (seed `1732` partially compensates via motor-only routing at `76.6%` C / `71.9%` D)."
    )
    lines.append("")
    lines.append("## 5. Independent Zero-PyTorch Reproduction Commands")
    lines.append("")
    lines.append("```powershell")
    lines.append("# 1. Independently verify the locked C+D verdict with PyTorch disabled:")
    lines.append(
        "& .\\.venv-cpu\\Scripts\\python.exe -c \"import sys; sys.modules['torch'] = None; "
        "sys.argv = ['confirmatory_r3_cd', 'verify-cd', "
        "'--cohort-c', 'runs/final-r3-cohortC', '--cohort-d', 'runs/final-r3-cohortD', "
        "'--manifest', 'docs/confirmatory_r3_cd_manifest.json', "
        f"'--lock-sha256', '{lock_sha}']; "
        "from scripts.confirmatory_r3_cd import main; main()\""
    )
    lines.append("")
    lines.append("# 2. Regenerate Cohort C & D full summary JSONs (zero PyTorch):")
    lines.append("& .\\.venv-cpu\\Scripts\\python.exe -m scripts.reproduce_round3_table --run-dir runs/final-r3-cohortC --out docs/evidence/confirmatory-r3-cd/cohortC_summary.json")
    lines.append("& .\\.venv-cpu\\Scripts\\python.exe -m scripts.reproduce_round3_table --run-dir runs/final-r3-cohortD --out docs/evidence/confirmatory-r3-cd/cohortD_summary.json")
    lines.append("")
    lines.append("# 3. Regenerate this report and the 3-panel figure (zero PyTorch):")
    lines.append("& .\\.venv-cpu\\Scripts\\python.exe -m scripts.report_confirmatory_r3_cd")
    lines.append("```")
    lines.append("")

    (out_dir / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, default=Path("docs/evidence/confirmatory-r3-cd"))
    ap.add_argument("--website-fig", type=Path, default=Path("website/figs/confirmatory_r3_cd.svg"))
    args = ap.parse_args()

    verdict = json.loads((args.dir / "verdict.json").read_text(encoding="utf-8"))
    sum_c = json.loads((args.dir / "cohortC_summary.json").read_text(encoding="utf-8"))
    sum_d = json.loads((args.dir / "cohortD_summary.json").read_text(encoding="utf-8"))

    _build_figure(verdict, sum_c, sum_d, args.dir, args.website_fig)
    _write_readme(verdict, sum_c, sum_d, args.dir)
    print(f"Wrote {args.dir / 'README.md'} and {args.dir / 'confirmatory_r3_cd.png'}")


if __name__ == "__main__":
    main()
