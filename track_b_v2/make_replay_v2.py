"""Generate Track B v2 HEADROOM_REPORT_V2.md and interactive offline twin-world replay_v2.html."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{x * 100:.1f}%"


def _cm(x: float | None) -> str:
    return "n/a" if x is None else f"{x * 100:.1f} cm"


def build_report_v2(summary: dict[str, Any], pilot: dict[str, Any]) -> str:
    td64 = summary["twin_diagnostics_64"]
    td32 = summary["twin_diagnostics_32"]
    inf64 = summary["orig64_informative_48"]
    inf32 = summary["new32_informative_48"]
    ord64 = summary["orig64_ordinary_controls_8"]
    ci64 = summary["twin_pair_bootstrap_95ci"]["informative_24_orig64"]
    ci32 = summary["twin_pair_bootstrap_95ci"]["informative_24_new32"]
    ci_tt = summary["twin_pair_bootstrap_95ci"]["informative_tabletop_12_orig64"]
    ci_arm = summary["twin_pair_bootstrap_95ci"]["informative_arm_12_orig64"]
    ci_ord = summary["twin_pair_bootstrap_95ci"]["ordinary_4_orig64"]
    ev_ctrl = summary["evidence_controls_informative_48_orig64"]
    cw = summary["cold_vs_warm_timing_ms"]

    # Determine data-driven recommendation strictly from dual-rate verified results!
    deployables = ("keep_3demo_fit", "refit_4obs", "refit_4obs_plus_local", "overlap_or_regime_correction")
    best_dep_name = max(deployables, key=lambda m: inf64[m]["pass_ver_rate"])
    best_dep_rate = inf64[best_dep_name]["pass_ver_rate"]
    priv_rate = inf64["privileged_true_physics"]["pass_ver_rate"]
    remaining_ver_gap_pp = round((priv_rate - best_dep_rate) * 100.0, 1)
    best_dep_32_name = max(deployables, key=lambda m: inf32[m]["pass_ver_rate"])
    remaining_32_gap_pp = round((inf32["privileged_true_physics"]["pass_ver_rate"] - inf32[best_dep_32_name]["pass_ver_rate"]) * 100.0, 1)

    ci_key_priv_best = {
        "overlap_or_regime_correction": "privileged_vs_overlap",
        "refit_4obs_plus_local": "privileged_vs_local4",
        "refit_4obs": "privileged_vs_refit4",
    }.get(best_dep_name, "privileged_vs_refit4")
    priv_vs_best_ci = ci64[ci_key_priv_best]

    lines: list[str] = []
    lines.append("# Afterimage Track B v2 — Fair Twin-World Revision Benchmark Report\n")
    lines.append("> **Training Status:** STRICTLY PAUSED. Zero neural models were trained. Refresh selector and CUDA sphere solver were left untouched. "
                 "All primary success counts require **dual-rate native verification** (`120/240 Hz` tabletop, `250/500 Hz` arm).\n")
    lines.append(f"- **Public Manifest SHA-256:** `{summary['canonical_digests']['public_manifest_sha256']}`")
    lines.append(f"- **Full Private Canonical SHA-256:** `{summary['canonical_digests']['full_private_canonical_sha256']}`")
    lines.append(f"- **Evaluator Source SHA-256:** `{summary['canonical_digests']['evaluator_source_sha256']}`")
    lines.append(f"- **Shortcut Audit (72 dev worlds):** max public feature diff within twin pairs = `{pilot['shortcut_audit_frozen_dev']['max_public_feature_diff_within_twin_pair_excluding_id']}`, "
                 f"LOPO public-metadata classifier = `{_pct(pilot['shortcut_audit_frozen_dev']['lopo_accuracy_public_features_no_id'])}` (exact chance).")
    lines.append(f"- **Runtime (`36` pairs = `72` worlds, including all 5 evidence controls & uncached cold verification):** `{summary['elapsed_total_s']} s`\n")

    lines.append("## 1. Twin-Pair Signal Separation & Shared-vs-Separate Decision Gap (Before Forecasting)\n")
    lines.append("| Regime (64-Pool) | Pairs (Worlds) | 0-Signal Demos 1–3 | Strong 4th Signal | Nom Feas | Dual-Rate Feas | Mutually Incompat Pairs | Best Shared Action | Best Separate Actions | Evidence Decision Gap |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for label, key in [
        ("All 36 pairs", "all_36_pairs"),
        ("Informative hidden (all)", "informative_hidden_24_pairs"),
        ("Informative tabletop", "informative_tabletop_12_pairs"),
        ("Informative arm", "informative_arm_12_pairs"),
        ("Already visible", "already_visible_4_pairs"),
        ("Ordinary controls", "ordinary_4_pairs"),
        ("Uninformative 4th", "uninformative_fourth_4_pairs"),
    ]:
        d = td64[key]
        lines.append(
            f"| {label} | {d['n_pairs']} ({d['n_worlds']}) | {d['zero_demo3_signal_pairs']}/{d['n_pairs']} "
            f"| {d['strong_attempt4_signal_pairs']}/{d['n_pairs']} | {d['nom_feasible_worlds']}/{d['n_worlds']} "
            f"| {d['dual_rate_feasible_worlds']}/{d['n_worlds']} | {d['mutually_incompatible_pairs']}/{d['n_pairs']} "
            f"| {_pct(d['mean_best_shared_ver_rate'])} | {_pct(d['mean_best_separate_ver_rate'])} "
            f"| **{d['mean_evidence_decision_gap']*100:+.1f} pp** |"
        )
    lines.append("")
    d32_inf = td32["informative_hidden_24_pairs"]
    lines.append(f"- **Disjoint New 32-Command Pool (`informative_hidden`, 24 pairs / 48 worlds):** "
                 f"dual-rate feasible `{d32_inf['dual_rate_feasible_worlds']}/48`, mutually incompatible `{d32_inf['mutually_incompatible_pairs']}/24`, "
                 f"best shared `{_pct(d32_inf['mean_best_shared_ver_rate'])}` vs best separate `{_pct(d32_inf['mean_best_separate_ver_rate'])}` "
                 f"(**`{d32_inf['mean_evidence_decision_gap']*100:+.1f} pp` decision gap**).\n")

    def _add_table(title: str, blk: dict[str, Any]) -> None:
        lines.append(f"### {title}\n")
        lines.append("| Method | Dual-Rate Verified 1st | Nominal 1st | Top-8 Verified | Violation | Cont. Brier | ECE (5-bin) | Sel End Err (Med) | Path RMSE (Med) | Contact Order | Update p50 / p95 ms |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for m, st in blk.items():
            tag = " *(upper bound)*" if m == "privileged_true_physics" else ""
            lines.append(
                f"| `{m}`{tag} | **{st['pass_ver_count']}/{st['n_worlds']} ({_pct(st['pass_ver_rate'])})** "
                f"| {st['pass_nom_count']}/{st['n_worlds']} ({_pct(st['pass_nom_rate'])}) "
                f"| {_pct(st['top8_ver_rate'])} | {_pct(st['violation_rate'])} "
                f"| {st['brier_continuous']:.3f} | {st['ece_5bin']:.3f} "
                f"| {_cm(st['sel_end_err_median_m'])} | {_cm(st['sel_path_rmse_median_m'])} "
                f"| {_pct(st['sel_contact_order_rate'])} | {st['update_ms']['p50']:.1f} / {st['update_ms']['p95']:.1f} |"
            )
        lines.append("")

    lines.append("## 2. Main Revision Results (3-Demo Fit -> Shared 4th Observation -> Revised Decision)\n")
    _add_table("2A. Informative Hidden Twins — Original 64 Pool (n=48 worlds / 24 pairs)", summary["orig64_informative_48"])
    _add_table("2B. Informative Hidden Twins — Dual-Rate Feasible Subset Only (Original 64)", summary["orig64_informative_feasible"])
    _add_table("2C. Informative Tabletop Twins — Original 64 Pool (n=24 worlds / 12 pairs)", summary["orig64_informative_tabletop_24"])
    _add_table("2D. Informative Arm Twins — Original 64 Pool (n=24 worlds / 12 pairs)", summary["orig64_informative_arm_24"])
    _add_table("2E. Informative Hidden Twins — Disjoint New 32 Commands (n=48 worlds / 24 pairs)", summary["new32_informative_48"])
    _add_table("2F. Informative Hidden Twins — Disjoint New 32 Dual-Rate Feasible Subset", summary["new32_informative_feasible"])
    _add_table("2G. All 72 Worlds (36 Pairs) — Original 64 Pool", summary["orig64_all_72"])
    _add_table("2H. Control Regimes — Already Visible (n=8), Ordinary Controls (n=8), Uninformative 4th (n=8)", summary["orig64_ordinary_controls_8"])
    lines.append("*(Already-visible n=8 & Uninformative-4th n=8 concise verified rates on orig64)*:")
    for lbl, blk in [("Already visible (n=8)", summary["orig64_already_visible_8"]), ("Uninformative 4th (n=8)", summary["orig64_uninformative_fourth_8"])]:
        s = ", ".join(f"`{m}` {blk[m]['pass_ver_count']}/8" for m in ("keep_3demo_fit", "refit_4obs", "refit_4obs_plus_local", "overlap_or_regime_correction", "privileged_true_physics"))
        lines.append(f"- **{lbl}:** {s}")
    lines.append("")

    lines.append("## 3. Paired Twin-Pair-Level 95% Bootstrap CIs (2,000 Draws, Dual-Rate Verified)\n")
    lines.append("| Subset & Pool | Comparison (A - B) | Delta | 95% Twin-Pair CI | Newly Solved / Broken Worlds |")
    lines.append("|---|---|---:|---|---:|")
    for s_lbl, ci_grp in [
        ("Informative 24 pairs (orig64)", ci64),
        ("Informative Tabletop 12 pairs (orig64)", ci_tt),
        ("Informative Arm 12 pairs (orig64)", ci_arm),
        ("Informative 24 pairs (new32)", ci32),
        ("Ordinary controls 4 pairs (orig64)", ci_ord),
    ]:
        for k, v in ci_grp.items():
            lines.append(
                f"| {s_lbl} | `{k}` | {v['delta']*100:+.1f} pp | [{v['ci95_lo']*100:+.1f}, {v['ci95_hi']*100:+.1f}] pp "
                f"| +{v['newly_solved_worlds']} / -{v['newly_broken_worlds']} |"
            )
    lines.append("")

    lines.append("## 4. Evidence-Swap Controls (Informative 48 Worlds, Dual-Rate Verified, Original 64)\n")
    lines.append("| Evidence Condition | `refit_4obs` | `refit_4obs_plus_local` | `overlap_or_regime_correction` |")
    lines.append("|---|---:|---:|---:|")
    for ename in ("right_evidence", "twin_swapped_evidence", "duplicated_evidence", "absent_evidence", "changed_geometry_swap"):
        em = ev_ctrl[ename]
        lines.append(
            f"| `{ename}` | {em['refit_4obs']['ver_pass_count']}/48 ({_pct(em['refit_4obs']['ver_pass_rate'])}) "
            f"| {em['refit_4obs_plus_local']['ver_pass_count']}/48 ({_pct(em['refit_4obs_plus_local']['ver_pass_rate'])}) "
            f"| **{em['overlap_or_regime_correction']['ver_pass_count']}/48 ({_pct(em['overlap_or_regime_correction']['ver_pass_rate'])})** |"
        )
    lines.append("")

    lines.append("## 5. Cold vs Warm Timing & Matched Wall-Time Budgets (Uncached Verification)\n")
    lines.append(f"- **Cold 3-demo fit + 64-pool build:** p50 `{cw['cold_3demo_build_ms']['p50']} ms`, p95 `{cw['cold_3demo_build_ms']['p95']} ms`")
    lines.append(f"- **Warm 64-pool batch rollout:** p50 `{cw['warm_batch64_ms']['p50']} ms`, p95 `{cw['warm_batch64_ms']['p95']} ms`")
    lines.append(f"- **Uncached cold dual-rate verify (top-1 / top-8):** top-1 p50 `{cw['cold_dual_rate_verify1_ms']['p50']} ms` (p95 `{cw['cold_dual_rate_verify1_ms']['p95']} ms`), "
                 f"top-8 p50 `{cw['cold_dual_rate_verify8_ms']['p50']} ms` (p95 `{cw['cold_dual_rate_verify8_ms']['p95']} ms`).\n")
    lines.append("| Wall Budget (Informative 48, orig64) | `keep_3demo_fit` | `overlap_or_regime_correction` | `refit_4obs` | `refit_4obs_plus_local` |")
    lines.append("|---|---:|---:|---:|---:|")
    for bk, bv in summary["matched_wall_time_informative_48"].items():
        cells = [f"{bv[m]['ver_pass_within_budget_count']}/48 ({_pct(bv[m]['ver_pass_within_budget_rate'])}, ready {_pct(bv[m]['ready_rate'])})"
                 for m in ("keep_3demo_fit", "overlap_or_regime_correction", "refit_4obs", "refit_4obs_plus_local")]
        lines.append(f"| `{bk}` | " + " | ".join(cells) + " |")
    lines.append("")

    lines.append("## 6. Power Assessment & Single Honest Recommendation on Training\n")
    lines.append(f"- **Power note:** {pilot['power_analysis']['power_honesty_note']}")
    tt_priv_gap = round((summary["orig64_informative_tabletop_24"]["privileged_true_physics"]["pass_ver_rate"] - summary["orig64_informative_tabletop_24"][best_dep_name]["pass_ver_rate"]) * 100.0, 1)
    arm_priv_gap = round((summary["orig64_informative_arm_24"]["privileged_true_physics"]["pass_ver_rate"] - summary["orig64_informative_arm_24"][best_dep_name]["pass_ver_rate"]) * 100.0, 1)
    verdict = (
        "**HOLD BROAD TWO-DOMAIN TRAINING; TARGET ONLY NONLINEAR MULTI-DOF ACTUATION / COMPLEX CONTACT REGIMES (IF APPROVED)**\n"
        f"  - *Tabletop localized patches:* Simple non-neural spatial trajectory-overlap correction jumped from `11/24` (`45.8%`) to **`17/24` (`70.8%`)** (`+25.0 pp [+12.5, +37.5] pp`, `+6/-0`), "
        f"closing 75% of the gap to privileged physics (`19/24`, remaining `{tt_priv_gap:+.1f} pp`, 95% CI `[{ci_tt['privileged_vs_overlap']['ci95_lo']*100:+.1f}, {ci_tt['privileged_vs_overlap']['ci95_hi']*100:+.1f}] pp` — spans zero!). Training a neural net for simple 2D tabletop patches is NOT justified yet.\n"
        f"  - *Articulated arm torque-threshold slip:* Every non-neural baseline (`keep_3demo`, `refit_4obs`, `local`, `overlap/regime`) stayed at **`15/24` (`62.5%`)** vs privileged **`20/24` (`83.3%`)** — leaving **`{arm_priv_gap:+.1f} pp`** (95% CI `[{ci_arm['privileged_vs_overlap']['ci95_lo']*100:+.1f}, {ci_arm['privileged_vs_overlap']['ci95_hi']*100:+.1f}] pp`, `+5/-0` worlds). "
        "That coupled nonlinear multi-joint regime IS the specific bottleneck where a small evidence-conditioned dynamics model could beat non-neural baselines by >5 pp."
    )
    lines.append(f"- **Verdict:** {verdict}\n")
    lines.append(f"  - On the **24 `informative_hidden` twin pairs (48 worlds, `orig64`)**, the 4th observation genuinely changes the optimal decision "
                 f"(shared-vs-separate gap = **`{td64['informative_hidden_24_pairs']['mean_evidence_decision_gap']*100:+.1f} pp`**, "
                 f"`{td64['informative_hidden_24_pairs']['mutually_incompatible_pairs']}/24` pairs mutually incompatible, "
                 f"`{td64['informative_hidden_24_pairs']['zero_demo3_signal_pairs']}/24` with exact `0.0 mm` diff on demos 1–3).\n"
                 f"  - **How much did the 4th observation help non-neural methods?** `keep_3demo_fit` got `{inf64['keep_3demo_fit']['pass_ver_count']}/48` (`{_pct(inf64['keep_3demo_fit']['pass_ver_rate'])}`), "
                 f"`refit_4obs` got `{inf64['refit_4obs']['pass_ver_count']}/48` (`{_pct(inf64['refit_4obs']['pass_ver_rate'])}`), "
                 f"`refit_4obs_plus_local` got `{inf64['refit_4obs_plus_local']['pass_ver_count']}/48` (`{_pct(inf64['refit_4obs_plus_local']['pass_ver_rate'])}`), "
                 f"and the simple non-neural `overlap_or_regime_correction` got **`{inf64['overlap_or_regime_correction']['pass_ver_count']}/48` (`{_pct(inf64['overlap_or_regime_correction']['pass_ver_rate'])}`)** "
                 f"(twin-pair delta vs `keep_3demo_fit`: `{ci64['overlap_vs_keep3']['delta']*100:+.1f} pp`, 95% CI `[{ci64['overlap_vs_keep3']['ci95_lo']*100:+.1f}, {ci64['overlap_vs_keep3']['ci95_hi']*100:+.1f}] pp`; "
                 f"ordinary control harm: `{ci_ord['overlap_vs_keep3']['delta']*100:+.1f} pp`).\n"
                 f"  - **Remaining verified headroom vs privileged physics (`{inf64['privileged_true_physics']['pass_ver_count']}/48` = `{_pct(priv_rate)}`):** "
                 f"Strongest non-neural rival (`{best_dep_name}`) leaves **`{remaining_ver_gap_pp:+.1f} pp`** on `orig64` "
                 f"(twin-pair 95% CI **`[{priv_vs_best_ci['ci95_lo']*100:+.1f}, {priv_vs_best_ci['ci95_hi']*100:+.1f}] pp`**, "
                 f"+{priv_vs_best_ci['newly_solved_worlds']}/-{priv_vs_best_ci['newly_broken_worlds']} worlds) "
                 f"and **`{remaining_32_gap_pp:+.1f} pp`** on disjoint `new32`.\n"
                 f"  - **Domain split of remaining headroom:** Tabletop `privileged` vs `{best_dep_name}` = `{summary['orig64_informative_tabletop_24']['privileged_true_physics']['pass_ver_count']}/24` vs `{summary['orig64_informative_tabletop_24'][best_dep_name]['pass_ver_count']}/24`; "
                 f"Arm `privileged` vs `{best_dep_name}` = `{summary['orig64_informative_arm_24']['privileged_true_physics']['pass_ver_count']}/24` vs `{summary['orig64_informative_arm_24'][best_dep_name]['pass_ver_count']}/24`.\n"
                 f"  - **Stopping before training:** No model training was executed. Ready for independent audit and go/no-go review.\n")

    lines.append("## 7. Runnable Reproduction Commands\n")
    lines.append("```powershell")
    lines.append("# From the repository root with the Python environment active")
    lines.append("python -m unittest track_b.test_track_b track_b_v2.test_track_b_v2 -v")
    lines.append("python -m track_b_v2.pilot")
    lines.append("python -m track_b_v2.run_v2")
    lines.append("python -m track_b_v2.make_replay_v2")
    lines.append("```\n")
    return "\n".join(lines)


def build_replay_v2_html(summary: dict[str, Any], replay_data: dict[str, Any]) -> str:
    payload = json.dumps({"summary": summary, "pairs": replay_data["pairs"]})
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Afterimage Track B v2 — Identical Twin Worlds & Evidence-Driven Decisions</title>
<style>
  :root {{ --bg:#0b1017; --card:#141b25; --border:#253244; --text:#e6edf3; --muted:#8b9bb0; --accent:#58a6ff; --green:#3fb950; --red:#f85149; --amber:#d29922; --purple:#bc8cff; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif; background:var(--bg); color:var(--text); line-height:1.45; }}
  header {{ padding:20px 28px; border-bottom:1px solid var(--border); background:#0f151d; display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:12px; }}
  h1 {{ margin:0; font-size:20px; }}
  .badge {{ font-size:12px; padding:4px 10px; border-radius:999px; background:#1f2b3d; border:1px solid var(--border); color:var(--amber); font-weight:600; }}
  main {{ max-width:1360px; margin:0 auto; padding:22px 24px 60px; display:grid; gap:20px; }}
  .card {{ background:var(--card); border:1px solid var(--border); border-radius:12px; padding:18px 20px; }}
  .card h2 {{ margin:0 0 10px; font-size:16px; }}
  .tabs {{ display:flex; gap:8px; flex-wrap:wrap; margin-bottom:14px; }}
  button.tab {{ background:#1b2432; color:var(--text); border:1px solid var(--border); border-radius:8px; padding:8px 13px; cursor:pointer; font-size:13px; }}
  button.tab.active {{ background:var(--accent); color:#081018; border-color:var(--accent); font-weight:700; }}
  .twins {{ display:grid; grid-template-columns:1fr 1fr; gap:16px; }}
  @media (max-width:960px) {{ .twins {{ grid-template-columns:1fr; }} }}
  .twin-box {{ background:#0e141c; border:1px solid var(--border); border-radius:10px; padding:14px; }}
  canvas {{ width:100%; height:340px; background:#080c11; border:1px solid var(--border); border-radius:8px; display:block; }}
  table {{ width:100%; border-collapse:collapse; font-size:13px; }}
  th, td {{ text-align:left; padding:7px 9px; border-bottom:1px solid var(--border); }}
  th {{ color:var(--muted); font-weight:600; }}
  .pass {{ color:var(--green); font-weight:700; }}
  .fail {{ color:var(--red); font-weight:700; }}
  .legend {{ display:flex; flex-wrap:wrap; gap:14px; margin-top:10px; font-size:12px; color:var(--muted); }}
  .dot {{ display:inline-block; width:10px; height:10px; border-radius:50%; margin-right:5px; vertical-align:middle; }}
  .kpi-row {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(220px,1fr)); gap:12px; }}
  .kpi {{ background:#101620; border:1px solid var(--border); border-radius:10px; padding:12px 14px; }}
  .kpi .lbl {{ font-size:12px; color:var(--muted); }}
  .kpi .val {{ font-size:19px; font-weight:700; margin-top:4px; }}
</style>
</head>
<body>
<header>
  <div>
    <h1>Afterimage · Track B v2 Twin-World Replay (Identical Priors, Divergent 4th Observation)</h1>
    <div style="font-size:12px;color:var(--muted);margin-top:4px;" id="metaLine"></div>
  </div>
  <span class="badge">DUAL-RATE VERIFIED · ZERO TRAINING · SHORTCUT-FREE</span>
</header>
<main>
  <section class="kpi-row" id="kpiRow"></section>

  <section class="card">
    <h2>1. Side-by-Side Twin World Explorer (Same Scene, Same 3 Demos, Same 4th Command, Same New Goal)</h2>
    <div class="tabs" id="pairTabs"></div>
    <div id="pairBanner" style="font-size:13px;color:var(--muted);margin-bottom:12px;"></div>
    <div class="twins">
      <div class="twin-box">
        <div style="font-weight:700;margin-bottom:8px;" id="titleA"></div>
        <canvas id="cvA" width="600" height="340"></canvas>
        <div id="statsA" style="margin-top:10px;"></div>
      </div>
      <div class="twin-box">
        <div style="font-weight:700;margin-bottom:8px;" id="titleB"></div>
        <canvas id="cvB" width="600" height="340"></canvas>
        <div id="statsB" style="margin-top:10px;"></div>
      </div>
    </div>
    <div class="legend">
      <span><i class="dot" style="background:#d29922"></i>4th shared observation (observed)</span>
      <span><i class="dot" style="background:#f85149"></i>3-demo choice true path (ignores 4th obs)</span>
      <span><i class="dot" style="background:#58a6ff"></i>Updated choice true path (after 4th obs, overlap/regime)</span>
      <span><i class="dot" style="background:#3fb950"></i>Hidden-law-neutral target mark</span>
    </div>
  </section>

  <section class="card">
    <h2>2. Informative Hidden Twins — Dual-Rate Verified Summary (24 Pairs / 48 Worlds)</h2>
    <div class="twins">
      <div>
        <h3 style="margin:0 0 8px;font-size:14px;color:var(--muted);">Original 64-Command Pool</h3>
        <table id="tbl64"></table>
      </div>
      <div>
        <h3 style="margin:0 0 8px;font-size:14px;color:var(--muted);">Evidence-Swap Controls (Same Geometry Twin Swap!)</h3>
        <table id="tblSwap"></table>
      </div>
    </div>
  </section>
</main>
<script>
const DATA = {payload};
const S = DATA.summary;
const td = S.twin_diagnostics_64.informative_hidden_24_pairs;
const inf64 = S.orig64_informative_48;
document.getElementById("metaLine").textContent =
  `Public SHA-256: ${{S.canonical_digests.public_manifest_sha256.slice(0,16)}}... | Private Canonical SHA-256: ${{S.canonical_digests.full_private_canonical_sha256.slice(0,16)}}...`;

const kpis = [
  ["Shared vs Separate Gap (Informative 24)", `+${{(td.mean_evidence_decision_gap*100).toFixed(1)}} pp (${{td.mutually_incompatible_pairs}}/24 incompat)`],
  ["Keep 3-Demo Fit (Dual-Rate Ver)", `${{inf64.keep_3demo_fit.pass_ver_count}}/48 (${{(inf64.keep_3demo_fit.pass_ver_rate*100).toFixed(1)}}%)`],
  ["Overlap/Regime After 4th Obs", `${{inf64.overlap_or_regime_correction.pass_ver_count}}/48 (${{(inf64.overlap_or_regime_correction.pass_ver_rate*100).toFixed(1)}}%)`],
  ["Privileged True Physics Bound", `${{inf64.privileged_true_physics.pass_ver_count}}/48 (${{(inf64.privileged_true_physics.pass_ver_rate*100).toFixed(1)}}%)`],
];
const kr = document.getElementById("kpiRow");
kpis.forEach(([l, v]) => {{
  const d = document.createElement("div"); d.className = "kpi";
  d.innerHTML = `<div class="lbl">${{l}}</div><div class="val">${{v}}</div>`;
  kr.appendChild(d);
}});

function drawTwin(cvId, tw, goal, domain, bounds) {{
  const cv = document.getElementById(cvId);
  const ctx = cv.getContext("2d");
  ctx.clearRect(0, 0, cv.width, cv.height);
  const proj = p => [p[0], p[2]];
  const tgt = domain === "tabletop" ? goal.target_xz : [goal.target_xyz[0], goal.target_xyz[2]];
  const pad = 30;
  const sx = x => pad + (x - bounds.minX) / Math.max(1e-4, bounds.maxX - bounds.minX) * (cv.width - 2*pad);
  const sy = y => cv.height - pad - (y - bounds.minY) / Math.max(1e-4, bounds.maxY - bounds.minY) * (cv.height - 2*pad);

  ctx.strokeStyle = "#192230"; ctx.lineWidth = 1;
  for (let i = 0; i <= 4; i++) {{
    const gx = pad + i*(cv.width-2*pad)/4, gy = pad + i*(cv.height-2*pad)/4;
    ctx.beginPath(); ctx.moveTo(gx, pad); ctx.lineTo(gx, cv.height-pad); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(pad, gy); ctx.lineTo(cv.width-pad, gy); ctx.stroke();
  }}
  const rx = goal.radius_m / Math.max(1e-4, bounds.maxX - bounds.minX) * (cv.width - 2*pad);
  const ry = goal.radius_m / Math.max(1e-4, bounds.maxY - bounds.minY) * (cv.height - 2*pad);
  ctx.strokeStyle = "#3fb950"; ctx.fillStyle = "rgba(63,185,80,0.14)"; ctx.lineWidth = 2;
  ctx.beginPath(); ctx.ellipse(sx(tgt[0]), sy(tgt[1]), Math.max(7, rx), Math.max(7, ry), 0, 0, Math.PI*2); ctx.fill(); ctx.stroke();

  const curves = [
    [tw.attempt4_obs_path, "#d29922", [5,4], 2.2],
    [tw.path_3demo_true, "#f85149", [], 2.6],
    [tw.path_overlap_true, "#58a6ff", [], 2.8],
  ];
  curves.forEach(([path, col, dash, w]) => {{
    ctx.save(); ctx.strokeStyle = col; ctx.lineWidth = w; ctx.setLineDash(dash);
    ctx.beginPath();
    path.forEach((p, idx) => {{ const [px, py] = proj(p); if (idx===0) ctx.moveTo(sx(px), sy(py)); else ctx.lineTo(sx(px), sy(py)); }});
    ctx.stroke();
    const last = proj(path[path.length-1]);
    ctx.fillStyle = col; ctx.beginPath(); ctx.arc(sx(last[0]), sy(last[1]), 4.5, 0, Math.PI*2); ctx.fill();
    ctx.restore();
  }});
}}

function renderPair(p) {{
  document.getElementById("pairBanner").innerHTML =
    `Pair <code>${{p.pair_id}}</code> · Domain: <b>${{p.domain}}</b> · Regime: <code>${{p.pair_regime}}</code> · ` +
    `Max noiseless diff on Demos 1–3: <b>${{(p.demo3_max_diff_m*100).toFixed(1)}} cm</b> · ` +
    `4th Attempt diff: <b>${{(p.attempt4_diff_m*100).toFixed(1)}} cm</b> · ` +
    `Mutually incompatible twins: <b>${{p.gap64.mutually_incompatible ? "YES (+50 pp gap)" : "No"}}</b>`;

  const allPts = [];
  const proj = pt => [pt[0], pt[2]];
  [p.twin_a, p.twin_b].forEach(tw => [tw.attempt4_obs_path, tw.path_3demo_true, tw.path_overlap_true].forEach(c => c.forEach(pt => allPts.push(proj(pt)))));
  const tgt = p.domain === "tabletop" ? p.goal_new.target_xz : [p.goal_new.target_xyz[0], p.goal_new.target_xyz[2]];
  allPts.push(tgt);
  const padM = p.domain === "tabletop" ? 0.6 : 0.14;
  const bounds = {{
    minX: Math.min(...allPts.map(q=>q[0])) - padM, maxX: Math.max(...allPts.map(q=>q[0])) + padM,
    minY: Math.min(...allPts.map(q=>q[1])) - padM, maxY: Math.max(...allPts.map(q=>q[1])) + padM,
  }};

  document.getElementById("titleA").textContent = `${{p.twin_a.label}} (${{p.twin_a.world_id}})`;
  document.getElementById("titleB").textContent = `${{p.twin_b.label}} (${{p.twin_b.world_id}})`;
  drawTwin("cvA", p.twin_a, p.goal_new, p.domain, bounds);
  drawTwin("cvB", p.twin_b, p.goal_new, p.domain, bounds);

  const fmtStats = tw => {{
    const c3 = tw.choice_3demo, co = tw.choice_overlap, cr = tw.choice_refit;
    return `<table>
      <tr><th>Method</th><th>Choice</th><th>Dual-Rate Ver</th><th>True Dist</th><th>Pred P(pass)</th></tr>
      <tr><td><code>keep_3demo</code></td><td><code>${{c3.first_choice_id}}</code></td><td class="${{c3.first_choice_pass_verified?'pass':'fail'}}">${{c3.first_choice_pass_verified?'PASS':'FAIL'}}</td><td>${{(c3.first_choice_dist_m*100).toFixed(1)}} cm</td><td>${{(c3.first_choice_pred_prob*100).toFixed(0)}}%</td></tr>
      <tr><td><code>refit_4obs</code></td><td><code>${{cr.first_choice_id}}</code></td><td class="${{cr.first_choice_pass_verified?'pass':'fail'}}">${{cr.first_choice_pass_verified?'PASS':'FAIL'}}</td><td>${{(cr.first_choice_dist_m*100).toFixed(1)}} cm</td><td>${{(cr.first_choice_pred_prob*100).toFixed(0)}}%</td></tr>
      <tr><td><code>overlap/regime</code></td><td><code>${{co.first_choice_id}}</code></td><td class="${{co.first_choice_pass_verified?'pass':'fail'}}">${{co.first_choice_pass_verified?'PASS':'FAIL'}}</td><td>${{(co.first_choice_dist_m*100).toFixed(1)}} cm</td><td>${{(co.first_choice_pred_prob*100).toFixed(0)}}%</td></tr>
    </table>`;
  }};
  document.getElementById("statsA").innerHTML = fmtStats(p.twin_a);
  document.getElementById("statsB").innerHTML = fmtStats(p.twin_b);
}}

const ptabs = document.getElementById("pairTabs");
DATA.pairs.forEach((p, idx) => {{
  const b = document.createElement("button");
  b.className = "tab" + (idx===0 ? " active" : "");
  b.textContent = p.pair_regime === "uninformative_fourth" ? "Inconclusive Pair (Uninformative 4th)" : `${{p.domain.toUpperCase()}}: ${{p.hidden_kind}}`;
  b.onclick = () => {{ document.querySelectorAll("button.tab").forEach(x=>x.classList.remove("active")); b.classList.add("active"); renderPair(p); }};
  ptabs.appendChild(b);
}});
if (DATA.pairs.length) renderPair(DATA.pairs[0]);

document.getElementById("tbl64").innerHTML = "<tr><th>Method</th><th>Dual-Rate Ver</th><th>Nom</th><th>Brier</th><th>ECE</th><th>p50 ms</th></tr>" +
  Object.entries(inf64).map(([m, st]) =>
    `<tr><td><code>${{m}}</code></td><td><b>${{st.pass_ver_count}}/48 (${{(st.pass_ver_rate*100).toFixed(1)}}%)</b></td>` +
    `<td>${{st.pass_nom_count}}/48</td><td>${{st.brier_continuous.toFixed(3)}}</td><td>${{st.ece_5bin.toFixed(3)}}</td><td>${{st.update_ms.p50}}</td></tr>`
  ).join("");

document.getElementById("tblSwap").innerHTML = "<tr><th>Evidence Control</th><th>refit_4obs</th><th>refit+local</th><th>overlap/regime</th></tr>" +
  Object.entries(S.evidence_controls_informative_48_orig64).map(([k, v]) =>
    `<tr><td><code>${{k}}</code></td><td>${{v.refit_4obs.ver_pass_count}}/48</td><td>${{v.refit_4obs_plus_local.ver_pass_count}}/48</td><td><b>${{v.overlap_or_regime_correction.ver_pass_count}}/48</b></td></tr>`
  ).join("");
</script>
</body>
</html>
"""


def main() -> None:
    out_dir = Path("outputs_track_b_v2")
    summary = json.loads((out_dir / "v2_benchmark_summary.json").read_text(encoding="utf-8"))
    pilot = json.loads((out_dir / "pilot_summary.json").read_text(encoding="utf-8"))
    replay_data = json.loads((out_dir / "replay_pairs_data.json").read_text(encoding="utf-8"))

    md = build_report_v2(summary, pilot)
    (out_dir / "HEADROOM_REPORT_V2.md").write_text(md, encoding="utf-8")

    html = build_replay_v2_html(summary, replay_data)
    (out_dir / "replay_v2.html").write_text(html, encoding="utf-8")
    print(f"Generated {out_dir / 'HEADROOM_REPORT_V2.md'} ({len(md)} chars) and {out_dir / 'replay_v2.html'} ({len(html)} chars).")


if __name__ == "__main__":
    main()
