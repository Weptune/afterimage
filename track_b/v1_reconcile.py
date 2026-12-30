"""Track B Commit 1: Reconcile v1 results, dual-rate feasibility, 3-vs-4 obs delta, and exact refresh bound.

Preserves outputs_track_b/ (v1) completely immutable and writes reconciled evidence to:
  outputs_track_b_v2/v1_reconciliation/
"""
from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from .evaluator import HiddenWorldEvaluator, score_trajectory_on_goal
from .manifest import build_frozen_manifest
from .rapier_client import RapierTabletopBridge
from .real_audit import run_real_audit
from .rivals import (
    FiniteDifferenceRevisionBank,
    _sim_batch,
    apply_local_residual_correction,
    fit_extended,
    rank_candidates_for_goal,
)


def _rank_key(sc: dict[str, Any], action_id: str) -> tuple[int, float, str]:
    return (0 if sc["pass"] else 1, float(sc["loss"]), action_id)


def compute_exact_refresh_bound(
    domain: str,
    linear_rows: list[dict[str, Any]],
    fresh_rows: list[dict[str, Any]],
    action_ids: list[str],
    goal: dict[str, Any],
    k_budget: int,
    true_pass_nom: dict[str, bool],
    true_pass_ver: dict[str, bool],
) -> dict[str, Any]:
    """Exact best-attainable top-1 solve at budget k_budget choosing per-action between linear and fresh forecasts.

    For each candidate winner w and variant v in {0 (linear), 1 (fresh)}:
      - Count rivals r != w that MUST switch to fresh (linear beats w, fresh loses to w)
      - Count rivals r != w that CAN switch to fresh without beating w (fresh loses to w)
      - Reject if any rival beats w under BOTH variants.
      - Check whether required refresh count interval [min_req, max_allow] contains k_budget.
    Uses exact (0 if pass else 1, loss, action_id) tie order.
    """
    n = len(action_ids)
    keys_lin = [_rank_key(score_trajectory_on_goal(domain, linear_rows[i], goal), action_ids[i]) for i in range(n)]
    keys_fre = [_rank_key(score_trajectory_on_goal(domain, fresh_rows[i], goal), action_ids[i]) for i in range(n)]

    achievable_winners: set[str] = set()
    for w in range(n):
        for v_w in (0, 1):  # 0 = keep linear for w, 1 = refresh w
            k_w = keys_fre[w] if v_w == 1 else keys_lin[w]
            min_ref = v_w
            max_ref = v_w
            possible = True
            for r in range(n):
                if r == w:
                    continue
                lin_beats_w = keys_lin[r] < k_w
                fre_beats_w = keys_fre[r] < k_w
                if lin_beats_w and fre_beats_w:
                    possible = False
                    break
                elif lin_beats_w and not fre_beats_w:
                    # Rival MUST be refreshed so it doesn't outrank w
                    min_ref += 1
                    max_ref += 1
                elif not lin_beats_w and not fre_beats_w:
                    # Rival CAN be kept or refreshed without outranking w
                    max_ref += 1
                else:
                    # Rival MUST stay linear (not refreshed)
                    pass
            if possible and min_ref <= k_budget <= max_ref:
                achievable_winners.add(action_ids[w])

    return {
        "achievable_winner_count": len(achievable_winners),
        "achievable_winners": sorted(achievable_winners),
        "best_nom_pass": any(true_pass_nom[aid] for aid in achievable_winners),
        "best_ver_pass": any(true_pass_ver[aid] for aid in achievable_winners),
    }


def _check_dual_rate_pool(
    ev: HiddenWorldEvaluator,
    actions: list[list[float]],
    action_ids: list[str],
    goal: dict[str, Any],
) -> dict[str, Any]:
    """Check EVERY nominally passing action at the second integration rate for exact dual-rate feasibility."""
    pass_nom: dict[str, bool] = {}
    pass_ver: dict[str, bool] = {}
    for aid, act in zip(action_ids, actions):
        g_nom = ev.grade_candidate(aid, act, goal, verify_dual_rate=False)
        pass_nom[aid] = bool(g_nom["pass_nom"])
        if g_nom["pass_nom"]:
            g_ver = ev.grade_candidate(aid, act, goal, verify_dual_rate=True)
            pass_ver[aid] = bool(g_ver["pass_verified"])
        else:
            pass_ver[aid] = False
    return {
        "nom_feasible": any(pass_nom.values()),
        "dual_rate_feasible": any(pass_ver.values()),
        "nom_passing_count": int(sum(pass_nom.values())),
        "dual_rate_passing_count": int(sum(pass_ver.values())),
        "pass_nom_by_id": pass_nom,
        "pass_ver_by_id": pass_ver,
    }


def main() -> None:
    t0 = time.perf_counter()
    out_dir = Path("outputs_track_b_v2/v1_reconciliation")
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = build_frozen_manifest()
    worlds = manifest["worlds"]
    worlds_by_id = {w["world_id"]: w for w in worlds}

    # 1. Load saved v1 rows (strictly read-only!)
    v1_rows = [
        json.loads(line)
        for line in Path("outputs_track_b/per_request_rows.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    feas_64: dict[str, dict[str, Any]] = {}
    feas_16: dict[str, dict[str, Any]] = {}
    delta_3v4_rows: list[dict[str, Any]] = []
    exact_refresh_rows: list[dict[str, Any]] = []
    signal_diag: list[dict[str, Any]] = []

    with RapierTabletopBridge() as rapier:
        for idx, w in enumerate(worlds, 1):
            wid = w["world_id"]
            dom = w["domain"]
            rp = rapier if dom == "tabletop" else None
            ev = HiddenWorldEvaluator(w, pool_size=64, rapier=rp)
            pub = ev.get_public_bundle()
            nom = pub["nominal_world"]
            acts64 = pub["action_pool"]
            aids64 = pub["action_ids"]
            demos3 = pub["demos"]

            # Pre-evidence FD bank (matches v1 exactly)
            anchor_params = (
                {"friction_scale": 1.0, "bounce_scale": 1.0, "drag_add": 0.0, "ax": 0.0, "az": 0.0}
                if dom == "tabletop"
                else {"delay_s": 0.0, "ts0": 1.0, "ts1": 1.0, "ts2": 1.0, "kp_scale": 1.0}
            )
            bank = FiniteDifferenceRevisionBank(dom, nom, anchor_params, acts64, aids64, rapier=rp)
            ev.commit_pre_evidence_forecasts("v1_rec", {aid: r["end_pos"] for aid, r in zip(aids64, bank.anchor_rows)})
            attempt4 = ev.reveal_shared_attempt()
            rev_pkg = ev.reveal_new_goal_and_commands()
            goal = rev_pkg["new_goal"]
            acts16 = rev_pkg["new_commands"]
            aids16 = rev_pkg["new_command_ids"]

            # Exact dual-rate feasibility for BOTH 64-pool and 16-new-commands
            f64 = _check_dual_rate_pool(ev, acts64, aids64, goal)
            f16 = _check_dual_rate_pool(ev, acts16, aids16, goal)
            feas_64[wid] = f64
            feas_16[wid] = f16

            # Noiseless signal-presence diagnostic: demos 1..3 vs nominal and attempt 4 vs nominal
            priv_world = ev.get_privileged_true_world()
            demo_acts = [d["action"] for d in demos3]
            nom_d, _ = _sim_batch(dom, nom, demo_acts + [attempt4["action"]], rp)
            tru_d, _ = _sim_batch(dom, priv_world, demo_acts + [attempt4["action"]], rp)
            d_diffs = [
                float(np.max(np.linalg.norm(np.asarray(nr["actor_path"]) - np.asarray(tr["actor_path"]), axis=1)))
                for nr, tr in zip(nom_d[:3], tru_d[:3])
            ]
            att_diff = float(np.max(np.linalg.norm(np.asarray(nom_d[3]["actor_path"]) - np.asarray(tru_d[3]["actor_path"]), axis=1)))
            signal_diag.append({
                "world_id": wid,
                "split_group": w["split_group"],
                "mechanism_family": w["mechanism_family"],
                "unmodeled": bool(w["observably_distinguishable"] and not w["can_extended_baseline_model"]),
                "max_demo3_noiseless_diff_m": round(max(d_diffs), 5),
                "attempt4_noiseless_diff_m": round(att_diff, 5),
                "demo3_has_signal": max(d_diffs) > 1e-4,
                "attempt4_has_signal": att_diff > 1e-4,
            })

            # Paired 3-demo fit vs 4-obs fit on identical revised goal (both 64-pool and 16-new-commands!)
            fit3 = fit_extended(dom, nom, demos3, rapier=rp)
            fit4 = fit_extended(dom, nom, demos3 + [attempt4], rapier=rp)

            rows64_f3, _ = _sim_batch(dom, fit3["world"], acts64, rp)
            rows64_l3, _ = apply_local_residual_correction(dom, rows64_f3, acts64, demos3, fit3["per_obs_rows"])
            rows64_f4, _ = _sim_batch(dom, fit4["world"], acts64, rp)
            rows64_l4, _ = apply_local_residual_correction(dom, rows64_f4, acts64, demos3 + [attempt4], fit4["per_obs_rows"])

            rows16_f3, _ = _sim_batch(dom, fit3["world"], acts16, rp)
            rows16_l3, _ = apply_local_residual_correction(dom, rows16_f3, acts16, demos3, fit3["per_obs_rows"])
            rows16_f4, _ = _sim_batch(dom, fit4["world"], acts16, rp)
            rows16_l4, _ = apply_local_residual_correction(dom, rows16_f4, acts16, demos3 + [attempt4], fit4["per_obs_rows"])

            def _ver(rows, aids, pass_ver_map):
                rk = rank_candidates_for_goal(dom, rows, aids, goal)
                return rk["first_choice_id"], bool(pass_ver_map[rk["first_choice_id"]])

            c64_f3, p64_f3 = _ver(rows64_f3, aids64, f64["pass_ver_by_id"])
            c64_f4, p64_f4 = _ver(rows64_f4, aids64, f64["pass_ver_by_id"])
            c64_l3, p64_l3 = _ver(rows64_l3, aids64, f64["pass_ver_by_id"])
            c64_l4, p64_l4 = _ver(rows64_l4, aids64, f64["pass_ver_by_id"])

            c16_f3, p16_f3 = _ver(rows16_f3, aids16, f16["pass_ver_by_id"])
            c16_f4, p16_f4 = _ver(rows16_f4, aids16, f16["pass_ver_by_id"])
            c16_l3, p16_l3 = _ver(rows16_l3, aids16, f16["pass_ver_by_id"])
            c16_l4, p16_l4 = _ver(rows16_l4, aids16, f16["pass_ver_by_id"])

            delta_3v4_rows.append({
                "world_id": wid,
                "orig64_refit": {"p3": p64_f3, "p4": p64_f4, "changed": c64_f3 != c64_f4},
                "orig64_local": {"p3": p64_l3, "p4": p64_l4, "changed": c64_l3 != c64_l4},
                "new16_refit": {"p3": p16_f3, "p4": p16_f4, "changed": c16_f3 != c16_f4},
                "new16_local": {"p3": p16_l3, "p4": p16_l4, "changed": c16_l3 != c16_l4},
            })

            # Exact refresh bound at guard's refresh budget K
            rev = bank.revise(fit4["world"], fit4["params"], obs_residual_m=fit4["fit_rmse_m"])
            rk_guard = rank_candidates_for_goal(dom, rev["guarded_rows"], aids64, goal)
            exact_b = compute_exact_refresh_bound(
                dom, rev["linear_rows"], rows64_f4, aids64, goal,
                rev["refresh_count"], f64["pass_nom_by_id"], f64["pass_ver_by_id"]
            )
            exact_refresh_rows.append({
                "world_id": wid,
                "k_budget": rev["refresh_count"],
                "guard_nom_pass": bool(f64["pass_nom_by_id"][rk_guard["first_choice_id"]]),
                "guard_ver_pass": bool(f64["pass_ver_by_id"][rk_guard["first_choice_id"]]),
                **exact_b,
            })

    # 2. Export fixed JSONL rows with variant-specific nominal & dual-rate feasibility labels!
    fixed_rows_path = out_dir / "per_request_rows_fixed.jsonl"
    mislabeled_new_rows = 0
    with fixed_rows_path.open("w", encoding="utf-8") as fh:
        for row in v1_rows:
            wid = row["world_id"]
            cg = row["command_group"]
            fobj = feas_64[wid] if cg == "previously_forecast_64" else feas_16[wid]
            old_label = bool(row.get("pool_solvable", False))
            if cg == "genuinely_new_16" and old_label != fobj["nom_feasible"]:
                mislabeled_new_rows += 1
            fixed = dict(row)
            fixed["pool_solvable_nom"] = fobj["nom_feasible"]
            fixed["pool_solvable_dual_rate"] = fobj["dual_rate_feasible"]
            fixed["pool_solvable"] = fobj["nom_feasible"]  # corrected variant-specific label
            fh.write(json.dumps(fixed) + "\n")

    # 3. Recount v1 saved rows by subset for BOTH nominal and dual-rate verified!
    def _recount(cg: str, pred_fn) -> dict[str, Any]:
        wids = [w["world_id"] for w in worlds if pred_fn(w)]
        fmap = feas_64 if cg == "previously_forecast_64" else feas_16
        sub_rows = [r for r in v1_rows if r["command_group"] == cg and r["world_id"] in set(wids)]
        by_m: dict[str, dict[str, int]] = defaultdict(lambda: {"nom": 0, "ver": 0, "n": 0})
        for r in sub_rows:
            m = r["method"]
            by_m[m]["n"] += 1
            by_m[m]["nom"] += int(r["first_choice_pass_nom"])
            by_m[m]["ver"] += int(r["first_choice_pass_verified"])
        return {
            "n_worlds": len(wids),
            "nominal_feasible": int(sum(fmap[w]["nom_feasible"] for w in wids)),
            "dual_rate_feasible": int(sum(fmap[w]["dual_rate_feasible"] for w in wids)),
            "methods": dict(by_m),
        }

    recounts = {
        "orig64_all52": _recount("previously_forecast_64", lambda w: True),
        "orig64_unmodeled28": _recount("previously_forecast_64", lambda w: w["observably_distinguishable"] and not w["can_extended_baseline_model"]),
        "orig64_in_family8": _recount("previously_forecast_64", lambda w: w["split_group"] == "dev_in_family_mech"),
        "orig64_heldout_labeled20": _recount("previously_forecast_64", lambda w: w["split_group"] == "dev_heldout_mech"),
        "new16_all52": _recount("genuinely_new_16", lambda w: True),
        "new16_heldout_labeled20": _recount("genuinely_new_16", lambda w: w["split_group"] == "dev_heldout_mech"),
    }

    # Summarize 3-vs-4 obs
    delta_summary = {}
    for k in ("orig64_refit", "orig64_local", "new16_refit", "new16_local"):
        p3 = sum(r[k]["p3"] for r in delta_3v4_rows)
        p4 = sum(r[k]["p4"] for r in delta_3v4_rows)
        ns = sum(r[k]["p4"] and not r[k]["p3"] for r in delta_3v4_rows)
        nb = sum(r[k]["p3"] and not r[k]["p4"] for r in delta_3v4_rows)
        ch = sum(r[k]["changed"] for r in delta_3v4_rows)
        delta_summary[k] = {"three_demos": p3, "after_shared_attempt": p4, "newly_solved": ns, "newly_broken": nb, "changed_choice": ch}

    # Summarize exact refresh bound
    exact_refresh_summary = {
        "n_worlds": len(exact_refresh_rows),
        "single_possible_winner_worlds": int(sum(r["achievable_winner_count"] == 1 for r in exact_refresh_rows)),
        "guard_nom_pass": int(sum(r["guard_nom_pass"] for r in exact_refresh_rows)),
        "exact_bound_nom_pass": int(sum(r["best_nom_pass"] for r in exact_refresh_rows)),
        "guard_ver_pass": int(sum(r["guard_ver_pass"] for r in exact_refresh_rows)),
        "exact_bound_ver_pass": int(sum(r["best_ver_pass"] for r in exact_refresh_rows)),
    }

    # Corrected real audit
    real_v2 = run_real_audit()
    (out_dir / "real_audit_v2.json").write_text(json.dumps(real_v2, indent=2), encoding="utf-8")

    # Velocity-threshold bounce dual-rate preservation check
    vtb_worlds = [
        {
            "world_id": w["world_id"],
            "nom_feasible_64": feas_64[w["world_id"]]["nom_feasible"],
            "dual_rate_feasible_64": feas_64[w["world_id"]]["dual_rate_feasible"],
        }
        for w in worlds if w["mechanism_family"] == "velocity_threshold_bounce"
    ]

    summary = {
        "schema_version": "track_b_v1_reconciliation_v1",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "mislabeled_new_command_rows_fixed": mislabeled_new_rows,
        "recounts": recounts,
        "three_vs_four_obs_verified": delta_summary,
        "signal_presence": {
            "unmodeled_demo3_with_signal": int(sum(s["demo3_has_signal"] for s in signal_diag if s["unmodeled"])),
            "unmodeled_attempt4_without_signal": int(sum(not s["attempt4_has_signal"] for s in signal_diag if s["unmodeled"])),
            "ambiguous_zero_signal_all4": int(sum(not s["demo3_has_signal"] and not s["attempt4_has_signal"] for s in signal_diag if s["split_group"] == "dev_ambiguous_control")),
        },
        "exact_refresh_bound": exact_refresh_summary,
        "velocity_threshold_bounce_preserved": vtb_worlds,
        "real_recordings_corrected": {
            "pushing_corrected_0_spread_mm": real_v2["real_planar_pushing"]["mix_split_scores"]["corrected@0"]["predicted_spread_mean_mm"],
            "pushing_corrected_3_spread_mm": real_v2["real_planar_pushing"]["mix_split_scores"]["corrected@3"]["predicted_spread_mean_mm"],
            "pushing_corrected_0_true_regret_mm": real_v2["real_planar_pushing"]["mix_split_scores"]["corrected@0"]["planning_regret_mm"],
            "pushing_corrected_3_true_regret_mm": real_v2["real_planar_pushing"]["mix_split_scores"]["corrected@3"]["planning_regret_mm"],
            "so100_strict_earlier_completed_episode_queries": real_v2["real_arm_so100"]["causal_ordering_audit"]["strictly_earlier_completed_episode_3shot_queries"],
            "so100_same_ep_unverified_clip_end_queries": real_v2["real_arm_so100"]["causal_ordering_audit"]["same_episode_unverified_clip_end_queries"],
            "so100_arm_regret_available": False,
        },
    }
    (out_dir / "v1_reconciliation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Write concise V1_RECONCILIATION.md
    md = [
        "# Track B v1 Reconciliation (Commit 1)\n",
        f"- Fixed `{mislabeled_new_rows}` mislabeled new-command rows in `per_request_rows_fixed.jsonl` (preserving all 52 worlds including the 4 `velocity_threshold_bounce` worlds with `0/4` dual-rate solves).\n",
        "## 1. Dual-Rate Feasibility & Recounted Verified Success\n",
        "| Subset | Nom Feasible | Dual-Rate Feasible | Refit Verified | Local Verified | Privileged Verified |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for k, r in recounts.items():
        m = r["methods"]
        md.append(
            f"| `{k}` (n={r['n_worlds']}) | {r['nominal_feasible']} | {r['dual_rate_feasible']} "
            f"| {m['fresh_refit_extended']['ver']} | {m['retry_refit_plus_local']['ver']} | {m['privileged_true_physics']['ver']} |"
        )
    md.extend([
        "\n## 2. Paired 3-Demo vs 4-Observation (Dual-Rate Verified, n=52)\n",
        "| Variant | 3 Demos | After Shared Attempt (4 Obs) | Newly Solved / Broken | Changed Choice |",
        "|---|---:|---:|---:|---:|",
    ])
    for k, d in delta_summary.items():
        md.append(f"| `{k}` | {d['three_demos']} | {d['after_shared_attempt']} | {d['newly_solved']} / {d['newly_broken']} | {d['changed_choice']} |")
    md.extend([
        f"\n- Signal presence: `{summary['signal_presence']['unmodeled_demo3_with_signal']}/28` unmodeled worlds already showed noiseless path difference in demos 1–3; `{summary['signal_presence']['unmodeled_attempt4_without_signal']}/28` had zero noiseless difference on the 4th attempt; `{summary['signal_presence']['ambiguous_zero_signal_all4']}/8` ambiguous controls had zero signal across all 4.\n",
        "## 3. Exact Refresh Upper Bound (Matched per-world K)\n",
        f"- Worlds with only 1 achievable winner: `{exact_refresh_summary['single_possible_winner_worlds']}/52`",
        f"- Nominal: exact bound `{exact_refresh_summary['exact_bound_nom_pass']}/52` vs guard `{exact_refresh_summary['guard_nom_pass']}/52`",
        f"- Dual-rate verified: exact bound `{exact_refresh_summary['exact_bound_ver_pass']}/52` vs guard `{exact_refresh_summary['guard_ver_pass']}/52`\n",
        "## 4. Real Recordings Schema & Chronology Corrections\n",
        f"- **MIT Pushing:** Field 10 of `rows.json.xz` is predictive spread (`{summary['real_recordings_corrected']['pushing_corrected_0_spread_mm']} -> {summary['real_recordings_corrected']['pushing_corrected_3_spread_mm']} mm`); true planning regret from `summary.json` is **`{summary['real_recordings_corrected']['pushing_corrected_0_true_regret_mm']} -> {summary['real_recordings_corrected']['pushing_corrected_3_true_regret_mm']} mm`**.",
        f"- **SO-100 / SO-101:** Arm planning regret is unavailable. Requiring strictly earlier completed episodes (`d_ep < q_ep` in same recording, because clip end frames are omitted from `manifest.json.xz`) retains `{summary['real_recordings_corrected']['so100_strict_earlier_completed_episode_queries']}/6059` queries (`{summary['real_recordings_corrected']['so100_same_ep_unverified_clip_end_queries']}` same-episode queries have unverified clip end times and are kept separate).\n",
    ])
    (out_dir / "V1_RECONCILIATION.md").write_text("\n".join(md), encoding="utf-8")
    print(f"Wrote v1 reconciliation in {summary['elapsed_s']}s. Fixed {mislabeled_new_rows} mislabeled new-command rows.")
    print("3-vs-4 obs:", delta_summary)
    print("Exact refresh bound:", exact_refresh_summary)
    print("Recounts orig64_unmodeled28:", recounts["orig64_unmodeled28"])
    print("Recounts orig64_heldout20:", recounts["orig64_heldout_labeled20"])


if __name__ == "__main__":
    main()
