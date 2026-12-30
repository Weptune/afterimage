"""Reproduce Codex's scalar motor-limit comparison on v2 arm pairs AND benchmark fast coarse-to-fine + reuse.

Runs strictly in a single process (alternating serial order for honest CPU timings) over all 18 v2 arm pairs (36 worlds):
  - 12 informative_hidden arm pairs (24 worlds: 12 ordinary twins + 12 slipping twins)
  -  2 already_visible arm pairs (4 worlds)
  -  2 ordinary_pair controls (4 worlds)
  -  2 uninformative_fourth controls (4 worlds)

Compares:
  1. keep_3demo_fit
  2. regime_correction (v2 baseline)
  3. exhaustive_motor_limit (Codex torque.py reference, isolated MjModel!)
  4. fast_motor_limit_with_reuse (bounded coarse-to-fine + exact peak-torque forecast reuse)
  5. twin_swapped_fast_limit (opposite twin's 4th observation!)

Measures orig64 update time AND actual new32 simulation time separately!
Writes outputs_track_b_v3/v2_arm_limit_reproduction.json (preserving v1/v2 outputs untouched!).
"""
from __future__ import annotations

import copy
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from track_b.arm_sim import _compiled_arm_model
from track_b.evaluator import trajectory_errors
from track_b.rivals import _sim_batch, fit_extended
from track_b_v2.evaluator import PlannerSessionV2, PrivilegedGraderV2
from track_b_v2.generator import build_frozen_v2_manifest
from track_b_v2.rivals import apply_overlap_or_regime_correction, rank_with_calibration

from .predictors import (
    bind_selection_for_verification,
    fit_arm_motor_limit_exhaustive,
    fit_arm_motor_limit_fast,
    revise_arm_pool_with_reuse,
    simulate_arm_batch_isolated_capped,
    verify_bound_selection,
)


def _p50_p95(vals: list[float]) -> dict[str, float]:
    a = np.asarray(vals, dtype=np.float64)
    return {
        "p50": round(float(np.median(a)), 2),
        "p95": round(float(np.percentile(a, 95)), 2),
        "mean": round(float(np.mean(a)), 2),
    }


def _run_arm_world(
    w: dict[str, Any],
    demos: list[dict[str, Any]],
    att4: dict[str, Any],
    grader: PrivilegedGraderV2,
    alt_order: bool,
) -> dict[str, Any]:
    sess = PlannerSessionV2(w, demos, att4)
    pub = sess.get_initial_bundle()
    nom = pub["nominal_world"]
    acts64 = pub["action_pool"]
    aids64 = pub["action_ids"]
    rev_id = pub["world_revision"]

    # Shared 3-demo fit + pre-attempt forecasts (using isolated simulation!)
    fit3 = fit_extended("arm", nom, pub["demos"])
    fitted_w = fit3["world"]
    pre64 = simulate_arm_batch_isolated_capped(fitted_w, acts64, torque_limit_nm=24.0)
    sess.commit_3demo_forecasts({aid: r["end_pos"] for aid, r in zip(aids64, pre64)})

    fourth = sess.reveal_shared_attempt()
    obs4 = pub["demos"] + [fourth]

    # Run methods in alternating serial order to prevent thermal/cache bias!
    def _do_regime() -> dict[str, Any]:
        t0 = time.perf_counter()
        obs_base = simulate_arm_batch_isolated_capped(fitted_w, [o["action"] for o in obs4], torque_limit_nm=24.0)
        rows64, uncs64 = apply_overlap_or_regime_correction("arm", nom, pre64, acts64, obs4, obs_base)
        upd_ms = (time.perf_counter() - t0) * 1000.0
        return {"rows64": rows64, "uncs64": uncs64, "update64_ms": round(upd_ms, 2), "obs_base": obs_base}

    def _do_exhaustive() -> dict[str, Any]:
        t0 = time.perf_counter()
        f = fit_arm_motor_limit_exhaustive(fitted_w, fourth)
        cap = f["torque_limit_nm"]
        rows64 = copy.deepcopy(pre64) if cap >= 23.95 else simulate_arm_batch_isolated_capped(fitted_w, acts64, torque_limit_nm=cap)
        upd_ms = (time.perf_counter() - t0) * 1000.0
        return {"rows64": rows64, "fit": f, "cap": cap, "update64_ms": round(upd_ms, 2)}

    def _do_fast() -> dict[str, Any]:
        t0 = time.perf_counter()
        f = fit_arm_motor_limit_fast(fitted_w, fourth)
        cap = f["torque_limit_nm"]
        rev = revise_arm_pool_with_reuse(fitted_w, acts64, pre64, cap)
        upd_ms = (time.perf_counter() - t0) * 1000.0
        return {"rows64": rev["rows"], "fit": f, "cap": cap, "rev": rev, "update64_ms": round(upd_ms, 2)}

    if alt_order:
        res_fast = _do_fast()
        res_exh = _do_exhaustive()
        res_reg = _do_regime()
    else:
        res_exh = _do_exhaustive()
        res_fast = _do_fast()
        res_reg = _do_regime()

    sess.commit_4obs_belief_update({"fast_limit": res_fast["cap"], "exh_limit": res_exh["cap"]})
    obj = sess.reveal_new_objective()
    goal = obj["new_goal"]
    acts32 = obj["new_commands"]
    aids32 = obj["new_command_ids"]

    # Measure ACTUAL new32 simulation time separately for each method!
    t_n0 = time.perf_counter()
    new32_3d = simulate_arm_batch_isolated_capped(fitted_w, acts32, torque_limit_nm=24.0)
    ms_new32_3d = (time.perf_counter() - t_n0) * 1000.0

    t_nr = time.perf_counter()
    new32_reg, u32_reg = apply_overlap_or_regime_correction("arm", nom, new32_3d, acts32, obs4, res_reg["obs_base"])
    ms_new32_reg = (time.perf_counter() - t_nr) * 1000.0 + ms_new32_3d

    t_ne = time.perf_counter()
    new32_exh = simulate_arm_batch_isolated_capped(fitted_w, acts32, torque_limit_nm=res_exh["cap"])
    ms_new32_exh = (time.perf_counter() - t_ne) * 1000.0

    t_nf = time.perf_counter()
    new32_fast = simulate_arm_batch_isolated_capped(fitted_w, acts32, torque_limit_nm=res_fast["cap"])
    ms_new32_fast = (time.perf_counter() - t_nf) * 1000.0

    # Assert shared cached MuJoCo model was NEVER mutated!
    cached_m = _compiled_arm_model(*[round(float(x), 4) for x in [nom["l1"], nom["l2"], nom["m1"], nom["m2"], *nom["obstacle"]]])
    assert np.all(cached_m.actuator_ctrlrange[:, 1] == 25.0), "Shared cached MuJoCo model was mutated!"

    # Separate selection from verification with exact bound tickets!
    map64 = dict(zip(aids64, acts64))
    map32 = dict(zip(aids32, acts32))
    true64 = [grader.simulate_true_uncached(a)[0] for a in acts64]
    true32 = [grader.simulate_true_uncached(a)[0] for a in acts32]

    def _grade_pack(rows64, rows32, uncs64=None, uncs32=None):
        rk64 = rank_with_calibration("arm", rows64, aids64, goal, uncs64)
        rk32 = rank_with_calibration("arm", rows32, aids32, goal, uncs32)
        tk64 = bind_selection_for_verification(rk64["first_choice_id"], map64[rk64["first_choice_id"]], rev_id, goal)
        tk32 = bind_selection_for_verification(rk32["first_choice_id"], map32[rk32["first_choice_id"]], rev_id, goal)
        v64 = verify_bound_selection(tk64, rev_id, map64, lambda aid, a, g: grader.grade_committed_action(aid, a, g, verify_dual_rate=True))
        v32 = verify_bound_selection(tk32, rev_id, map32, lambda aid, a, g: grader.grade_committed_action(aid, a, g, verify_dual_rate=True))

        # Mean path & endpoint errors across ALL candidates (mm)
        e64 = [trajectory_errors(pr, tr) for pr, tr in zip(rows64, true64)]
        e32 = [trajectory_errors(pr, tr) for pr, tr in zip(rows32, true32)]
        return {
            "orig64_id": rk64["first_choice_id"],
            "orig64_ver": bool(v64["pass_verified"]),
            "orig64_mean_path_mm": round(float(np.mean([x["path_rmse_m"] for x in e64])) * 1000.0, 2),
            "orig64_mean_end_mm": round(float(np.mean([x["endpoint_err_m"] for x in e64])) * 1000.0, 2),
            "new32_id": rk32["first_choice_id"],
            "new32_ver": bool(v32["pass_verified"]),
            "new32_mean_path_mm": round(float(np.mean([x["path_rmse_m"] for x in e32])) * 1000.0, 2),
            "new32_mean_end_mm": round(float(np.mean([x["endpoint_err_m"] for x in e32])) * 1000.0, 2),
        }

    out_3d = _grade_pack(pre64, new32_3d)
    out_reg = _grade_pack(res_reg["rows64"], new32_reg, res_reg["uncs64"], u32_reg)
    out_exh = _grade_pack(res_exh["rows64"], new32_exh)
    out_fast = _grade_pack(res_fast["rows64"], new32_fast)

    return {
        "world_id": w["world_id"],
        "pair_id": w["pair_id"],
        "twin_slot": w["twin_slot"],
        "pair_regime": w["pair_regime"],
        "hidden_kind": w["hidden_kind"],
        "keep_3demo": {**out_3d, "update64_ms": 0.0, "new32_ms": round(ms_new32_3d, 2)},
        "regime": {**out_reg, "update64_ms": res_reg["update64_ms"], "new32_ms": round(ms_new32_reg, 2)},
        "exhaustive_limit": {
            **out_exh,
            "cap_nm": res_exh["cap"],
            "fit_sims": res_exh["fit"]["fit_sims"],
            "fit_ms": res_exh["fit"]["fit_ms"],
            "update64_ms": res_exh["update64_ms"],
            "new32_ms": round(ms_new32_exh, 2),
        },
        "fast_limit_reuse": {
            **out_fast,
            "cap_nm": res_fast["cap"],
            "fit_sims": res_fast["fit"]["fit_sims"],
            "fit_ms": res_fast["fit"]["fit_ms"],
            "reused_64": res_fast["rev"]["reused_count"],
            "resim_64": res_fast["rev"]["resimulated_count"],
            "update64_ms": res_fast["update64_ms"],
            "new32_ms": round(ms_new32_fast, 2),
        },
    }


def main() -> None:
    t0 = time.perf_counter()
    out_dir = Path("outputs_track_b_v3")
    out_dir.mkdir(parents=True, exist_ok=True)

    _, priv = build_frozen_v2_manifest()
    arm_pairs = [p for p in priv["pairs"] if p["domain"] == "arm"]
    rows: list[dict[str, Any]] = []
    swapped_inf = {"orig64_ver": 0, "new32_ver": 0, "n": 0}

    for pidx, p in enumerate(arm_pairs):
        wa, wb = p["twins"]
        ga, gb = PrivilegedGraderV2(wa), PrivilegedGraderV2(wb)
        da = [ga.observe_action(d, f"demo_{i}", i + 1) for i, d in enumerate(wa["demo_actions"])]
        aa = ga.observe_action(wa["shared_attempt_action"], "shared_attempt", 99)
        db = [gb.observe_action(d, f"demo_{i}", i + 1) for i, d in enumerate(wb["demo_actions"])]
        ab = gb.observe_action(wb["shared_attempt_action"], "shared_attempt", 99)

        ra = _run_arm_world(wa, da, aa, ga, alt_order=(pidx % 2 == 0))
        rb = _run_arm_world(wb, db, ab, gb, alt_order=(pidx % 2 == 1))
        rows.extend([ra, rb])

        # Swapped-history check on informative pairs (grade Twin A's choice on Twin B and vice-versa!)
        if p["pair_regime"] == "informative_hidden":
            map64 = {f"A{i:03d}": a for i, a in enumerate(wa["actions_64"])}
            map32 = {f"N{i:02d}": a for i, a in enumerate(wa["new_commands_32"])}
            for chosen_from, grader_on in ((ra, gb), (rb, ga)):
                id64 = chosen_from["fast_limit_reuse"]["orig64_id"]
                id32 = chosen_from["fast_limit_reuse"]["new32_id"]
                swapped_inf["orig64_ver"] += int(grader_on.grade_committed_action(id64, map64[id64], wa["goal_new"])["pass_verified"])
                swapped_inf["new32_ver"] += int(grader_on.grade_committed_action(id32, map32[id32], wa["goal_new"])["pass_verified"])
                swapped_inf["n"] += 1

    inf = [r for r in rows if r["pair_regime"] == "informative_hidden"]
    inf_slip = [r for r in inf if r["twin_slot"] == "twin_b"]
    inf_ord = [r for r in inf if r["twin_slot"] == "twin_a"]

    def _summ(sub: list[dict[str, Any]], m: str) -> dict[str, Any]:
        return {
            "n": len(sub),
            "orig64_ver": int(sum(r[m]["orig64_ver"] for r in sub)),
            "new32_ver": int(sum(r[m]["new32_ver"] for r in sub)),
            "orig64_mean_path_mm": round(float(np.mean([r[m]["orig64_mean_path_mm"] for r in sub])), 2),
            "orig64_mean_end_mm": round(float(np.mean([r[m]["orig64_mean_end_mm"] for r in sub])), 2),
            "new32_mean_path_mm": round(float(np.mean([r[m]["new32_mean_path_mm"] for r in sub])), 2),
            "new32_mean_end_mm": round(float(np.mean([r[m]["new32_mean_end_mm"] for r in sub])), 2),
            "update64_ms": _p50_p95([r[m]["update64_ms"] for r in sub]),
            "new32_ms": _p50_p95([r[m]["new32_ms"] for r in sub]),
        }

    summary = {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "informative_all_24": {m: _summ(inf, m) for m in ("keep_3demo", "regime", "exhaustive_limit", "fast_limit_reuse")},
        "informative_slipping_12": {m: _summ(inf_slip, m) for m in ("keep_3demo", "regime", "exhaustive_limit", "fast_limit_reuse")},
        "informative_ordinary_12": {m: _summ(inf_ord, m) for m in ("keep_3demo", "regime", "exhaustive_limit", "fast_limit_reuse")},
        "fast_limit_reuse_stats_slipping_12": {
            "mean_fit_sims_exhaustive": round(float(np.mean([r["exhaustive_limit"]["fit_sims"] for r in inf_slip])), 1),
            "mean_fit_sims_fast": round(float(np.mean([r["fast_limit_reuse"]["fit_sims"] for r in inf_slip])), 1),
            "mean_reused_64": round(float(np.mean([r["fast_limit_reuse"]["reused_64"] for r in inf_slip])), 1),
            "mean_resim_64": round(float(np.mean([r["fast_limit_reuse"]["resim_64"] for r in inf_slip])), 1),
        },
        "informative_swapped_fast_limit": swapped_inf,
        "controls_12": {
            reg: {
                m: {"orig64_ver": sum(r[m]["orig64_ver"] for r in rows if r["pair_regime"] == reg),
                    "new32_ver": sum(r[m]["new32_ver"] for r in rows if r["pair_regime"] == reg)}
                for m in ("keep_3demo", "regime", "exhaustive_limit", "fast_limit_reuse")
            }
            for reg in ("already_visible", "ordinary_pair", "uninformative_fourth")
        },
        "rows": rows,
    }
    (out_dir / "v2_arm_limit_reproduction.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"=== V2 Arm Motor-Limit Reproduction & Fast Optimization ({summary['elapsed_s']}s) ===")
    for m in ("keep_3demo", "regime", "exhaustive_limit", "fast_limit_reuse"):
        s_all = summary["informative_all_24"][m]
        s_sl = summary["informative_slipping_12"][m]
        print(f"  {m:18s}: orig64={s_all['orig64_ver']:2d}/24  new32={s_all['new32_ver']:2d}/24 | "
              f"slip_err(64)={s_sl['orig64_mean_path_mm']:5.1f}/{s_sl['orig64_mean_end_mm']:5.1f}mm | "
              f"slip_p50(64)={s_sl['update64_ms']['p50']:5.1f}ms  new32_p50={s_sl['new32_ms']['p50']:5.1f}ms")
    print("  Fast reuse stats (slipping 12):", summary["fast_limit_reuse_stats_slipping_12"])
    print("  Swapped fast limit (inf 24):", swapped_inf)


if __name__ == "__main__":
    main()
