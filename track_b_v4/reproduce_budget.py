"""Reproduce Codex's budget.py table (1/2/4/8 dual-rate checks) on the 72 saved v3 worlds.

Recovers exact v3 (55/58/61/63) and refit+local (54/57/60/64) on orig64, unmodified refit_4obs
(51/54/57/59), keep_3demo (50/52/54/56), separate new32 scores, and exploratory interleaving
(v3+local charging BOTH predictor update costs!).
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from track_b.rapier_client import RapierTabletopBridge
from track_b.rivals import _sim_batch, apply_local_residual_correction, fit_extended
from track_b_v2.rivals import rank_with_calibration
from track_b_v3.predictors import (
    apply_tabletop_spatial_correction_v3,
    fit_arm_motor_limit_fast,
    revise_arm_pool_with_reuse,
    simulate_arm_batch_isolated_capped,
)
from track_b_v3.run_v3 import GraderV3, _strip_ids_from_public_world
from track_b_v3.v3_generator import build_frozen_v3_manifest


def _interleave_dedup(list_a: list[str], list_b: list[str], limit: int = 8) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for a, b in zip(list_a, list_b):
        for x in (a, b):
            if x not in seen:
                seen.add(x)
                out.append(x)
                if len(out) >= limit:
                    return out
    return out


def main() -> None:
    t0 = time.perf_counter()
    out_dir = Path("outputs_track_b_v4")
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = build_frozen_v3_manifest()
    saved_v3 = {
        r["world_id"]: r
        for r in map(json.loads, Path("outputs_track_b_v3/v3_per_world.jsonl").read_text(encoding="utf-8").splitlines())
        if r
    }
    assert len(saved_v3) == 72

    methods = ("keep_3demo", "refit_4obs", "refit_4obs_plus_local", "best_general_v3")
    per_world_lists: dict[str, dict[str, Any]] = {}

    with RapierTabletopBridge() as rapier:
        for p in manifest["pairs"]:
            dom = p["domain"]
            rp = rapier if dom == "tabletop" else None
            for w in p["twins"]:
                wid = w["world_id"]
                g = GraderV3(w, rp)
                nom = _strip_ids_from_public_world(w["nominal_world"])
                demos = [g.observe(d, f"demo_{i}", i + 1) for i, d in enumerate(w["demo_actions"])]
                att4 = g.observe(w["shared_attempt_action"], "shared_attempt", 99)
                obs4 = demos + [att4]
                acts64 = w["actions_64"]
                aids64 = [f"A{i:03d}" for i in range(64)]
                acts32 = w["new_commands_32"]
                aids32 = [f"N{i:02d}" for i in range(32)]
                goal = w["goal_new"]

                f64 = g.feasibility(acts64, aids64, goal)
                f32 = g.feasibility(acts32, aids32, goal)

                fit3 = fit_extended(dom, nom, demos, rapier=rp)
                fit4 = fit_extended(dom, nom, obs4, rapier=rp)
                if dom == "tabletop":
                    r64_3d, _ = _sim_batch(dom, fit3["world"], acts64, rp)
                    r64_r4, _ = _sim_batch(dom, fit4["world"], acts64, rp)
                    r32_3d, _ = _sim_batch(dom, fit3["world"], acts32, rp)
                    r32_r4, _ = _sim_batch(dom, fit4["world"], acts32, rp)
                    obs4_base, _ = _sim_batch(dom, fit3["world"], [o["action"] for o in obs4], rp)
                    bg64 = apply_tabletop_spatial_correction_v3(nom, r64_3d, acts64, obs4, obs4_base)
                    bg32 = apply_tabletop_spatial_correction_v3(nom, r32_3d, acts32, obs4, obs4_base)
                    r64_bg, u64_bg = bg64["rows"], bg64["uncertainties"]
                    r32_bg, u32_bg = bg32["rows"], bg32["uncertainties"]
                else:
                    r64_3d = simulate_arm_batch_isolated_capped(fit3["world"], acts64, torque_limit_nm=24.0)
                    r64_r4 = simulate_arm_batch_isolated_capped(fit4["world"], acts64, torque_limit_nm=24.0)
                    r32_3d = simulate_arm_batch_isolated_capped(fit3["world"], acts32, torque_limit_nm=24.0)
                    r32_r4 = simulate_arm_batch_isolated_capped(fit4["world"], acts32, torque_limit_nm=24.0)
                    lf = fit_arm_motor_limit_fast(fit3["world"], att4)
                    cap = lf["torque_limit_nm"]
                    r64_bg = revise_arm_pool_with_reuse(fit3["world"], acts64, r64_3d, cap)["rows"]
                    r32_bg = simulate_arm_batch_isolated_capped(fit3["world"], acts32, torque_limit_nm=cap)
                    u64_bg = [max(0.018, lf["final_rms_m"] * 1.4)] * 64
                    u32_bg = [max(0.018, lf["final_rms_m"] * 1.4)] * 32

                r64_l4, u64_l4 = apply_local_residual_correction(dom, r64_r4, acts64, obs4, fit4["per_obs_rows"])
                r32_l4, u32_l4 = apply_local_residual_correction(dom, r32_r4, acts32, obs4, fit4["per_obs_rows"])

                lists64 = {
                    "keep_3demo": rank_with_calibration(dom, r64_3d, aids64, goal)["top8_ids"],
                    "refit_4obs": rank_with_calibration(dom, r64_r4, aids64, goal)["top8_ids"],
                    "refit_4obs_plus_local": rank_with_calibration(dom, r64_l4, aids64, goal, u64_l4)["top8_ids"],
                    "best_general_v3": rank_with_calibration(dom, r64_bg, aids64, goal, u64_bg)["top8_ids"],
                }
                lists32 = {
                    "keep_3demo": rank_with_calibration(dom, r32_3d, aids32, goal)["top8_ids"],
                    "refit_4obs": rank_with_calibration(dom, r32_r4, aids32, goal)["top8_ids"],
                    "refit_4obs_plus_local": rank_with_calibration(dom, r32_l4, aids32, goal, u32_l4)["top8_ids"],
                    "best_general_v3": rank_with_calibration(dom, r32_bg, aids32, goal, u32_bg)["top8_ids"],
                }
                # Exploratory interleaving (explicitly charges BOTH predictor costs!)
                lists64["exploratory_v3_plus_local"] = _interleave_dedup(lists64["best_general_v3"], lists64["refit_4obs_plus_local"], 8)
                lists32["exploratory_v3_plus_local"] = _interleave_dedup(lists32["best_general_v3"], lists32["refit_4obs_plus_local"], 8)

                # Assert exact parity with saved v3 top-1 & top-8!
                sv = saved_v3[wid]
                for m in methods:
                    assert lists64[m][0] == sv["orig64"][m]["first_choice_id"]
                    assert bool(any(f64["pass_ver_by_id"][x] for x in lists64[m])) == sv["orig64"][m]["top8_ver"]
                    assert lists32[m][0] == sv["new32"][m]["first_choice_id"]
                    assert bool(any(f32["pass_ver_by_id"][x] for x in lists32[m])) == sv["new32"][m]["top8_ver"]

                per_world_lists[wid] = {
                    "domain": dom,
                    "pair_regime": w["pair_regime"],
                    "ver64": {aid for aid, ok in f64["pass_ver_by_id"].items() if ok},
                    "ver32": {aid for aid, ok in f32["pass_ver_by_id"].items() if ok},
                    "lists64": lists64,
                    "lists32": lists32,
                    "saved_update64_ms": {m: sv["orig64"][m]["update_ms"] for m in methods},
                    "saved_update32_ms": {m: sv["new32"][m]["update_ms"] for m in methods},
                }

    # Aggregate 1/2/4/8 dual-rate check curves across subsets
    all_m = list(methods) + ["exploratory_v3_plus_local"]
    results: dict[str, Any] = {}
    for pool, lkey, vkey in (("orig64", "lists64", "ver64"), ("new32", "lists32", "ver32")):
        results[pool] = {}
        for sname, pred in [
            ("all_72", lambda x: True),
            ("heldout_16", lambda x: "heldout" in x["pair_regime"]),
            ("in_family_tabletop_24", lambda x: x["pair_regime"] == "informative_in_family" and x["domain"] == "tabletop"),
            ("in_family_arm_16", lambda x: x["pair_regime"] == "informative_in_family" and x["domain"] == "arm"),
        ]:
            sub = [v for v in per_world_lists.values() if pred(v)]
            tbl = {}
            for m in all_m:
                counts = [sum(int(bool(set(v[lkey][m][:k]) & v[vkey])) for v in sub) for k in (1, 2, 4, 8)]
                tbl[m] = {"k1": counts[0], "k2": counts[1], "k4": counts[2], "k8": counts[3]}
            tbl["feasible_dual_rate"] = sum(int(len(v[vkey]) > 0) for v in sub)
            results[pool][sname] = tbl

    # Cost comparison for exploratory_v3_plus_local (explicitly charging BOTH predictors!)
    cost_compare = {}
    for m in methods:
        cost_compare[m] = round(float(np.median([v["saved_update64_ms"][m] for v in per_world_lists.values()])), 2)
    cost_compare["exploratory_v3_plus_local_charged_both_ms"] = round(
        float(np.median([
            v["saved_update64_ms"]["best_general_v3"] + v["saved_update64_ms"]["refit_4obs_plus_local"]
            for v in per_world_lists.values()
        ])), 2
    )

    out = {
        "schema_version": "track_b_v4_budget_repro_v1",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "exact_parity_with_saved_v3_72_worlds": True,
        "budget_tables": results,
        "median_update64_ms_all72": cost_compare,
        "exploratory_note": "exploratory_v3_plus_local interleaves best_general_v3 and refit_4obs_plus_local and explicitly pays BOTH predictors' update costs.",
    }
    (out_dir / "v3_budget_reproduction.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Budget reproduction completed in {out['elapsed_s']}s (exact parity 72/72!).")
    print("  orig64 all_72:", results["orig64"]["all_72"])
    print("  new32  all_72:", results["new32"]["all_72"])
    print("  orig64 heldout_16:", results["orig64"]["heldout_16"])
    print("  Median update64 ms (charging both for exploratory):", cost_compare)


if __name__ == "__main__":
    main()
