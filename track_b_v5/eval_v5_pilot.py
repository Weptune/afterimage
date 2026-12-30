"""Track B v5 One-Shot Auditable Pilot Evaluator on Frozen 80-Unit (144-World) Split.

Evaluates ALL pre-declared comparators and observation controls through StrictComparisonSessionV5:
  - cached_nominal
  - refit_4obs (plain refit)
  - refit_4obs_plus_local
  - best_v5_fast (vectorized tabletop + fast arm motor-limit reuse)
  - cheap_dense_v5 (trained 0.36M baseline)
  - model_5m_v5 (trained 5.47M model)
  - Controls on model_5m_v5: no_fourth (demos 1-3), empty_history, swapped_fourth, shuffled_obs.

Reports identical-denominator point estimates + pair-cluster bootstrap 95% CIs across:
  - Primary: unseen_union (44 independent pairs = 88 worlds, ALL requests)
  - Secondary: unseen_intersection (16 pairs = 32 worlds), in_family_informative (16 pairs = 32 worlds),
    silent_controls (4 pairs = 8 worlds), ordinary_independent (16 independent worlds: gross loss & gross gain!)
  - Separate orig64 and new32 tables, k=1/2/4/8 dual-rate verified success, changed-twin RMSE,
    Brier calibration, warm latency, and automatic evaluation of the pre-declared Go/No-Go + Stop rule.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from track_b.rapier_client import RapierTabletopBridge
from track_b.rivals import _sim_batch, apply_local_residual_correction, fit_extended
from track_b_v2.rivals import rank_with_calibration
from track_b_v3.predictors import (
    fit_arm_motor_limit_fast,
    revise_arm_pool_with_reuse,
    simulate_arm_batch_isolated_capped,
)
from track_b_v3.run_v3 import GraderV3
from track_b_v4.model_v4 import extract_candidate_tokens, resample_path
from track_b_v5.fast_tabletop import apply_tabletop_spatial_correction_v5_fast
from track_b_v5.harness_v5 import StrictComparisonSessionV5, make_selection_ticket
from track_b_v5.model_v5 import (
    CheapDenseLateBaselineV5,
    EvidenceRevisionWorldModelV5,
    apply_revision_and_eval_v5,
    build_empty_history_control,
    build_no_fourth_control,
    build_shuffled_clips_control,
    build_swapped_fourth_control,
    extract_history_tokens_v5,
    rank_with_invalidation_policy,
)
from track_b_v5.scorer_v5 import build_versioned_run_record, verify_frozen_manifest_v5
from track_b_v5.train_v5 import load_checkpoint


def _pair_cluster_bootstrap_diff_ci(
    rows: list[dict[str, Any]],
    m_a: str,
    m_b: str,
    pool: str,
    kkey: str = "k1",
    n_boot: int = 4000,
    seed: int = 123,
) -> dict[str, float]:
    """Pair-cluster bootstrap 95% CI for (m_a - m_b) in percentage points over identical denominator."""
    by_pair: dict[str, list[tuple[int, int]]] = {}
    for r in rows:
        pid = r["pair_id"]
        a = int(r[pool][m_a]["hits"][kkey])
        b = int(r[pool][m_b]["hits"][kkey])
        by_pair.setdefault(pid, []).append((a, b))
    pids = sorted(by_pair)
    if not pids:
        return {"diff_pp": 0.0, "ci_lo_pp": 0.0, "ci_hi_pp": 0.0}
    arr_a = np.array([sum(x[0] for x in by_pair[p]) for p in pids], dtype=np.float64)
    arr_b = np.array([sum(x[1] for x in by_pair[p]) for p in pids], dtype=np.float64)
    arr_n = np.array([len(by_pair[p]) for p in pids], dtype=np.float64)
    point = 100.0 * (arr_a.sum() - arr_b.sum()) / arr_n.sum()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(pids), size=(n_boot, len(pids)))
    diffs = 100.0 * (arr_a[idx].sum(axis=1) - arr_b[idx].sum(axis=1)) / arr_n[idx].sum(axis=1)
    return {
        "diff_pp": round(float(point), 2),
        "ci_lo_pp": round(float(np.percentile(diffs, 2.5)), 2),
        "ci_hi_pp": round(float(np.percentile(diffs, 97.5)), 2),
    }


def _run_neural_predictor(
    model: torch.nn.Module,
    device: torch.device,
    dom: str,
    nom: dict[str, Any],
    nom_rows64: list[dict[str, Any]],
    nom_rows32: list[dict[str, Any]],
    acts64: list[list[float]],
    ids64: list[str],
    acts32: list[list[float]],
    ids32: list[str],
    obs_list: list[dict[str, Any]],
    obs_nom_rows: list[dict[str, Any]],
    goal: dict[str, Any],
) -> dict[str, Any]:
    with torch.inference_mode():
        ct64, pn64 = extract_candidate_tokens(nom, acts64, nom_rows64)
        ct64_t = torch.from_numpy(ct64).to(device)
        pn64_t = torch.from_numpy(pn64).to(device)
        h64 = model.encode_nominal_cache(ct64_t)
        if device.type == "cuda":
            torch.cuda.synchronize(device)

        t0 = time.perf_counter()
        ht, hm = extract_history_tokens_v5(nom, obs_list, obs_nom_rows)
        e_ctx = model.encode_evidence(torch.from_numpy(ht).to(device), torch.from_numpy(hm).to(device))
        out64 = model.revise_from_cache(h64, e_ctx, pn64_t, domain=dom)
        d64 = out64["delta_p"].detach().cpu().numpy()
        s64 = out64["sigma_m"].detach().cpu().numpy()
        i64 = out64["invalid_prob"].detach().cpu().numpy()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        rev64, unc64, inv64, _ = apply_revision_and_eval_v5(dom, nom, nom_rows64, d64, s64, i64)
        rk64 = rank_with_invalidation_policy(dom, rev64, ids64, goal, unc64, inv64)
        warm_ms = (time.perf_counter() - t0) * 1000.0

        # Separate 32 new commands
        ct32, pn32 = extract_candidate_tokens(nom, acts32, nom_rows32)
        out32 = model.revise_from_cache(
            model.encode_nominal_cache(torch.from_numpy(ct32).to(device)),
            e_ctx,
            torch.from_numpy(pn32).to(device),
            domain=dom,
        )
        rev32, unc32, inv32, _ = apply_revision_and_eval_v5(
            dom, nom, nom_rows32,
            out32["delta_p"].detach().cpu().numpy(),
            out32["sigma_m"].detach().cpu().numpy(),
            out32["invalid_prob"].detach().cpu().numpy(),
        )
        rk32 = rank_with_invalidation_policy(dom, rev32, ids32, goal, unc32, inv32)

    return {
        "rev64": rev64, "unc64": unc64, "inv64": inv64, "rk64": rk64,
        "rev32": rev32, "unc32": unc32, "inv32": inv32, "rk32": rk32,
        "warm_ms": round(warm_ms, 2),
    }


def evaluate_pilot_on_v5(pilot_dir: Path, manifest_path: Path) -> dict[str, Any]:
    t0 = time.perf_counter()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    v5_manifest = verify_frozen_manifest_v5(manifest_path)

    m5 = EvidenceRevisionWorldModelV5().to(device).eval()
    mc = CheapDenseLateBaselineV5().to(device).eval()
    load_checkpoint(m5, pilot_dir / "model_5m_best.pt", device)
    load_checkpoint(mc, pilot_dir / "cheap_dense_best.pt", device)
    assert m5.is_trained and mc.is_trained

    methods = [
        "cached_nominal",
        "refit_4obs",
        "refit_4obs_plus_local",
        "best_v5_fast",
        "cheap_dense_v5",
        "model_5m_v5",
        "model_5m_no_fourth",
        "model_5m_empty_history",
        "model_5m_swapped_fourth",
        "model_5m_shuffled_obs",
    ]
    per_world_rows: list[dict[str, Any]] = []
    print(f"=== ONE-SHOT AUDITABLE EVALUATION ON FROZEN V5 (80 units / 144 worlds) | device={device} ===", flush=True)

    with RapierTabletopBridge() as rapier:
        for u_idx, unit in enumerate(v5_manifest["units"], 1):
            dom = unit["domain"]
            rp = rapier if dom == "tabletop" else None
            twins = unit["twins"]

            # Pre-generate att4 for both twins (when paired) so matched swapped_fourth control is exact
            graders = [GraderV3(w, rp) for w in twins]
            att4_by_slot = [g.observe(w["shared_attempt_action"], "shared_attempt", 99) for w, g in zip(twins, graders)]

            for t_idx, (w, g) in enumerate(zip(twins, graders)):
                # Precompute cached dual-rate ground-truth lookup per action (strictly behind grader, zero leakage to predictors!)
                # Predictors ONLY receive StrictComparisonSessionV5 public setup!
                sess_master = StrictComparisonSessionV5(w, g)
                p1 = sess_master.phase1_public_setup()
                nom = p1["nominal_world"]
                demos = p1["demos"]
                acts64 = p1["actions_64"]
                ids64 = p1["action_ids_64"]
                acts32 = w["new_commands_32"]
                ids32 = [f"N{i:02d}" for i in range(32)]
                goal = w["goal_new"]

                # Compute true feasibility once per world (reported separately from top-k!)
                f64 = g.feasibility(acts64, ids64, goal)
                f32 = g.feasibility(acts32, ids32, goal)

                # Shared public nominal rollouts
                if dom == "tabletop":
                    nom64, _ = _sim_batch("tabletop", nom, acts64, rp)
                    nom32, _ = _sim_batch("tabletop", nom, acts32, rp)
                    demos_nom, _ = _sim_batch("tabletop", nom, [o["action"] for o in demos], rp)
                else:
                    nom64 = simulate_arm_batch_isolated_capped(nom, acts64, torque_limit_nm=24.0)
                    nom32 = simulate_arm_batch_isolated_capped(nom, acts32, torque_limit_nm=24.0)
                    demos_nom = simulate_arm_batch_isolated_capped(nom, [o["action"] for o in demos], torque_limit_nm=24.0)

                sess_master.phase2_commit_pre_t4_forecast(nom64)
                att4 = sess_master.phase3_reveal_attempt4()
                obs4 = demos + [att4]
                if dom == "tabletop":
                    att4_nom, _ = _sim_batch("tabletop", nom, [att4["action"]], rp)
                else:
                    att4_nom = simulate_arm_batch_isolated_capped(nom, [att4["action"]], torque_limit_nm=24.0)
                obs4_nom = demos_nom + att4_nom

                # True paths on top-8/subset for changed-twin RMSE diagnostic (sample 16 stratified actions)
                rmse_idx = list(range(0, 64, 4))
                true_sub = [g.sim_true_uncached(acts64[i])[0] for i in rmse_idx]

                # Analytical baselines
                fit3 = fit_extended(dom, nom, demos, rapier=rp)
                t_r4 = time.perf_counter()
                fit4 = fit_extended(dom, nom, obs4, rapier=rp)
                if dom == "tabletop":
                    r64_r4, _ = _sim_batch("tabletop", fit4["world"], acts64, rp)
                    r32_r4, _ = _sim_batch("tabletop", fit4["world"], acts32, rp)
                else:
                    r64_r4 = simulate_arm_batch_isolated_capped(fit4["world"], acts64, torque_limit_nm=24.0)
                    r32_r4 = simulate_arm_batch_isolated_capped(fit4["world"], acts32, torque_limit_nm=24.0)
                ms_refit = (time.perf_counter() - t_r4) * 1000.0

                t_loc = time.perf_counter()
                r64_loc, u64_loc = apply_local_residual_correction(dom, r64_r4, acts64, obs4, fit4["per_obs_rows"])
                r32_loc, u32_loc = apply_local_residual_correction(dom, r32_r4, acts32, obs4, fit4["per_obs_rows"])
                ms_loc = ms_refit + (time.perf_counter() - t_loc) * 1000.0

                if dom == "tabletop":
                    r64_f3, _ = _sim_batch("tabletop", fit3["world"], acts64, rp)
                    r32_f3, _ = _sim_batch("tabletop", fit3["world"], acts32, rp)
                    t_bg = time.perf_counter()
                    obs4_f3, _ = _sim_batch("tabletop", fit3["world"], [o["action"] for o in obs4], rp)
                    bg64 = apply_tabletop_spatial_correction_v5_fast(nom, r64_f3, acts64, obs4, obs4_f3)
                    ms_bg = (time.perf_counter() - t_bg) * 1000.0
                    bg32 = apply_tabletop_spatial_correction_v5_fast(nom, r32_f3, acts32, obs4, obs4_f3)
                    r64_bg, u64_bg = bg64["rows"], bg64["uncertainties"]
                    r32_bg, u32_bg = bg32["rows"], bg32["uncertainties"]
                else:
                    r64_f3 = simulate_arm_batch_isolated_capped(fit3["world"], acts64, torque_limit_nm=24.0)
                    t_bg = time.perf_counter()
                    lf = fit_arm_motor_limit_fast(fit3["world"], att4)
                    cap = lf["torque_limit_nm"]
                    r64_bg = revise_arm_pool_with_reuse(fit3["world"], acts64, r64_f3, cap)["rows"]
                    ms_bg = (time.perf_counter() - t_bg) * 1000.0
                    r32_bg = simulate_arm_batch_isolated_capped(fit3["world"], acts32, torque_limit_nm=cap)
                    u64_bg = [max(0.018, lf["final_rms_m"] * 1.4)] * 64
                    u32_bg = [max(0.018, lf["final_rms_m"] * 1.4)] * 32

                # Neural predictions & controls
                nn_cheap = _run_neural_predictor(mc, device, dom, nom, nom64, nom32, acts64, ids64, acts32, ids32, obs4, obs4_nom, goal)
                nn_5m = _run_neural_predictor(m5, device, dom, nom, nom64, nom32, acts64, ids64, acts32, ids32, obs4, obs4_nom, goal)
                nf_o, nf_n = build_no_fourth_control(demos, demos_nom)
                nn_nf = _run_neural_predictor(m5, device, dom, nom, nom64, nom32, acts64, ids64, acts32, ids32, nf_o, nf_n, goal)
                em_o, em_n = build_empty_history_control()
                nn_em = _run_neural_predictor(m5, device, dom, nom, nom64, nom32, acts64, ids64, acts32, ids32, em_o, em_n, goal)
                other_att4 = att4_by_slot[1 - t_idx] if len(twins) == 2 else att4
                sw_o, sw_n = build_swapped_fourth_control(demos, demos_nom, other_att4, att4_nom[0])
                nn_sw = _run_neural_predictor(m5, device, dom, nom, nom64, nom32, acts64, ids64, acts32, ids32, sw_o, sw_n, goal)
                sh_o, sh_n = build_shuffled_clips_control(obs4, obs4_nom, [3, 1, 0, 2])
                nn_sh = _run_neural_predictor(m5, device, dom, nom, nom64, nom32, acts64, ids64, acts32, ids32, sh_o, sh_n, goal)

                # Pack every method's outputs uniformly
                packed = {
                    "cached_nominal": (nom64, [0.06] * 64, rank_with_calibration(dom, nom64, ids64, goal), nom32, rank_with_calibration(dom, nom32, ids32, goal), 0.0),
                    "refit_4obs": (r64_r4, [0.06] * 64, rank_with_calibration(dom, r64_r4, ids64, goal), r32_r4, rank_with_calibration(dom, r32_r4, ids32, goal), round(ms_refit, 2)),
                    "refit_4obs_plus_local": (r64_loc, u64_loc, rank_with_calibration(dom, r64_loc, ids64, goal, u64_loc), r32_loc, rank_with_calibration(dom, r32_loc, ids32, goal, u32_loc), round(ms_loc, 2)),
                    "best_v5_fast": (r64_bg, u64_bg, rank_with_calibration(dom, r64_bg, ids64, goal, u64_bg), r32_bg, rank_with_calibration(dom, r32_bg, ids32, goal, u32_bg), round(ms_bg, 2)),
                    "cheap_dense_v5": (nn_cheap["rev64"], nn_cheap["unc64"], nn_cheap["rk64"], nn_cheap["rev32"], nn_cheap["rk32"], nn_cheap["warm_ms"]),
                    "model_5m_v5": (nn_5m["rev64"], nn_5m["unc64"], nn_5m["rk64"], nn_5m["rev32"], nn_5m["rk32"], nn_5m["warm_ms"]),
                    "model_5m_no_fourth": (nn_nf["rev64"], nn_nf["unc64"], nn_nf["rk64"], nn_nf["rev32"], nn_nf["rk32"], nn_nf["warm_ms"]),
                    "model_5m_empty_history": (nn_em["rev64"], nn_em["unc64"], nn_em["rk64"], nn_em["rev32"], nn_em["rk32"], nn_em["warm_ms"]),
                    "model_5m_swapped_fourth": (nn_sw["rev64"], nn_sw["unc64"], nn_sw["rk64"], nn_sw["rev32"], nn_sw["rk32"], nn_sw["warm_ms"]),
                    "model_5m_shuffled_obs": (nn_sh["rev64"], nn_sh["unc64"], nn_sh["rk64"], nn_sh["rev32"], nn_sh["rk32"], nn_sh["warm_ms"]),
                }

                # Check exact clip-shuffle invariance on trained 5M model!
                assert nn_5m["rk64"]["top8_ids"] == nn_sh["rk64"]["top8_ids"], f"Shuffle invariance broken on {w['world_id']}!"

                orig_res: dict[str, Any] = {}
                new_res: dict[str, Any] = {}
                for mname, (r64, u64, rk64, r32, rk32, wms) in packed.items():
                    # Path & endpoint RMSE on the 16 stratified actions
                    end_errs = []
                    path_errs = []
                    for si, tr in zip(rmse_idx, true_sub):
                        p_pr = resample_path(r64[si]["actor_path"], 24)
                        p_tr = resample_path(tr["actor_path"], 24)
                        end_errs.append(float(np.linalg.norm(p_pr[-1] - p_tr[-1])))
                        path_errs.append(float(np.sqrt(np.mean(np.sum((p_pr - p_tr) ** 2, axis=1)))))

                    # Brier calibration on top-1 predicted pass prob vs true dual-rate pass
                    top1_id = rk64["first_choice_id"]
                    top1_p = float(rk64.get("first_choice_pred_prob", rk64["ranked"][0].get("pred_pass_prob", 0.5)))
                    top1_y = 1.0 if f64["pass_ver_by_id"][top1_id] else 0.0
                    brier = (top1_p - top1_y) ** 2

                    top8_64 = rk64["top8_ids"]
                    top8_32 = rk32["top8_ids"]
                    orig_res[mname] = {
                        "first_choice_id": top1_id,
                        "hits": {f"k{k}": bool(any(f64["pass_ver_by_id"][aid] for aid in top8_64[:k])) for k in (1, 2, 4, 8)},
                        "end_rmse_m": round(float(np.sqrt(np.mean(np.square(end_errs)))), 4),
                        "path_rmse_m": round(float(np.sqrt(np.mean(np.square(path_errs)))), 4),
                        "brier": round(float(brier), 4),
                        "top1_pred_prob": round(top1_p, 4),
                        "warm_ms": wms,
                    }
                    new_res[mname] = {
                        "first_choice_id": rk32["first_choice_id"],
                        "hits": {f"k{k}": bool(any(f32["pass_ver_by_id"][aid] for aid in top8_32[:k])) for k in (1, 2, 4, 8)},
                    }

                per_world_rows.append({
                    "world_id": w["world_id"], "pair_id": w["pair_id"], "pair_seed": w["pair_seed"],
                    "domain": dom, "setup_tier": w["setup_tier"], "mech_tier": w["mech_tier"],
                    "hidden_kind": w["hidden_kind"], "is_changed_twin": w["hidden_kind"] != "ordinary",
                    "feasible64": bool(any(f64["pass_ver_by_id"].values())),
                    "feasible32": bool(any(f32["pass_ver_by_id"].values())),
                    "orig64": orig_res, "new32": new_res,
                })

            if u_idx % 10 == 0 or u_idx == len(v5_manifest["units"]):
                print(f"  Evaluated {u_idx}/{len(v5_manifest['units'])} units ({len(per_world_rows)}/144 worlds, {time.perf_counter()-t0:.1f}s)", flush=True)

    (pilot_dir / "v5_eval_per_world.jsonl").write_text("\n".join(json.dumps(r) for r in per_world_rows) + "\n", encoding="utf-8")

    # Aggregate groups with identical denominators
    groups = {
        "all_144": lambda r: True,
        "unseen_union_88": lambda r: r["mech_tier"] in ("in_family_mech", "unseen_mech") and (r["setup_tier"] == "unseen_setup" or r["mech_tier"] == "unseen_mech"),
        "unseen_intersection_32": lambda r: r["setup_tier"] == "unseen_setup" and r["mech_tier"] == "unseen_mech",
        "in_family_informative_32": lambda r: r["setup_tier"] == "in_family_setup" and r["mech_tier"] == "in_family_mech",
        "changed_twins_only_60": lambda r: r["mech_tier"] in ("in_family_mech", "unseen_mech") and r["is_changed_twin"],
        "unseen_union_tabletop_40": lambda r: r["domain"] == "tabletop" and r["mech_tier"] in ("in_family_mech", "unseen_mech") and (r["setup_tier"] == "unseen_setup" or r["mech_tier"] == "unseen_mech"),
        "unseen_union_arm_48": lambda r: r["domain"] == "arm" and r["mech_tier"] in ("in_family_mech", "unseen_mech") and (r["setup_tier"] == "unseen_setup" or r["mech_tier"] == "unseen_mech"),
        "silent_controls_8": lambda r: r["mech_tier"] == "silent_control",
        "ordinary_independent_16": lambda r: r["mech_tier"] == "ordinary_independent",
    }

    summary_tables: dict[str, Any] = {}
    for gname, pred in groups.items():
        sub = [r for r in per_world_rows if pred(r)]
        n = len(sub)
        gt: dict[str, Any] = {
            "n_worlds": n,
            "n_pairs": len({r["pair_id"] for r in sub}),
            "feasible64_dual_rate": sum(int(r["feasible64"]) for r in sub),
            "feasible32_dual_rate": sum(int(r["feasible32"]) for r in sub),
            "orig64": {},
            "new32": {},
        }
        for m in methods:
            gt["orig64"][m] = {
                "k1": sum(int(r["orig64"][m]["hits"]["k1"]) for r in sub),
                "k1_pct": round(100.0 * sum(int(r["orig64"][m]["hits"]["k1"]) for r in sub) / max(1, n), 2),
                "k2": sum(int(r["orig64"][m]["hits"]["k2"]) for r in sub),
                "k4": sum(int(r["orig64"][m]["hits"]["k4"]) for r in sub),
                "k8": sum(int(r["orig64"][m]["hits"]["k8"]) for r in sub),
                "mean_end_rmse_m": round(float(np.mean([r["orig64"][m]["end_rmse_m"] for r in sub])), 4),
                "mean_path_rmse_m": round(float(np.mean([r["orig64"][m]["path_rmse_m"] for r in sub])), 4),
                "mean_brier": round(float(np.mean([r["orig64"][m]["brier"] for r in sub])), 4),
                "median_warm_ms": round(float(np.median([r["orig64"][m]["warm_ms"] for r in sub])), 2),
            }
            gt["new32"][m] = {
                "k1": sum(int(r["new32"][m]["hits"]["k1"]) for r in sub),
                "k1_pct": round(100.0 * sum(int(r["new32"][m]["hits"]["k1"]) for r in sub) / max(1, n), 2),
                "k2": sum(int(r["new32"][m]["hits"]["k2"]) for r in sub),
                "k8": sum(int(r["new32"][m]["hits"]["k8"]) for r in sub),
            }
        summary_tables[gname] = gt

    # Ordinary independent controls: gross regressions & gross gains vs cached_nominal (NO cancellation!)
    ord_sub = [r for r in per_world_rows if r["mech_tier"] == "ordinary_independent"]
    ordinary_gross = {}
    for m in ("refit_4obs", "refit_4obs_plus_local", "best_v5_fast", "cheap_dense_v5", "model_5m_v5"):
        gross_loss = sum(int(r["orig64"]["cached_nominal"]["hits"]["k1"] and not r["orig64"][m]["hits"]["k1"]) for r in ord_sub)
        gross_gain = sum(int(not r["orig64"]["cached_nominal"]["hits"]["k1"] and r["orig64"][m]["hits"]["k1"]) for r in ord_sub)
        ordinary_gross[m] = {"gross_regressions": gross_loss, "gross_gains": gross_gain, "net": gross_gain - gross_loss, "n_independent_worlds": len(ord_sub)}

    # Pair-cluster bootstrap 95% CIs on identical denominators
    uu_sub = [r for r in per_world_rows if groups["unseen_union_88"](r)]
    ui_sub = [r for r in per_world_rows if groups["unseen_intersection_32"](r)]
    chg_sub = [r for r in per_world_rows if groups["changed_twins_only_60"](r)]
    cis = {
        "unseen_union_5m_vs_best_v5_fast_orig64_k1": _pair_cluster_bootstrap_diff_ci(uu_sub, "model_5m_v5", "best_v5_fast", "orig64", "k1"),
        "unseen_union_5m_vs_refit_local_orig64_k1": _pair_cluster_bootstrap_diff_ci(uu_sub, "model_5m_v5", "refit_4obs_plus_local", "orig64", "k1"),
        "unseen_union_5m_vs_cheap_dense_orig64_k1": _pair_cluster_bootstrap_diff_ci(uu_sub, "model_5m_v5", "cheap_dense_v5", "orig64", "k1"),
        "unseen_union_5m_vs_cached_nominal_orig64_k1": _pair_cluster_bootstrap_diff_ci(uu_sub, "model_5m_v5", "cached_nominal", "orig64", "k1"),
        "unseen_inter_5m_vs_best_v5_fast_orig64_k1": _pair_cluster_bootstrap_diff_ci(ui_sub, "model_5m_v5", "best_v5_fast", "orig64", "k1"),
        "changed_twins_5m_vs_no_fourth_orig64_k1": _pair_cluster_bootstrap_diff_ci(chg_sub, "model_5m_v5", "model_5m_no_fourth", "orig64", "k1"),
        "changed_twins_5m_vs_swapped_fourth_orig64_k1": _pair_cluster_bootstrap_diff_ci(chg_sub, "model_5m_v5", "model_5m_swapped_fourth", "orig64", "k1"),
    }

    # Evaluate pre-declared Go / No-Go & Hard Stop Rule transparently!
    uu_tbl = summary_tables["unseen_union_88"]["orig64"]
    all_tbl = summary_tables["all_144"]["orig64"]
    strongest_analytic_uu = max(uu_tbl["best_v5_fast"]["k1_pct"], uu_tbl["refit_4obs_plus_local"]["k1_pct"])
    diff_vs_strongest_uu = round(uu_tbl["model_5m_v5"]["k1_pct"] - strongest_analytic_uu, 2)
    diff_all_vs_v5fast = round(all_tbl["model_5m_v5"]["k1_pct"] - all_tbl["best_v5_fast"]["k1_pct"], 2)
    swapped_gap_pp = cis["changed_twins_5m_vs_swapped_fourth_orig64_k1"]["diff_pp"]
    no_fourth_gap_pp = cis["changed_twins_5m_vs_no_fourth_orig64_k1"]["diff_pp"]
    ord_reg = ordinary_gross["model_5m_v5"]["gross_regressions"]
    beats_cheap = (uu_tbl["model_5m_v5"]["k1_pct"] > uu_tbl["cheap_dense_v5"]["k1_pct"]) or (
        summary_tables["changed_twins_only_60"]["orig64"]["model_5m_v5"]["mean_path_rmse_m"]
        < summary_tables["changed_twins_only_60"]["orig64"]["cheap_dense_v5"]["mean_path_rmse_m"]
    )
    path_a = (diff_vs_strongest_uu >= 5.0) and (ord_reg <= 1) and beats_cheap and (swapped_gap_pp >= 5.0)
    path_b = (diff_all_vs_v5fast >= -2.0) and (ord_reg <= 1) and (swapped_gap_pp >= 10.0) and (no_fourth_gap_pp >= 10.0)
    verdict = "GO_PATH_A" if path_a else ("GO_PATH_B_SPEED_MATCHED" if path_b else "HARD_STOP_DO_NOT_SCALE_TO_18M")

    report = {
        "schema_version": "track_b_v5_pilot_eval_v1",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "v5_freeze_provenance": v5_manifest["freeze_provenance"],
        "summary_tables": summary_tables,
        "ordinary_independent_gross_audit": ordinary_gross,
        "pair_cluster_bootstrap_95_cis": cis,
        "predeclared_decision_gate": {
            "verdict": verdict,
            "unseen_union_5m_minus_strongest_analytic_pp": diff_vs_strongest_uu,
            "all144_5m_minus_best_v5_fast_pp": diff_all_vs_v5fast,
            "changed_twins_5m_minus_no_fourth_pp": no_fourth_gap_pp,
            "changed_twins_5m_minus_swapped_fourth_pp": swapped_gap_pp,
            "ordinary_independent_gross_regressions": ord_reg,
            "beats_cheap_dense_on_unseen_or_rmse": beats_cheap,
        },
        "run_record": build_versioned_run_record(
            manifest_path=manifest_path,
            extra_code_files=["track_b_v5/train_v5.py", "track_b_v5/eval_v5_pilot.py", "track_b_v5/fast_tabletop.py"],
            run_kind="one_shot_frozen_v5_pilot_evaluation",
        ),
    }
    (pilot_dir / "v5_pilot_eval_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"\n=== V5 ONE-SHOT EVALUATION COMPLETE ({report['elapsed_s']}s) | VERDICT: {verdict} ===", flush=True)
    for gname in ("unseen_union_88", "unseen_intersection_32", "in_family_informative_32", "all_144", "ordinary_independent_16"):
        gt = summary_tables[gname]
        print(f"\n--- {gname} (n={gt['n_worlds']}, feas64={gt['feasible64_dual_rate']}, feas32={gt['feasible32_dual_rate']}) ---")
        for m in ("cached_nominal", "refit_4obs", "refit_4obs_plus_local", "best_v5_fast", "cheap_dense_v5", "model_5m_v5", "model_5m_no_fourth", "model_5m_swapped_fourth"):
            o = gt["orig64"][m]
            n3 = gt["new32"][m]
            print(f"  {m:24s} | orig64 k1={o['k1']:3d} ({o['k1_pct']:5.1f}%) k2={o['k2']:3d} k8={o['k8']:3d} | new32 k1={n3['k1']:3d} ({n3['k1_pct']:5.1f}%) | endRMSE={o['mean_end_rmse_m']:.3f}m | warm={o['median_warm_ms']:6.1f}ms")
    print("\nOrdinary independent gross audit:", ordinary_gross, flush=True)
    print("Pair-cluster CIs:", cis, flush=True)
    print("Decision gate:", report["predeclared_decision_gate"], flush=True)
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot-dir", default="outputs_track_b_v5/pilot_run")
    ap.add_argument("--manifest", default="outputs_track_b_v5/v5_frozen_manifest.json")
    args = ap.parse_args()
    evaluate_pilot_on_v5(Path(args.pilot_dir), Path(args.manifest))


if __name__ == "__main__":
    main()
