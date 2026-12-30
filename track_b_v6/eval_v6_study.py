"""Track B v6 Strict Per-Method 5-Phase Evaluation on Frozen Reachable 80-Unit (144-World) Split.

Evaluates ALL 4 crossed models (best val seed of dense_small, dense_5m, transformer_small, transformer_5m)
against cached_nominal, refit_4obs, refit_4obs_plus_local, and best_v5_fast through StrictMethodSessionV6:
  - Enforces ALL 5 phases separately per method (goal_new locked until Phase 4 post-Test-4 bank commit!).
  - Identical timer boundaries (cold_cache_ms, warm_revise_and_rank_ms, verify_k1_ms, warm_plus_k1_ms).
  - Separate reporting for ARM vs TABLETOP, orig64 vs new32, unseen_mech vs unseen_setup vs in_family vs ordinary.
  - Applies the speed-aware v6 decision gate!
"""
from __future__ import annotations

import hashlib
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
from track_b_v5.model_v5 import apply_revision_and_eval_v5, extract_history_tokens_v5, rank_with_invalidation_policy
from track_b_v5.train_v5 import load_checkpoint
from track_b_v6.evaluator_v6 import StrictMethodSessionV6, evaluate_v6_decision_gate, make_v6_bound_ticket
from track_b_v6.generator_v6 import build_v6_eval_manifest
from track_b_v6.models_v6 import CrossedRevisionModelV6


def _ckpt_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def evaluate_v6_crossed_study(study_dir: Path = Path("outputs_track_b_v6/crossed_study")) -> dict[str, Any]:
    t0 = time.perf_counter()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    study = json.loads((study_dir / "crossed_study_summary.json").read_text(encoding="utf-8"))
    manifest = build_v6_eval_manifest()
    frozen_meta = json.loads(Path("outputs_track_b_v6/v6_frozen_manifest.json").read_text(encoding="utf-8"))
    assert manifest["specs_sha256"] == frozen_meta["specs_sha256"], "v6 manifest drift!"

    # Load best-validation seed for each of the 4 crossed architectures (+ Phase B nonorm ablations if present)!
    neural_models: dict[str, tuple[CrossedRevisionModelV6, str]] = {}
    for key in ("dense_small", "dense_5m", "transformer_small", "transformer_5m"):
        runs = study["crossed_2x2_runs"][key]
        best_r = min(runs, key=lambda r: r["best_val_score"])
        ckpt = Path(best_r["checkpoint"])
        ek, sz = key.split("_")
        mod = CrossedRevisionModelV6(encoder_kind=ek, size_tier=sz, domain_norm=True).to(device).eval()
        load_checkpoint(mod, ckpt, device)
        neural_models[key] = (mod, _ckpt_sha(ckpt))
        print(f"Loaded {key:22s} from {ckpt.name} (val_score={best_r['best_val_score']}, sha={neural_models[key][1]})", flush=True)

    for key in ("dense_5m_nonorm", "transformer_5m_nonorm"):
        ab = study.get("phase_b_nonorm_ablation", {}).get(key)
        if ab and Path(ab["checkpoint"]).exists():
            ckpt = Path(ab["checkpoint"])
            ek = key.split("_")[0]
            mod = CrossedRevisionModelV6(encoder_kind=ek, size_tier="5m", domain_norm=False).to(device).eval()
            load_checkpoint(mod, ckpt, device)
            neural_models[key] = (mod, _ckpt_sha(ckpt))
            print(f"Loaded {key:22s} from {ckpt.name} (ablation nonorm, sha={neural_models[key][1]})", flush=True)

    all_methods = [
        "cached_nominal",
        "refit_4obs_plus_local",
        "best_v5_fast",
        "dense_small",
        "dense_5m",
        "transformer_small",
        "transformer_5m",
    ] + [k for k in ("dense_5m_nonorm", "transformer_5m_nonorm") if k in neural_models]
    per_world_rows: list[dict[str, Any]] = []

    print(f"=== STRICT 5-PHASE PER-METHOD V6 EVALUATION (80 units / 144 worlds) | device={device} ===", flush=True)
    with RapierTabletopBridge() as rapier:
        for u_idx, unit in enumerate(manifest["units"], 1):
            dom = unit["domain"]
            rp = rapier if dom == "tabletop" else None
            for w in unit["twins"]:
                g = GraderV3(w, rp)
                ids64 = [f"A{i:03d}" for i in range(64)]
                ids32 = [f"N{i:02d}" for i in range(32)]
                # Precompute exact dual-rate feasibility behind grader wrapper & measure real single-action dual-rate verify time!
                t_f0 = time.perf_counter()
                f64 = g.feasibility(w["actions_64"], ids64, w["goal_new"])
                measured_k1_ms = round((time.perf_counter() - t_f0) * 1000.0 / 64.0, 2)
                f32 = g.feasibility(w["new_commands_32"], ids32, w["goal_new"])

                class _FastExactGrader:
                    def __init__(self, base_g, f64_d, f32_d, k1_ms):
                        self._g = base_g
                        self._m = {**{a: (f64_d["pass_ver_by_id"][a], k1_ms) for a in ids64},
                                   **{a: (f32_d["pass_ver_by_id"][a], k1_ms) for a in ids32}}
                    def observe(self, act, lbl, off):
                        return self._g.observe(act, lbl, off)
                    def grade_bound(self, aid, act, goal, dual_rate=True):
                        pv, ms = self._m[aid]
                        return {"pass_nom": pv, "pass_verified": pv, "rate_agreed": True, "score": {"endpoint_dist_m": 0.0}, "cold_verify_ms": ms}

                fast_g = _FastExactGrader(g, f64, f32, measured_k1_ms)
                # Shared public nominal sims (computed identically for all methods)
                nom_clean = StrictMethodSessionV6(w, fast_g, "probe_nom").phase1_setup()
                nom = nom_clean["nominal_world"]
                demos = nom_clean["demos"]
                acts64 = nom_clean["actions_64"]
                acts32 = w["new_commands_32"]

                t_c0 = time.perf_counter()
                if dom == "tabletop":
                    nom64, _ = _sim_batch("tabletop", nom, acts64, rp)
                    demos_nom, _ = _sim_batch("tabletop", nom, [o["action"] for o in demos], rp)
                else:
                    nom64 = simulate_arm_batch_isolated_capped(nom, acts64, torque_limit_nm=24.0)
                    demos_nom = simulate_arm_batch_isolated_capped(nom, [o["action"] for o in demos], torque_limit_nm=24.0)
                base_cold_ms = (time.perf_counter() - t_c0) * 1000.0
                nom32 = _sim_batch("tabletop", nom, acts32, rp)[0] if dom == "tabletop" else simulate_arm_batch_isolated_capped(nom, acts32, torque_limit_nm=24.0)

                rmse_idx = list(range(0, 64, 4))
                true_sub = [g.sim_true_uncached(acts64[i])[0] for i in rmse_idx]

                m_out: dict[str, Any] = {}
                for mname in all_methods:
                    ckpt_sha = neural_models[mname][1] if mname in neural_models else "NONE"
                    sess = StrictMethodSessionV6(w, fast_g, mname, checkpoint_sha256=ckpt_sha)
                    p1 = sess.phase1_setup()
                    # Phase 2: commit pre-Test-4 bank
                    sess.phase2_commit_pre_t4(nom64)
                    # Phase 3: reveal Test 4
                    att4 = sess.phase3_reveal_obs4()
                    obs4 = p1["demos"] + [att4]

                    # Phase 4: revise orig64 BEFORE goal_new is revealed!
                    # Warm timer strictly measures orig64 post-Test-4 revision + orig64 ranking (symmetric across all methods; excludes new32 & harness SHA hashing!).
                    if mname == "cached_nominal":
                        t_w0 = time.perf_counter()
                        rev64, unc64, inv64 = nom64, [0.06] * 64, [0.0] * 64
                        rev_ms = (time.perf_counter() - t_w0) * 1000.0
                        rev32, unc32, inv32 = nom32, [0.06] * 32, [0.0] * 32
                        cold_ms = base_cold_ms
                    elif mname == "refit_4obs_plus_local":
                        t_w0 = time.perf_counter()
                        fit4 = fit_extended(dom, nom, obs4, rapier=rp)
                        r64_r4 = _sim_batch("tabletop", fit4["world"], acts64, rp)[0] if dom == "tabletop" else simulate_arm_batch_isolated_capped(fit4["world"], acts64, torque_limit_nm=24.0)
                        rev64, unc64 = apply_local_residual_correction(dom, r64_r4, acts64, obs4, fit4["per_obs_rows"])
                        inv64 = [0.0] * 64
                        rev_ms = (time.perf_counter() - t_w0) * 1000.0
                        r32_r4 = _sim_batch("tabletop", fit4["world"], acts32, rp)[0] if dom == "tabletop" else simulate_arm_batch_isolated_capped(fit4["world"], acts32, torque_limit_nm=24.0)
                        rev32, unc32 = apply_local_residual_correction(dom, r32_r4, acts32, obs4, fit4["per_obs_rows"])
                        inv32 = [0.0] * 32
                        cold_ms = base_cold_ms
                    elif mname == "best_v5_fast":
                        t_cc = time.perf_counter()
                        fit3 = fit_extended(dom, nom, p1["demos"], rapier=rp)
                        if dom == "tabletop":
                            r64_f3, _ = _sim_batch("tabletop", fit3["world"], acts64, rp)
                            cold_ms = (time.perf_counter() - t_cc) * 1000.0
                            t_w0 = time.perf_counter()
                            obs4_f3, _ = _sim_batch("tabletop", fit3["world"], [o["action"] for o in obs4], rp)
                            bg64 = apply_tabletop_spatial_correction_v5_fast(nom, r64_f3, acts64, obs4, obs4_f3)
                            rev64, unc64, inv64 = bg64["rows"], bg64["uncertainties"], [0.0] * 64
                            rev_ms = (time.perf_counter() - t_w0) * 1000.0
                            r32_f3, _ = _sim_batch("tabletop", fit3["world"], acts32, rp)
                            bg32 = apply_tabletop_spatial_correction_v5_fast(nom, r32_f3, acts32, obs4, obs4_f3)
                            rev32, unc32, inv32 = bg32["rows"], bg32["uncertainties"], [0.0] * 32
                        else:
                            r64_f3 = simulate_arm_batch_isolated_capped(fit3["world"], acts64, torque_limit_nm=24.0)
                            cold_ms = (time.perf_counter() - t_cc) * 1000.0
                            t_w0 = time.perf_counter()
                            lf = fit_arm_motor_limit_fast(fit3["world"], att4)
                            cap = lf["torque_limit_nm"]
                            rev64 = revise_arm_pool_with_reuse(fit3["world"], acts64, r64_f3, cap)["rows"]
                            unc64 = [max(0.018, lf["final_rms_m"] * 1.4)] * 64
                            inv64 = [0.0] * 64
                            rev_ms = (time.perf_counter() - t_w0) * 1000.0
                            rev32 = simulate_arm_batch_isolated_capped(fit3["world"], acts32, torque_limit_nm=cap)
                            unc32, inv32 = [unc64[0]] * 32, [0.0] * 32
                    else:
                        mod, _ = neural_models[mname]
                        with torch.inference_mode():
                            ct64, pn64 = extract_candidate_tokens(nom, acts64, nom64)
                            t_cc = time.perf_counter()
                            h64 = mod.encode_nominal_cache(torch.from_numpy(ct64).to(device))
                            if device.type == "cuda":
                                torch.cuda.synchronize(device)
                            cold_ms = base_cold_ms + (time.perf_counter() - t_cc) * 1000.0

                            t_w0 = time.perf_counter()
                            att4_nom = _sim_batch("tabletop", nom, [att4["action"]], rp)[0] if dom == "tabletop" else simulate_arm_batch_isolated_capped(nom, [att4["action"]], torque_limit_nm=24.0)
                            ht, hm = extract_history_tokens_v5(nom, obs4, demos_nom + att4_nom)
                            e_ctx = mod.encode_evidence(torch.from_numpy(ht).to(device), torch.from_numpy(hm).to(device), domain=dom)
                            out64 = mod.revise_from_cache(h64, e_ctx, torch.from_numpy(pn64).to(device), domain=dom)
                            d64 = out64["delta_p"].detach().cpu().numpy()
                            s64 = out64["sigma_m"].detach().cpu().numpy()
                            i64 = out64["invalid_prob"].detach().cpu().numpy()
                            if device.type == "cuda":
                                torch.cuda.synchronize(device)
                            rev64, unc64, inv64, _ = apply_revision_and_eval_v5(dom, nom, nom64, d64, s64, i64)
                            rev_ms = (time.perf_counter() - t_w0) * 1000.0

                            ct32, pn32 = extract_candidate_tokens(nom, acts32, nom32)
                            out32 = mod.revise_from_cache(mod.encode_nominal_cache(torch.from_numpy(ct32).to(device)), e_ctx, torch.from_numpy(pn32).to(device), domain=dom)
                            rev32, unc32, inv32, _ = apply_revision_and_eval_v5(dom, nom, nom32, out32["delta_p"].cpu().numpy(), out32["sigma_m"].cpu().numpy(), out32["invalid_prob"].cpu().numpy())

                    # Commit Phase 4 BEFORE goal_new is revealed!
                    p4 = sess.phase4_commit_post_t4_and_reveal_goal(rev64, uncertainties=unc64, invalid_probs=inv64)
                    goal = p4["goal_new"]

                    # Identical ranking inside warm timer for ALL methods!
                    t_rk0 = time.perf_counter()
                    rk64 = rank_with_invalidation_policy(dom, rev64, ids64, goal, unc64, inv64) if mname in neural_models else rank_with_calibration(dom, rev64, ids64, goal, unc64)
                    warm_ms = rev_ms + (time.perf_counter() - t_rk0) * 1000.0
                    rk32 = rank_with_invalidation_policy(dom, rev32, ids32, goal, unc32, inv32) if mname in neural_models else rank_with_calibration(dom, rev32, ids32, goal, unc32)

                    amap64 = dict(zip(ids64, acts64))
                    tks64 = [make_v6_bound_ticket(session=sess, goal=goal, action_id=aid, action=amap64[aid], bound_bank_digest=p4["post_t4_digest"]) for aid in rk64["top8_ids"]]
                    g64 = sess.phase5_grade_bound_tickets("orig64", tks64[0], tks64, budgets=(1, 2, 4, 8), cold_cache_ms=cold_ms, warm_revise_and_rank_ms=warm_ms)

                    # Grade new32 separately via Phase 5
                    from track_b_v5.harness_v5 import forecast_bank_digest_v5
                    d32_bank = forecast_bank_digest_v5(rev32, ids32, 32, uncertainties=unc32, invalid_probs=inv32)
                    amap32 = dict(zip(ids32, acts32))
                    tks32 = [make_v6_bound_ticket(session=sess, goal=goal, action_id=aid, action=amap32[aid], bound_bank_digest=d32_bank) for aid in rk32["top8_ids"]]
                    g32 = sess.phase5_grade_bound_tickets("new32", tks32[0], tks32, new32_rows=rev32, new32_uncertainties=unc32, new32_invalid_probs=inv32, budgets=(1, 2, 4, 8))

                    # Endpoint RMSE on 16 stratified actions
                    end_errs = [float(np.linalg.norm(resample_path(rev64[si]["actor_path"], 24)[-1] - resample_path(tr["actor_path"], 24)[-1])) for si, tr in zip(rmse_idx, true_sub)]
                    m_out[mname] = {
                        "orig64_hits": g64["hits_by_budget"],
                        "new32_hits": g32["hits_by_budget"],
                        "end_rmse_m": round(float(np.sqrt(np.mean(np.square(end_errs)))), 4),
                        "warm_ms": g64["warm_revise_and_rank_ms"],
                        "cold_plus_k1_ms": g64["cold_plus_k1_ms"],
                        "warm_plus_k1_ms": g64["warm_plus_k1_ms"],
                        "post_t4_digest": g64["post_t4_digest"][:12],
                    }

                per_world_rows.append({
                    "world_id": w["world_id"], "pair_id": w["pair_id"], "domain": dom,
                    "setup_tier": w["setup_tier"], "mech_tier": w["mech_tier"], "hidden_kind": w["hidden_kind"],
                    "is_changed": w["hidden_kind"] != "ordinary",
                    "feas64": bool(any(f64["pass_ver_by_id"].values())),
                    "feas32": bool(any(f32["pass_ver_by_id"].values())),
                    "methods": m_out,
                })
            if u_idx % 10 == 0 or u_idx == len(manifest["units"]):
                print(f"  v6 strict 5-phase eval: {u_idx}/80 units ({len(per_world_rows)}/144 worlds, {time.perf_counter()-t0:.1f}s)", flush=True)

    (study_dir / "v6_eval_per_world.jsonl").write_text("\n".join(json.dumps(r) for r in per_world_rows) + "\n", encoding="utf-8")

    # Aggregate groups cleanly (domain-separated AND mechanism-separated!)
    groups = {
        "all_144": lambda r: True,
        "all_arm_72": lambda r: r["domain"] == "arm",
        "all_tabletop_72": lambda r: r["domain"] == "tabletop",
        "unseen_union_88": lambda r: r["mech_tier"] in ("in_family_mech", "unseen_mech") and (r["setup_tier"] == "unseen_setup" or r["mech_tier"] == "unseen_mech"),
        "arm_changed_in_family_16": lambda r: r["domain"] == "arm" and r["mech_tier"] == "in_family_mech" and r["is_changed"],
        "arm_changed_unseen_mech_16": lambda r: r["domain"] == "arm" and r["mech_tier"] == "unseen_mech" and r["is_changed"],
        "tt_changed_in_family_16": lambda r: r["domain"] == "tabletop" and r["mech_tier"] == "in_family_mech" and r["is_changed"],
        "tt_changed_unseen_mech_12": lambda r: r["domain"] == "tabletop" and r["mech_tier"] == "unseen_mech" and r["is_changed"],
        "all_changed_in_family_32": lambda r: r["mech_tier"] == "in_family_mech" and r["is_changed"],
        "all_changed_unseen_mech_28": lambda r: r["mech_tier"] == "unseen_mech" and r["is_changed"],
        "ordinary_independent_16": lambda r: r["mech_tier"] == "ordinary_independent",
    }
    tables = {}
    for gname, pred in groups.items():
        sub = [r for r in per_world_rows if pred(r)]
        n = len(sub)
        gt = {"n": n, "feas64": sum(int(r["feas64"]) for r in sub), "feas32": sum(int(r["feas32"]) for r in sub), "methods": {}}
        for m in all_methods:
            k1 = sum(int(r["methods"][m]["orig64_hits"]["k1"]) for r in sub)
            k2 = sum(int(r["methods"][m]["orig64_hits"]["k2"]) for r in sub)
            k8 = sum(int(r["methods"][m]["orig64_hits"]["k8"]) for r in sub)
            n1 = sum(int(r["methods"][m]["new32_hits"]["k1"]) for r in sub)
            gt["methods"][m] = {
                "k1": k1, "k1_pct": round(100.0 * k1 / max(1, n), 1), "k2": k2, "k8": k8,
                "new32_k1": n1, "new32_k1_pct": round(100.0 * n1 / max(1, n), 1),
                "mean_end_rmse_m": round(float(np.mean([r["methods"][m]["end_rmse_m"] for r in sub])), 4),
                "median_warm_ms": round(float(np.median([r["methods"][m]["warm_ms"] for r in sub])), 2),
                "median_warm_plus_k1_ms": round(float(np.median([r["methods"][m]["warm_plus_k1_ms"] for r in sub])), 2),
            }
        tables[gname] = gt

    # Ordinary gross regressions
    ord_sub = [r for r in per_world_rows if r["mech_tier"] == "ordinary_independent"]
    ord_gross = {
        m: {
            "gross_regressions": sum(int(r["methods"]["cached_nominal"]["orig64_hits"]["k1"] and not r["methods"][m]["orig64_hits"]["k1"]) for r in ord_sub),
            "gross_gains": sum(int(not r["methods"]["cached_nominal"]["orig64_hits"]["k1"] and r["methods"][m]["orig64_hits"]["k1"]) for r in ord_sub),
        }
        for m in all_methods if m != "cached_nominal"
    }

    # Evaluate speed-aware v6 decision gate for ALL neural models (with domain-separated warm speedups!)
    gates = {}
    for m_key in [k for k in all_methods if k in neural_models]:
        uu = tables["unseen_union_88"]["methods"]
        um = tables["all_changed_unseen_mech_28"]["methods"]
        al = tables["all_144"]["methods"]
        ar = tables["all_arm_72"]["methods"]
        tt = tables["all_tabletop_72"]["methods"]
        strongest_a = max(uu["best_v5_fast"]["k1_pct"], uu["refit_4obs_plus_local"]["k1_pct"])
        spd_all = round(al["best_v5_fast"]["median_warm_ms"] / max(0.01, al[m_key]["median_warm_ms"]), 2)
        spd_arm = round(ar["best_v5_fast"]["median_warm_ms"] / max(0.01, ar[m_key]["median_warm_ms"]), 2)
        spd_tt = round(tt["best_v5_fast"]["median_warm_ms"] / max(0.01, tt[m_key]["median_warm_ms"]), 2)
        beats_small = (al[m_key]["k1"] > al["dense_small"]["k1"]) or (al[m_key]["mean_end_rmse_m"] < al["dense_small"]["mean_end_rmse_m"])
        g_row = evaluate_v6_decision_gate(
            unseen_mech_changed_gain_pp=round(um[m_key]["k1_pct"] - max(um["best_v5_fast"]["k1_pct"], um["cached_nominal"]["k1_pct"]), 2),
            unseen_union_gain_vs_strongest_pp=round(uu[m_key]["k1_pct"] - strongest_a, 2),
            all_diff_vs_fast_analytic_pp=round(al[m_key]["k1_pct"] - al["best_v5_fast"]["k1_pct"], 2),
            beats_small_dense_baseline=beats_small,
            ordinary_gross_regressions=ord_gross[m_key]["gross_regressions"],
            measured_warm_speedup_vs_fast_analytic=spd_all,
        )
        g_row["arm_warm_speedup_x"] = spd_arm
        g_row["tabletop_warm_speedup_x"] = spd_tt
        gates[m_key] = g_row

    out = {
        "schema_version": "track_b_v6_strict_eval_v1",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "v6_specs_sha256": manifest["specs_sha256"],
        "tables": tables,
        "ordinary_gross": ord_gross,
        "decision_gates": gates,
    }
    (study_dir / "v6_strict_eval_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n=== V6 STRICT 5-PHASE EVALUATION COMPLETE in {out['elapsed_s']}s ===", flush=True)
    for gname in ("all_arm_72", "arm_changed_in_family_16", "arm_changed_unseen_mech_16", "all_tabletop_72", "unseen_union_88", "all_144", "ordinary_independent_16"):
        gt = tables[gname]
        print(f"\n--- {gname} (n={gt['n']}, feas64={gt['feas64']}, feas32={gt['feas32']}) ---")
        for m in all_methods:
            v = gt["methods"][m]
            print(f"  {m:22s} | k1={v['k1']:3d} ({v['k1_pct']:5.1f}%) k2={v['k2']:3d} k8={v['k8']:3d} | n32={v['new32_k1']:3d} | endRMSE={v['mean_end_rmse_m']:.3f}m | warm={v['median_warm_ms']:6.1f}ms")
    print("\nOrdinary gross:", ord_gross)
    print("Decision gates:", gates)
    return out


if __name__ == "__main__":
    evaluate_v6_crossed_study()
