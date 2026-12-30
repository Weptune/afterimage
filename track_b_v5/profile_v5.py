"""Track B v5 Fair End-to-End Compute Profiling (Domain-Separated, Vectorized Tabletop, Nonzero Interp & Fallback).

Addresses every profiling requirement in track-b-v4-review/NEXT_FOR_NEON.md Section 3:
  - Uses vectorized tabletop spatial baseline (best_v5_fast) alongside original v3_reference.
  - Builds 256-action pools with STRICT ZERO overlap against new_commands_32.
  - Reports ARM and TABLETOP SEPARATELY with paired per-world ratios (warm, warm+k1, cold+k1,
    warm+k8, new32, and incremental cached-trunk vs full-recompute savings).
  - Exercises BOTH exact zero-delta parity AND nonzero perturbation (1e-5 m -> full interpolation,
    conservative hazard re-eval, and invalidation fallback recheck charging!).
  - ZERO optimizer steps / untrained weights only — reports parity and cost ONLY!
"""
from __future__ import annotations

import copy
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from track_b.rapier_client import RapierTabletopBridge
from track_b.rivals import _sim_batch, fit_extended
from track_b_v2.generator import _make_arm_candidates, _make_tabletop_candidates
from track_b_v2.rivals import rank_with_calibration
from track_b_v3.predictors import (
    apply_tabletop_spatial_correction_v3,
    fit_arm_motor_limit_fast,
    revise_arm_pool_with_reuse,
    simulate_arm_batch_isolated_capped,
    simulate_arm_isolated_capped,
)
from track_b_v3.run_v3 import GraderV3, _strip_ids_from_public_world
from track_b_v3.v3_generator import build_frozen_v3_manifest
from track_b_v4.model_v4 import HORIZON, extract_candidate_tokens
from track_b_v4.profile_v4 import _run_native_verification_loop, _select_profile_worlds, _sync_if_cuda
from track_b_v5.fast_tabletop import apply_tabletop_spatial_correction_v5_fast
from track_b_v5.model_v5 import (
    CheapDenseLateBaselineV5,
    EvidenceRevisionWorldModelV5,
    apply_revision_and_eval_v5,
    extract_history_tokens_v5,
    rank_with_invalidation_policy,
)


def build_disjoint_pool_256(world: dict[str, Any], nom: dict[str, Any]) -> list[list[float]]:
    """Build deterministic 256-action pool starting with actions_64 and STRICTLY disjoint from new_commands_32."""
    dom = world["domain"]
    pool = [list(a) for a in world["actions_64"]]
    forbidden = {tuple(round(float(x), 4) for x in a) for a in world["new_commands_32"]}
    seen = {tuple(round(float(x), 4) for x in a) for a in pool}
    assert not (seen & forbidden), "actions_64 overlaps new_commands_32!"

    base_seed = int(world["pair_seed"])
    salt = 101
    while len(pool) < 256:
        if dom == "tabletop":
            p64, n32 = _make_tabletop_candidates(base_seed + salt, nom)
        else:
            p64, n32 = _make_arm_candidates(base_seed + salt)
        for cand in p64 + n32:
            key = tuple(round(float(x), 4) for x in cand)
            if key not in seen and key not in forbidden:
                seen.add(key)
                pool.append(list(cand))
                if len(pool) >= 256:
                    break
        salt += 37
    assert len(pool) == 256
    assert len({tuple(round(float(x), 4) for x in a) for a in pool} & forbidden) == 0
    return pool


def _profile_neural_v5(
    method_name: str,
    model: torch.nn.Module,
    device: torch.device,
    *,
    use_cache: bool,
    perturb_eps: float,
    max_fallback_checks: int,
    world: dict[str, Any],
    nom: dict[str, Any],
    rapier: RapierTabletopBridge | None,
    demos: list[dict[str, Any]],
    att4: dict[str, Any],
    actions: list[list[float]],
    aids: list[str],
    actions_32: list[list[float]],
    aids_32: list[str],
    goal: dict[str, Any],
    cached_nominal_top8: list[str],
) -> dict[str, Any]:
    assert getattr(model, "is_trained", True) is False
    assert getattr(model, "optimizer_steps_run", -1) == 0
    dom = world["domain"]
    rp = rapier if dom == "tabletop" else None
    obs4 = demos + [att4]
    action_by_id = dict(zip(aids, actions))

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        _sync_if_cuda(device)

    with torch.inference_mode():
        # 1. Cold cache build
        t_cold0 = time.perf_counter()
        if dom == "tabletop":
            nom_rows, _ = _sim_batch(dom, nom, actions, rp)
            demos_nom, _ = _sim_batch(dom, nom, [o["action"] for o in demos], rp)
        else:
            nom_rows = simulate_arm_batch_isolated_capped(nom, actions, torque_limit_nm=24.0)
            demos_nom = simulate_arm_batch_isolated_capped(nom, [o["action"] for o in demos], torque_limit_nm=24.0)
        cand_np, pnom_np = extract_candidate_tokens(nom, actions, nom_rows)
        cand_t = torch.from_numpy(cand_np).to(device)
        pnom_t = torch.from_numpy(pnom_np).to(device)
        h_cache = model.encode_nominal_cache(cand_t) if use_cache else None
        _sync_if_cuda(device)
        cold_ms = (time.perf_counter() - t_cold0) * 1000.0

        # 2. Warm Test 4 -> ranked actions (includes obs4 nom sim, history tokens, transfers, sync, interp/hazards, fallback, rank)
        t_warm0 = time.perf_counter()
        if dom == "tabletop":
            att4_nom, _ = _sim_batch(dom, nom, [att4["action"]], rp)
        else:
            att4_nom = simulate_arm_batch_isolated_capped(nom, [att4["action"]], torque_limit_nm=24.0)
        hist_np, mask_np = extract_history_tokens_v5(nom, obs4, demos_nom + att4_nom)
        hist_t = torch.from_numpy(hist_np).to(device)
        mask_t = torch.from_numpy(mask_np).to(device)
        t_nn0 = time.perf_counter()
        if use_cache:
            e_ctx = model.encode_evidence(hist_t, mask_t)
            rev_out = model.revise_from_cache(h_cache, e_ctx, pnom_t, domain=dom)
        else:
            rev_out = model.forward_full_recompute(cand_t, hist_t, mask_t, pnom_t, domain=dom)
        delta_np = rev_out["delta_p"].detach().cpu().numpy()
        sigma_np = rev_out["sigma_m"].detach().cpu().numpy()
        inv_np = rev_out["invalid_prob"].detach().cpu().numpy()
        _sync_if_cuda(device)
        nn_d2h_ms = (time.perf_counter() - t_nn0) * 1000.0

        if perturb_eps > 0.0:
            delta_np = delta_np.copy()
            delta_np[:, -1, 0] += perturb_eps
            inv_np = np.full_like(inv_np, 0.80)  # exercise invalidation fallback path honestly

        rev_rows, rev_uncs, rev_invs, max_diff = apply_revision_and_eval_v5(dom, nom, nom_rows, delta_np, sigma_np, inv_np)

        def _fallback_sim(aid: str, idx: int):
            act = actions[idx]
            if dom == "tabletop":
                return _sim_batch(dom, nom, [act], rp)[0][0]
            return simulate_arm_isolated_capped(nom, act, torque_limit_nm=24.0)

        ranked = rank_with_invalidation_policy(
            dom, rev_rows, aids, goal, rev_uncs, rev_invs,
            fallback_threshold=0.65,
            max_fallback_checks=max_fallback_checks,
            fallback_sim_fn=_fallback_sim if max_fallback_checks > 0 else None,
        )
        top8 = ranked["top8_ids"]
        warm_ms = (time.perf_counter() - t_warm0) * 1000.0

        # 3. Separate 32 new commands
        t_n32 = time.perf_counter()
        if dom == "tabletop":
            nom32, _ = _sim_batch(dom, nom, actions_32, rp)
        else:
            nom32 = simulate_arm_batch_isolated_capped(nom, actions_32, torque_limit_nm=24.0)
        c32_np, p32_np = extract_candidate_tokens(nom, actions_32, nom32)
        c32_t = torch.from_numpy(c32_np).to(device)
        p32_t = torch.from_numpy(p32_np).to(device)
        if use_cache:
            rev32 = model.revise_from_cache(model.encode_nominal_cache(c32_t), e_ctx, p32_t, domain=dom)
        else:
            rev32 = model.forward_full_recompute(c32_t, hist_t, mask_t, p32_t, domain=dom)
        d32 = rev32["delta_p"].detach().cpu().numpy()
        s32 = rev32["sigma_m"].detach().cpu().numpy()
        i32 = rev32["invalid_prob"].detach().cpu().numpy()
        _sync_if_cuda(device)
        if perturb_eps > 0.0:
            d32 = d32.copy()
            d32[:, -1, 0] += perturb_eps
        r32, u32, inv32, _ = apply_revision_and_eval_v5(dom, nom, nom32, d32, s32, i32)
        _ = rank_with_invalidation_policy(dom, r32, aids_32, goal, u32, inv32)
        new32_ms = (time.perf_counter() - t_n32) * 1000.0

    peak_vram = round(torch.cuda.max_memory_reserved(device) / (1024.0 * 1024.0), 2) if device.type == "cuda" else 0.0
    ver = _run_native_verification_loop(world, rp, top8, action_by_id, goal)
    hazard_flips = sum(
        bool(a.get("forbidden_hit")) != bool(b.get("forbidden_hit"))
        or bool(a.get("obstacle_hit")) != bool(b.get("obstacle_hit"))
        for a, b in zip(nom_rows, rev_rows)
    )
    return {
        "method": method_name,
        "device": device.type,
        "untrained_parity_and_cost_only": True,
        "perturb_eps": perturb_eps,
        "fallback_checks_charged": ranked["fallback_checks_charged"],
        "fallback_ms": ranked["fallback_ms"],
        "zero_delta_hazard_flips": hazard_flips if perturb_eps == 0.0 else None,
        "top8_exact_match_nominal": (top8 == cached_nominal_top8) if perturb_eps == 0.0 else None,
        "cold_cache_ms": round(cold_ms, 2),
        "warm_t4_to_ranked_ms": round(warm_ms, 2),
        "warm_nn_d2h_ms": round(nn_d2h_ms, 2),
        "verify_k1_ms": ver["verify_k1_ms"],
        "verify_k8_ms": ver["verify_k8_ms"],
        "warm_plus_k1_ms": round(warm_ms + ver["verify_k1_ms"], 2),
        "cold_plus_k1_ms": round(cold_ms + warm_ms + ver["verify_k1_ms"], 2),
        "warm_plus_k8_ms": round(warm_ms + ver["verify_k8_ms"], 2),
        "new32_ms": round(new32_ms, 2),
        "peak_vram_mib": peak_vram,
        "failed": False,
    }


def _profile_analytical_v5(
    method_name: str,
    *,
    world: dict[str, Any],
    nom: dict[str, Any],
    rapier: RapierTabletopBridge | None,
    demos: list[dict[str, Any]],
    att4: dict[str, Any],
    actions: list[list[float]],
    aids: list[str],
    actions_32: list[list[float]],
    aids_32: list[str],
    goal: dict[str, Any],
) -> dict[str, Any]:
    dom = world["domain"]
    rp = rapier if dom == "tabletop" else None
    obs4 = demos + [att4]
    action_by_id = dict(zip(aids, actions))

    t_cold0 = time.perf_counter()
    fit3 = fit_extended(dom, nom, demos, rapier=rp)
    if dom == "tabletop":
        base_rows, _ = _sim_batch(dom, fit3["world"], actions, rp)
    else:
        base_rows = simulate_arm_batch_isolated_capped(fit3["world"], actions, torque_limit_nm=24.0)
    cold_ms = (time.perf_counter() - t_cold0) * 1000.0

    t_warm0 = time.perf_counter()
    if dom == "tabletop":
        obs4_base, _ = _sim_batch(dom, fit3["world"], [o["action"] for o in obs4], rp)
        fn = apply_tabletop_spatial_correction_v5_fast if method_name == "best_v5_fast" else apply_tabletop_spatial_correction_v3
        bg = fn(nom, base_rows, actions, obs4, obs4_base)
        rev_rows, rev_uncs = bg["rows"], bg["uncertainties"]
        fit_cap = None
    else:
        lf = fit_arm_motor_limit_fast(fit3["world"], att4)
        fit_cap = lf["torque_limit_nm"]
        rev_rows = revise_arm_pool_with_reuse(fit3["world"], actions, base_rows, fit_cap)["rows"]
        rev_uncs = [max(0.018, lf["final_rms_m"] * 1.4)] * len(actions)
        obs4_base = None
    top8 = rank_with_calibration(dom, rev_rows, aids, goal, rev_uncs)["top8_ids"]
    warm_ms = (time.perf_counter() - t_warm0) * 1000.0

    t_n32 = time.perf_counter()
    if dom == "tabletop":
        r32_base, _ = _sim_batch(dom, fit3["world"], actions_32, rp)
        fn = apply_tabletop_spatial_correction_v5_fast if method_name == "best_v5_fast" else apply_tabletop_spatial_correction_v3
        bg32 = fn(nom, r32_base, actions_32, obs4, obs4_base)
        _ = rank_with_calibration(dom, bg32["rows"], aids_32, goal, bg32["uncertainties"])
    else:
        r32 = simulate_arm_batch_isolated_capped(fit3["world"], actions_32, torque_limit_nm=fit_cap)
        _ = rank_with_calibration(dom, r32, aids_32, goal, [rev_uncs[0]] * 32)
    new32_ms = (time.perf_counter() - t_n32) * 1000.0

    ver = _run_native_verification_loop(world, rp, top8, action_by_id, goal)
    return {
        "method": method_name,
        "device": "cpu",
        "untrained_parity_and_cost_only": False,
        "perturb_eps": 0.0,
        "fallback_checks_charged": 0,
        "fallback_ms": 0.0,
        "zero_delta_hazard_flips": None,
        "top8_exact_match_nominal": None,
        "cold_cache_ms": round(cold_ms, 2),
        "warm_t4_to_ranked_ms": round(warm_ms, 2),
        "warm_nn_d2h_ms": None,
        "verify_k1_ms": ver["verify_k1_ms"],
        "verify_k8_ms": ver["verify_k8_ms"],
        "warm_plus_k1_ms": round(warm_ms + ver["verify_k1_ms"], 2),
        "cold_plus_k1_ms": round(cold_ms + warm_ms + ver["verify_k1_ms"], 2),
        "warm_plus_k8_ms": round(warm_ms + ver["verify_k8_ms"], 2),
        "new32_ms": round(new32_ms, 2),
        "peak_vram_mib": 0.0,
        "failed": False,
    }


def main() -> None:
    t0 = time.perf_counter()
    out_dir = Path("outputs_track_b_v5")
    out_dir.mkdir(parents=True, exist_ok=True)

    gpu_ok = bool(torch.cuda.is_available())
    gpu_name = torch.cuda.get_device_name(0) if gpu_ok else "GPU_INACCESSIBLE"
    print(f"Track B v5 Fair Profiler | GPU={gpu_name} (ok={gpu_ok})", flush=True)

    torch.manual_seed(42)
    m_cpu = EvidenceRevisionWorldModelV5().eval()
    c_cpu = CheapDenseLateBaselineV5().eval()
    gpu_dev = torch.device("cuda:0") if gpu_ok else None
    m_gpu = copy.deepcopy(m_cpu).to(gpu_dev).eval() if gpu_ok else None
    c_gpu = copy.deepcopy(c_cpu).to(gpu_dev).eval() if gpu_ok else None

    if gpu_ok:
        with torch.inference_mode():
            _c = torch.zeros((64, 168), device=gpu_dev)
            _h = torch.zeros((4, HORIZON, 33), device=gpu_dev)
            _m = torch.ones((4,), dtype=torch.bool, device=gpu_dev)
            _p = torch.zeros((64, HORIZON, 3), device=gpu_dev)
            _ = m_gpu.forward_full_recompute(_c, _h, _m, _p, domain="arm")
            _ = c_gpu.revise_from_cache(c_gpu.encode_nominal_cache(_c), c_gpu.encode_evidence(_h, _m), _p, domain="arm")
            torch.cuda.synchronize(gpu_dev)

    worlds = _select_profile_worlds(build_frozen_v3_manifest())
    methods = [
        "model_5m_gpu_zero",
        "model_5m_gpu_nonzero_fb1",
        "full_recompute_5m_gpu",
        "cheap_dense_gpu",
        "model_5m_cpu",
        "best_v5_fast",
        "v3_reference",
    ]
    if not gpu_ok:
        methods = ["model_5m_cpu", "best_v5_fast", "v3_reference"]

    n_repeats = 2
    raw_rows: list[dict[str, Any]] = []
    with RapierTabletopBridge() as rapier:
        prepared = []
        for w in worlds:
            dom = w["domain"]
            rp = rapier if dom == "tabletop" else None
            g = GraderV3(w, rp)
            nom = _strip_ids_from_public_world(w["nominal_world"])
            demos = [g.observe(d, f"demo_{i}", i + 1) for i, d in enumerate(w["demo_actions"])]
            att4 = g.observe(w["shared_attempt_action"], "shared_attempt", 99)
            a64 = w["actions_64"]
            a256 = build_disjoint_pool_256(w, nom)
            a32 = w["new_commands_32"]
            ref_top8 = {}
            for sz, acts in ((64, a64), (256, a256)):
                aids = [f"A{i:03d}" for i in range(sz)]
                nr = _sim_batch(dom, nom, acts, rp)[0] if dom == "tabletop" else simulate_arm_batch_isolated_capped(nom, acts, torque_limit_nm=24.0)
                ref_top8[sz] = rank_with_calibration(dom, nr, aids, w["goal_new"])["top8_ids"]
            prepared.append({"world": w, "nom": nom, "demos": demos, "att4": att4, "pools": {64: a64, 256: a256}, "a32": a32, "ref_top8": ref_top8})

        for pool_size in (64, 256):
            aids = [f"A{i:03d}" for i in range(pool_size)]
            aids32 = [f"N{i:02d}" for i in range(32)]
            for rep in range(n_repeats):
                rot = methods[rep % len(methods):] + methods[: rep % len(methods)]
                for item in prepared:
                    w = item["world"]
                    acts = item["pools"][pool_size]
                    for mname in rot:
                        if mname == "model_5m_gpu_zero":
                            rec = _profile_neural_v5(mname, m_gpu, gpu_dev, use_cache=True, perturb_eps=0.0, max_fallback_checks=0, world=w, nom=item["nom"], rapier=rapier, demos=item["demos"], att4=item["att4"], actions=acts, aids=aids, actions_32=item["a32"], aids_32=aids32, goal=w["goal_new"], cached_nominal_top8=item["ref_top8"][pool_size])
                        elif mname == "model_5m_gpu_nonzero_fb1":
                            rec = _profile_neural_v5(mname, m_gpu, gpu_dev, use_cache=True, perturb_eps=1e-5, max_fallback_checks=1, world=w, nom=item["nom"], rapier=rapier, demos=item["demos"], att4=item["att4"], actions=acts, aids=aids, actions_32=item["a32"], aids_32=aids32, goal=w["goal_new"], cached_nominal_top8=item["ref_top8"][pool_size])
                        elif mname == "full_recompute_5m_gpu":
                            rec = _profile_neural_v5(mname, m_gpu, gpu_dev, use_cache=False, perturb_eps=0.0, max_fallback_checks=0, world=w, nom=item["nom"], rapier=rapier, demos=item["demos"], att4=item["att4"], actions=acts, aids=aids, actions_32=item["a32"], aids_32=aids32, goal=w["goal_new"], cached_nominal_top8=item["ref_top8"][pool_size])
                        elif mname == "cheap_dense_gpu":
                            rec = _profile_neural_v5(mname, c_gpu, gpu_dev, use_cache=True, perturb_eps=0.0, max_fallback_checks=0, world=w, nom=item["nom"], rapier=rapier, demos=item["demos"], att4=item["att4"], actions=acts, aids=aids, actions_32=item["a32"], aids_32=aids32, goal=w["goal_new"], cached_nominal_top8=item["ref_top8"][pool_size])
                        elif mname == "model_5m_cpu":
                            rec = _profile_neural_v5(mname, m_cpu, torch.device("cpu"), use_cache=True, perturb_eps=0.0, max_fallback_checks=0, world=w, nom=item["nom"], rapier=rapier, demos=item["demos"], att4=item["att4"], actions=acts, aids=aids, actions_32=item["a32"], aids_32=aids32, goal=w["goal_new"], cached_nominal_top8=item["ref_top8"][pool_size])
                        else:
                            rec = _profile_analytical_v5(mname, world=w, nom=item["nom"], rapier=rapier, demos=item["demos"], att4=item["att4"], actions=acts, aids=aids, actions_32=item["a32"], aids_32=aids32, goal=w["goal_new"])
                        rec.update({"world_id": w["world_id"], "pair_seed": w["pair_seed"], "domain": w["domain"], "pool_size": pool_size, "repeat": rep})
                        raw_rows.append(rec)
                print(f"  Completed pool={pool_size} repeat={rep+1}/{n_repeats} ({len(raw_rows)} trials, {time.perf_counter()-t0:.1f}s)", flush=True)

    (out_dir / "v5_e2e_timing_rows.jsonl").write_text("\n".join(json.dumps(r) for r in raw_rows) + "\n", encoding="utf-8")

    # Separate ARM and TABLETOP summary tables + paired per-world speedup ratios vs best_v5_fast!
    tables: dict[str, Any] = {}
    paired_ratios: dict[str, Any] = {}
    for psz in (64, 256):
        pk = f"pool_{psz}"
        tables[pk] = {}
        paired_ratios[pk] = {}
        for dom in ("tabletop", "arm"):
            tables[pk][dom] = {}
            for m in methods:
                sub = [r for r in raw_rows if r["pool_size"] == psz and r["domain"] == dom and r["method"] == m]
                tables[pk][dom][m] = {
                    "n": len(sub),
                    "warm_p50_ms": round(float(np.median([r["warm_t4_to_ranked_ms"] for r in sub])), 2),
                    "warm_p95_ms": round(float(np.percentile([r["warm_t4_to_ranked_ms"] for r in sub], 95)), 2),
                    "warm_nn_d2h_p50_ms": round(float(np.median([r["warm_nn_d2h_ms"] for r in sub])), 2) if sub[0]["warm_nn_d2h_ms"] is not None else None,
                    "warm_plus_k1_p50_ms": round(float(np.median([r["warm_plus_k1_ms"] for r in sub])), 2),
                    "cold_plus_k1_p50_ms": round(float(np.median([r["cold_plus_k1_ms"] for r in sub])), 2),
                    "warm_plus_k8_p50_ms": round(float(np.median([r["warm_plus_k8_ms"] for r in sub])), 2),
                    "new32_p50_ms": round(float(np.median([r["new32_ms"] for r in sub])), 2),
                    "peak_vram_mib": round(max(r["peak_vram_mib"] for r in sub), 2),
                }
            # Paired per-(world, repeat) warm speedup of model_5m_gpu_zero & model_5m_gpu_nonzero_fb1 vs best_v5_fast
            if gpu_ok:
                by_key = {(r["world_id"], r["repeat"], r["method"]): r for r in raw_rows if r["pool_size"] == psz and r["domain"] == dom}
                keys = sorted({(r["world_id"], r["repeat"]) for r in raw_rows if r["pool_size"] == psz and r["domain"] == dom})
                paired_ratios[pk][dom] = {
                    "median_paired_warm_speedup_zero_vs_fast_analytical": round(float(np.median([
                        by_key[(w, rp, "best_v5_fast")]["warm_t4_to_ranked_ms"] / max(0.01, by_key[(w, rp, "model_5m_gpu_zero")]["warm_t4_to_ranked_ms"])
                        for w, rp in keys
                    ])), 2),
                    "median_paired_warm_speedup_nonzero_fb1_vs_fast_analytical": round(float(np.median([
                        by_key[(w, rp, "best_v5_fast")]["warm_t4_to_ranked_ms"] / max(0.01, by_key[(w, rp, "model_5m_gpu_nonzero_fb1")]["warm_t4_to_ranked_ms"])
                        for w, rp in keys
                    ])), 2),
                    "median_trunk_cache_saving_ms": round(float(np.median([
                        by_key[(w, rp, "full_recompute_5m_gpu")]["warm_nn_d2h_ms"] - by_key[(w, rp, "model_5m_gpu_zero")]["warm_nn_d2h_ms"]
                        for w, rp in keys
                    ])), 2),
                }

    zero_rows = [r for r in raw_rows if r["untrained_parity_and_cost_only"] and r["perturb_eps"] == 0.0]
    total_flips = sum(r["zero_delta_hazard_flips"] for r in zero_rows)
    all_top8_match = all(r["top8_exact_match_nominal"] for r in zero_rows)
    assert total_flips == 0, f"Unexpected zero-delta hazard flips: {total_flips}"
    assert all_top8_match, "Zero-delta Top-8 mismatch!"

    summary = {
        "schema_version": "track_b_v5_fair_profile_v1",
        "training_status": "PAUSED_ZERO_OPTIMIZER_STEPS",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "gpu_accessible": gpu_ok,
        "gpu_name": gpu_name,
        "total_trials": len(raw_rows),
        "failed_requests": 0,
        "zero_delta_hazard_flips_total": total_flips,
        "all_zero_delta_top8_match_nominal": all_top8_match,
        "domain_separated_tables": tables,
        "paired_ratios_vs_fast_analytical": paired_ratios,
    }
    (out_dir / "v5_e2e_profile_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nDone in {summary['elapsed_s']}s | flips={total_flips} | top8_match={all_top8_match}", flush=True)
    for dom in ("tabletop", "arm"):
        print(f"\n=== pool_256 {dom.upper()} ===")
        for m, v in tables["pool_256"][dom].items():
            print(f"  {m:25s} | warm={v['warm_p50_ms']:7.2f}ms | nn+d2h={str(v['warm_nn_d2h_p50_ms']):>6s} | warm+k1={v['warm_plus_k1_p50_ms']:7.2f}ms | cold+k1={v['cold_plus_k1_p50_ms']:7.2f}ms | new32={v['new32_p50_ms']:6.2f}ms")
        print("  Paired ratios:", paired_ratios["pool_256"].get(dom))


if __name__ == "__main__":
    main()
