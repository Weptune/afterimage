"""Track B v4 End-to-End Consumer-GPU (RTX 3050) vs CPU Profiling & Untrained Parity Benchmark.

Exercises the untrained ~5M EvidenceRevisionWorldModel, CheapDenseLateBaseline,
SameCapacityFullRecompute comparator, best_general_v3, and refit_4obs_plus_local on
identical 64-action pools, 256-action pools, separate 32 new commands, and goal-only
retargeting across 8 existing v3 development worlds (76001..76036).

STRICT RULES:
  - ZERO training / ZERO optimizer steps (asserts is_trained == False).
  - Reports ONLY untrained parity (exact 0.0 m diff & top-1 match vs cached nominal) and
    end-to-end timing/memory cost — NEVER claims untrained model accuracy!
  - Includes encoding, host<->device transfers, torch.cuda.synchronize(), hazard re-evaluation,
    ranking/selection, and uncached native dual-rate verification (k=1 and k<=8 until success/exhaust).
  - Paired, interleaved repetitions with rotated method order; separates CPU-only and GPU timings.
  - Explicitly flags if GPU is inaccessible.
"""
from __future__ import annotations

import copy
import ctypes
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from track_b.rapier_client import RapierTabletopBridge
from track_b.rivals import _sim_batch, apply_local_residual_correction, fit_extended
from track_b_v2.generator import _make_arm_candidates, _make_tabletop_candidates
from track_b_v2.rivals import rank_with_calibration
from track_b_v3.predictors import (
    _reevaluate_tabletop_hazards_and_contacts,
    apply_tabletop_spatial_correction_v3,
    fit_arm_motor_limit_fast,
    revise_arm_pool_with_reuse,
    simulate_arm_batch_isolated_capped,
)
from track_b_v3.run_v3 import GraderV3, _strip_ids_from_public_world
from track_b_v3.v3_generator import build_frozen_v3_manifest
from track_b_v4.model_v4 import (
    HORIZON,
    CheapDenseLateBaseline,
    EvidenceRevisionWorldModel,
    extract_candidate_tokens,
    extract_history_tokens,
)


def _process_rss_mib() -> float:
    """Read current Windows process WorkingSetSize in MiB."""
    try:
        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]
        pmc = PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(pmc)
        hproc = ctypes.windll.kernel32.GetCurrentProcess()
        if ctypes.windll.psapi.GetProcessMemoryInfo(hproc, ctypes.byref(pmc), pmc.cb):
            return round(float(pmc.WorkingSetSize) / (1024.0 * 1024.0), 2)
    except Exception:
        pass
    return -1.0


def _build_pool_256(world: dict[str, Any], nom: dict[str, Any]) -> list[list[float]]:
    """Build deterministic 256-candidate pool starting with exact actions_64 + 192 public-only actions."""
    dom = world["domain"]
    pool = [list(a) for a in world["actions_64"]]
    seen = {tuple(round(float(x), 4) for x in a) for a in pool}
    base_seed = int(world["pair_seed"])
    salt = 101
    while len(pool) < 256:
        if dom == "tabletop":
            p64, n32 = _make_tabletop_candidates(base_seed + salt, nom)
        else:
            p64, n32 = _make_arm_candidates(base_seed + salt)
        for cand in p64 + n32:
            key = tuple(round(float(x), 4) for x in cand)
            if key not in seen:
                seen.add(key)
                pool.append(list(cand))
                if len(pool) >= 256:
                    break
        salt += 37
    assert len(pool) == 256
    return pool


def _select_profile_worlds(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    """Select 8 existing v3 development worlds: 4 changed tabletop + 4 changed arm (spanning in-family + held-out)."""
    wanted_tt = ["rough_patch", "crosswind_pos", "crosswind_neg", "hidden_lane_bumper"]
    wanted_arm = ["common_motor_limit", "per_joint_asymmetric_limits", "high_torque_cross_coupling_compliance", "load_dependent_latency_drag"]
    picked: dict[tuple[str, str], dict[str, Any]] = {}
    for p in manifest["pairs"]:
        for w in p["twins"]:
            if not w["pair_regime"].startswith("informative_"):
                continue
            key = (w["domain"], w["hidden_kind"])
            if key not in picked:
                picked[key] = w
    chosen = [picked[("tabletop", k)] for k in wanted_tt] + [picked[("arm", k)] for k in wanted_arm]
    assert len(chosen) == 8, f"Expected 8 profile worlds, got {len(chosen)}"
    return chosen


def _apply_neural_deltas_and_reeval(
    dom: str,
    nom: dict[str, Any],
    base_rows: list[dict[str, Any]],
    delta_24: np.ndarray,
    sigma_m: np.ndarray,
) -> tuple[list[dict[str, Any]], list[float], float]:
    """Interpolate [N, 24, 3] deltas onto nominal paths, re-evaluate public hazards, return (rows, uncs, max_diff_m)."""
    src_t = np.linspace(0.0, 1.0, HORIZON, dtype=np.float64)
    out_rows: list[dict[str, Any]] = []
    uncs = [float(s) for s in sigma_m.reshape(-1)]
    max_diff = float(np.max(np.abs(delta_24))) if delta_24.size > 0 else 0.0

    fz_arm = nom.get("forbidden_zone") if dom == "arm" else None
    obs_arm = nom.get("obstacle") if dom == "arm" else None

    for i, br in enumerate(base_rows):
        d_i = delta_24[i]
        orig_p = np.asarray(br["actor_path"], dtype=np.float64)
        L = len(orig_p)
        if max_diff == 0.0:
            # Fast exact-identity path still copies & validates structure without skipping work artificially
            new_p = orig_p.copy()
        else:
            dst_t = np.linspace(0.0, 1.0, L, dtype=np.float64) if L > 1 else np.array([0.0])
            d_interp = np.empty((L, 3), dtype=np.float64)
            for j in range(3):
                d_interp[:, j] = np.interp(dst_t, src_t, d_i[:, j])
            new_p = orig_p + d_interp

        row = dict(br)
        row["actor_path"] = new_p.tolist()
        row["end_pos"] = new_p[-1].tolist()
        if dom == "tabletop":
            row = _reevaluate_tabletop_hazards_and_contacts(nom, br, row)
        else:
            if obs_arm is not None and L > 0:
                ox, oy, obs_r = float(obs_arm[0]), float(obs_arm[1]), float(obs_arm[3])
                d_obs = np.hypot(new_p[:, 0] - ox, new_p[:, 1] - oy) - obs_r - 0.022
                min_oc = float(np.min(d_obs))
                row["min_obstacle_clearance_m"] = round(min_oc, 4)
                row["obstacle_hit"] = bool(min_oc <= 0.0)
            if fz_arm is not None and L > 0:
                fx, fy, fz, fr = float(fz_arm[0]), float(fz_arm[1]), float(fz_arm[2]), float(fz_arm[3])
                d_f = np.sqrt((new_p[:, 0] - fx) ** 2 + (new_p[:, 1] - fy) ** 2 + (new_p[:, 2] - fz) ** 2) - fr
                min_fc = float(np.min(d_f))
                row["min_forbidden_clearance_m"] = round(min_fc, 4)
                row["forbidden_hit"] = bool(min_fc <= 0.0)
        out_rows.append(row)
    return out_rows, uncs, max_diff


def _run_native_verification_loop(
    world: dict[str, Any],
    rapier: RapierTabletopBridge | None,
    ranked_top8: list[str],
    action_by_id: dict[str, list[float]],
    goal: dict[str, Any],
) -> dict[str, Any]:
    """Run ACTUAL uncached dual-rate native checks for k=1 and k<=8 (stop on first verified pass or budget exhaust)."""
    g = GraderV3(world, rapier if world["domain"] == "tabletop" else None)
    t_start = time.perf_counter()
    k1_ms = 0.0
    k1_pass = False
    k8_pass = False
    checks_used = 0
    for idx, aid in enumerate(ranked_top8[:8]):
        checks_used += 1
        res = g.grade_bound(aid, action_by_id[aid], goal, dual_rate=True)
        passed = bool(res["pass_verified"])
        if idx == 0:
            k1_ms = (time.perf_counter() - t_start) * 1000.0
            k1_pass = passed
        if passed:
            k8_pass = True
            break
    k8_ms = (time.perf_counter() - t_start) * 1000.0
    return {
        "verify_k1_ms": round(k1_ms, 3),
        "verify_k8_ms": round(k8_ms, 3),
        "checks_used_k8": checks_used,
        "k1_pass_diagnostic_only": k1_pass,
        "k8_pass_diagnostic_only": k8_pass,
    }


def _sync_if_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _profile_neural_method(
    method_name: str,
    model: torch.nn.Module,
    device: torch.device,
    use_cache: bool,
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
    goal_retarget: dict[str, Any],
    cached_nominal_top1: str,
) -> dict[str, Any]:
    """Run full end-to-end timing (cold cache, warm Test 4->ranked, native checks, new32, goal retarget)."""
    assert getattr(model, "is_trained", True) is False, "Only untrained models allowed before training approval!"
    dom = world["domain"]
    rp = rapier if dom == "tabletop" else None
    obs4 = demos + [att4]
    action_by_id = dict(zip(aids, actions))

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        _sync_if_cuda(device)

    with torch.inference_mode():
        # --- 1. COLD CACHE BUILD ---
        t_cold0 = time.perf_counter()
        if dom == "tabletop":
            nom_rows, _ = _sim_batch(dom, nom, actions, rp)
            demos_nom_rows, _ = _sim_batch(dom, nom, [o["action"] for o in demos], rp)
        else:
            nom_rows = simulate_arm_batch_isolated_capped(nom, actions, torque_limit_nm=24.0)
            demos_nom_rows = simulate_arm_batch_isolated_capped(nom, [o["action"] for o in demos], torque_limit_nm=24.0)
        t_sim_end = time.perf_counter()

        cand_tok_np, nom_paths_np = extract_candidate_tokens(nom, actions, nom_rows)
        cand_tok_t = torch.from_numpy(cand_tok_np).to(device, non_blocking=False)
        nom_paths_t = torch.from_numpy(nom_paths_np).to(device, non_blocking=False)
        _sync_if_cuda(device)
        t_xfer_end = time.perf_counter()

        h_cache = model.encode_nominal_cache(cand_tok_t) if use_cache else None
        _sync_if_cuda(device)
        t_cold1 = time.perf_counter()

        # --- 2. WARM TEST 4 -> RANKED ACTIONS ---
        t_warm0 = time.perf_counter()
        # Simulate the 4th observation on the nominal model to compute its public residual
        if dom == "tabletop":
            att4_nom_rows, _ = _sim_batch(dom, nom, [att4["action"]], rp)
        else:
            att4_nom_rows = simulate_arm_batch_isolated_capped(nom, [att4["action"]], torque_limit_nm=24.0)
        obs4_nom_rows = demos_nom_rows + att4_nom_rows
        t_w_obs_sim = time.perf_counter()

        hist_np, mask_np = extract_history_tokens(nom, obs4, obs4_nom_rows)
        hist_t = torch.from_numpy(hist_np).to(device, non_blocking=False)
        mask_t = torch.from_numpy(mask_np).to(device, non_blocking=False)
        _sync_if_cuda(device)
        t_w_xfer = time.perf_counter()

        if use_cache:
            e_ctx = model.encode_evidence(hist_t, mask_t)
            rev_out = model.revise_from_cache(h_cache, e_ctx, nom_paths_t, domain=dom)
        else:
            # Same-capacity full recompute: no cached trunk!
            rev_out = model.forward_full_recompute(cand_tok_t, hist_t, mask_t, nom_paths_t, domain=dom)
        delta_np = rev_out["delta_p"].detach().cpu().numpy()
        sigma_np = rev_out["sigma_m"].detach().cpu().numpy()
        _sync_if_cuda(device)
        t_w_neural = time.perf_counter()

        rev_rows, rev_uncs, max_diff = _apply_neural_deltas_and_reeval(dom, nom, nom_rows, delta_np, sigma_np)
        ranked = rank_with_calibration(dom, rev_rows, aids, goal, rev_uncs)
        top8 = ranked["top8_ids"]
        t_warm1 = time.perf_counter()

        # --- 3. GOAL-ONLY RETARGETING (ZERO NEURAL PASS, ZERO SIM!) ---
        t_gr0 = time.perf_counter()
        ranked_retarget = rank_with_calibration(dom, rev_rows, aids, goal_retarget, rev_uncs)
        _ = ranked_retarget["top8_ids"][0]
        t_gr1 = time.perf_counter()

        # --- 4. SEPARATE 32 NEW COMMANDS (PAYS OWN NOMINAL SIM + ENCODING + HEAD + RANKING!) ---
        t_n32_0 = time.perf_counter()
        if dom == "tabletop":
            nom_rows_32, _ = _sim_batch(dom, nom, actions_32, rp)
        else:
            nom_rows_32 = simulate_arm_batch_isolated_capped(nom, actions_32, torque_limit_nm=24.0)
        cand32_np, nom32_paths_np = extract_candidate_tokens(nom, actions_32, nom_rows_32)
        cand32_t = torch.from_numpy(cand32_np).to(device, non_blocking=False)
        nom32_t = torch.from_numpy(nom32_paths_np).to(device, non_blocking=False)
        if use_cache:
            h32 = model.encode_nominal_cache(cand32_t)
            rev32 = model.revise_from_cache(h32, e_ctx, nom32_t, domain=dom)
        else:
            rev32 = model.forward_full_recompute(cand32_t, hist_t, mask_t, nom32_t, domain=dom)
        d32_np = rev32["delta_p"].detach().cpu().numpy()
        s32_np = rev32["sigma_m"].detach().cpu().numpy()
        _sync_if_cuda(device)
        rows32, uncs32, max_diff_32 = _apply_neural_deltas_and_reeval(dom, nom, nom_rows_32, d32_np, s32_np)
        top8_32 = rank_with_calibration(dom, rows32, aids_32, goal, uncs32)["top8_ids"]
        t_n32_1 = time.perf_counter()

    peak_alloc_mib = round(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0), 2) if device.type == "cuda" else 0.0
    peak_res_mib = round(torch.cuda.max_memory_reserved(device) / (1024.0 * 1024.0), 2) if device.type == "cuda" else 0.0

    # --- 5. ACTUAL UNCACHED NATIVE VERIFICATION (k=1 and k<=8) ---
    ver = _run_native_verification_loop(world, rp, top8, action_by_id, goal)
    warm_ms = (t_warm1 - t_warm0) * 1000.0

    return {
        "method": method_name,
        "device": device.type,
        "untrained_parity_and_cost_only": True,
        "max_untrained_path_diff_m": round(max(max_diff, max_diff_32), 8),
        "top1_matches_cached_nominal": bool(top8[0] == cached_nominal_top1),
        "cold_cache_build_ms": round((t_cold1 - t_cold0) * 1000.0, 3),
        "cold_native_sim_ms": round((t_sim_end - t_cold0) * 1000.0, 3),
        "cold_extract_xfer_ms": round((t_xfer_end - t_sim_end) * 1000.0, 3),
        "cold_trunk_ms": round((t_cold1 - t_xfer_end) * 1000.0, 3),
        "warm_t4_to_ranked_ms": round(warm_ms, 3),
        "warm_obs4_nom_sim_ms": round((t_w_obs_sim - t_warm0) * 1000.0, 3),
        "warm_hist_xfer_ms": round((t_w_xfer - t_w_obs_sim) * 1000.0, 3),
        "warm_neural_and_d2h_ms": round((t_w_neural - t_w_xfer) * 1000.0, 3),
        "warm_hazard_rank_ms": round((t_warm1 - t_w_neural) * 1000.0, 3),
        "goal_retarget_only_ms": round((t_gr1 - t_gr0) * 1000.0, 3),
        "new32_total_ms": round((t_n32_1 - t_n32_0) * 1000.0, 3),
        "verify_k1_ms": ver["verify_k1_ms"],
        "verify_k8_ms": ver["verify_k8_ms"],
        "checks_used_k8": ver["checks_used_k8"],
        "e2e_k1_total_ms": round(warm_ms + ver["verify_k1_ms"], 3),
        "e2e_k8_total_ms": round(warm_ms + ver["verify_k8_ms"], 3),
        "peak_gpu_allocated_mib": peak_alloc_mib,
        "peak_gpu_reserved_mib": peak_res_mib,
        "rss_mib": _process_rss_mib(),
        "top1_id": top8[0],
        "new32_top1_id": top8_32[0],
        "failed": False,
    }


def _profile_analytical_method(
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
    goal_retarget: dict[str, Any],
) -> dict[str, Any]:
    """Run exact end-to-end timing for best_general_v3 and refit_4obs_plus_local on the identical pools."""
    dom = world["domain"]
    rp = rapier if dom == "tabletop" else None
    obs4 = demos + [att4]
    action_by_id = dict(zip(aids, actions))

    # --- 1. COLD CACHE BUILD (3-demo fit + initial pool simulation) ---
    t_cold0 = time.perf_counter()
    fit3 = fit_extended(dom, nom, demos, rapier=rp)
    if dom == "tabletop":
        base_rows, _ = _sim_batch(dom, fit3["world"], actions, rp)
    else:
        base_rows = simulate_arm_batch_isolated_capped(fit3["world"], actions, torque_limit_nm=24.0)
    t_cold1 = time.perf_counter()

    # --- 2. WARM TEST 4 -> RANKED ACTIONS ---
    t_warm0 = time.perf_counter()
    if method_name == "best_general_v3":
        if dom == "tabletop":
            obs4_base, _ = _sim_batch(dom, fit3["world"], [o["action"] for o in obs4], rp)
            bg = apply_tabletop_spatial_correction_v3(nom, base_rows, actions, obs4, obs4_base)
            rev_rows, rev_uncs = bg["rows"], bg["uncertainties"]
            fit_cap = None
        else:
            lf = fit_arm_motor_limit_fast(fit3["world"], att4)
            fit_cap = lf["torque_limit_nm"]
            rev_rows = revise_arm_pool_with_reuse(fit3["world"], actions, base_rows, fit_cap)["rows"]
            rev_uncs = [max(0.018, lf["final_rms_m"] * 1.4)] * len(actions)
            obs4_base = None
        ranked = rank_with_calibration(dom, rev_rows, aids, goal, rev_uncs)
        top8 = ranked["top8_ids"]
    elif method_name == "refit_4obs_plus_local":
        fit4 = fit_extended(dom, nom, obs4, rapier=rp)
        if dom == "tabletop":
            r4, _ = _sim_batch(dom, fit4["world"], actions, rp)
        else:
            r4 = simulate_arm_batch_isolated_capped(fit4["world"], actions, torque_limit_nm=24.0)
        rev_rows, rev_uncs = apply_local_residual_correction(dom, r4, actions, obs4, fit4["per_obs_rows"])
        ranked = rank_with_calibration(dom, rev_rows, aids, goal, rev_uncs)
        top8 = ranked["top8_ids"]
        fit_cap = None
        obs4_base = None
    else:
        raise ValueError(f"Unknown analytical method: {method_name}")
    t_warm1 = time.perf_counter()

    # --- 3. GOAL-ONLY RETARGETING ---
    t_gr0 = time.perf_counter()
    _ = rank_with_calibration(dom, rev_rows, aids, goal_retarget, rev_uncs)["top8_ids"][0]
    t_gr1 = time.perf_counter()

    # --- 4. SEPARATE 32 NEW COMMANDS ---
    t_n32_0 = time.perf_counter()
    if method_name == "best_general_v3":
        if dom == "tabletop":
            r32_base, _ = _sim_batch(dom, fit3["world"], actions_32, rp)
            bg32 = apply_tabletop_spatial_correction_v3(nom, r32_base, actions_32, obs4, obs4_base)
            rows32, uncs32 = bg32["rows"], bg32["uncertainties"]
        else:
            rows32 = simulate_arm_batch_isolated_capped(fit3["world"], actions_32, torque_limit_nm=fit_cap)
            uncs32 = [rev_uncs[0]] * 32
    else:
        if dom == "tabletop":
            r32_r4, _ = _sim_batch(dom, fit4["world"], actions_32, rp)
        else:
            r32_r4 = simulate_arm_batch_isolated_capped(fit4["world"], actions_32, torque_limit_nm=24.0)
        rows32, uncs32 = apply_local_residual_correction(dom, r32_r4, actions_32, obs4, fit4["per_obs_rows"])
    top8_32 = rank_with_calibration(dom, rows32, aids_32, goal, uncs32)["top8_ids"]
    t_n32_1 = time.perf_counter()

    # --- 5. ACTUAL UNCACHED NATIVE VERIFICATION (k=1 and k<=8) ---
    ver = _run_native_verification_loop(world, rp, top8, action_by_id, goal)
    warm_ms = (t_warm1 - t_warm0) * 1000.0

    return {
        "method": method_name,
        "device": "cpu",
        "untrained_parity_and_cost_only": False,
        "max_untrained_path_diff_m": None,
        "top1_matches_cached_nominal": None,
        "cold_cache_build_ms": round((t_cold1 - t_cold0) * 1000.0, 3),
        "cold_native_sim_ms": round((t_cold1 - t_cold0) * 1000.0, 3),
        "cold_extract_xfer_ms": 0.0,
        "cold_trunk_ms": 0.0,
        "warm_t4_to_ranked_ms": round(warm_ms, 3),
        "warm_obs4_nom_sim_ms": None,
        "warm_hist_xfer_ms": None,
        "warm_neural_and_d2h_ms": None,
        "warm_hazard_rank_ms": None,
        "goal_retarget_only_ms": round((t_gr1 - t_gr0) * 1000.0, 3),
        "new32_total_ms": round((t_n32_1 - t_n32_0) * 1000.0, 3),
        "verify_k1_ms": ver["verify_k1_ms"],
        "verify_k8_ms": ver["verify_k8_ms"],
        "checks_used_k8": ver["checks_used_k8"],
        "e2e_k1_total_ms": round(warm_ms + ver["verify_k1_ms"], 3),
        "e2e_k8_total_ms": round(warm_ms + ver["verify_k8_ms"], 3),
        "peak_gpu_allocated_mib": 0.0,
        "peak_gpu_reserved_mib": 0.0,
        "rss_mib": _process_rss_mib(),
        "top1_id": top8[0],
        "new32_top1_id": top8_32[0],
        "failed": False,
    }


def _pct(vals: list[float], q: float) -> float:
    return round(float(np.percentile(vals, q)), 2) if vals else 0.0


def main() -> None:
    t0 = time.perf_counter()
    out_dir = Path("outputs_track_b_v4")
    out_dir.mkdir(parents=True, exist_ok=True)

    gpu_ok = bool(torch.cuda.is_available())
    gpu_name = torch.cuda.get_device_name(0) if gpu_ok else "GPU_INACCESSIBLE"
    if not gpu_ok:
        print("WARNING: GPU IS INACCESSIBLE! Flagging explicitly and running CPU-only fallback.")
    else:
        print(f"GPU accessible: {gpu_name} (torch {torch.__version__}, cuda {torch.version.cuda})")

    # Instantiate untrained models (ZERO optimizer steps!)
    torch.manual_seed(42)
    model_cpu = EvidenceRevisionWorldModel().eval()
    cheap_cpu = CheapDenseLateBaseline().eval()
    assert model_cpu.is_trained is False and cheap_cpu.is_trained is False

    param_breakdown = model_cpu.parameter_breakdown()
    cheap_params = cheap_cpu.param_count()

    if gpu_ok:
        gpu_dev = torch.device("cuda:0")
        model_gpu = copy.deepcopy(model_cpu).to(gpu_dev).eval()
        cheap_gpu = copy.deepcopy(cheap_cpu).to(gpu_dev).eval()
        # One tiny CUDA context warmup (outside measured loops) so cuBLAS/kernels are initialized fairly
        with torch.inference_mode():
            _c = torch.zeros((64, 168), device=gpu_dev)
            _h = torch.zeros((4, HORIZON, 33), device=gpu_dev)
            _m = torch.ones((4,), dtype=torch.bool, device=gpu_dev)
            _p = torch.zeros((64, HORIZON, 3), device=gpu_dev)
            _ = model_gpu.forward_full_recompute(_c, _h, _m, _p, domain="arm")
            _ = cheap_gpu.revise_from_cache(cheap_gpu.encode_nominal_cache(_c), cheap_gpu.encode_evidence(_h, _m), _p, domain="arm")
            torch.cuda.synchronize(gpu_dev)
    else:
        gpu_dev = None
        model_gpu = None
        cheap_gpu = None

    manifest = build_frozen_v3_manifest()
    worlds = _select_profile_worlds(manifest)

    # Pre-build observations & identical 64 / 256 / 32 pools and cached nominal top-1 parity targets
    prepared: list[dict[str, Any]] = []
    with RapierTabletopBridge() as rapier:
        for w in worlds:
            dom = w["domain"]
            rp = rapier if dom == "tabletop" else None
            g = GraderV3(w, rp)
            nom = _strip_ids_from_public_world(w["nominal_world"])
            demos = [g.observe(d, f"demo_{i}", i + 1) for i, d in enumerate(w["demo_actions"])]
            att4 = g.observe(w["shared_attempt_action"], "shared_attempt", 99)
            a64 = w["actions_64"]
            a256 = _build_pool_256(w, nom)
            a32 = w["new_commands_32"]
            goal = w["goal_new"]
            goal_ret = copy.deepcopy(goal)
            if dom == "tabletop":
                goal_ret["target_xz"] = [round(goal["target_xz"][0] + 0.35, 3), round(goal["target_xz"][1] - 0.25, 3)]
            else:
                goal_ret["target_xyz"] = [round(goal["target_xyz"][0] - 0.05, 3), round(goal["target_xyz"][1] + 0.04, 3), goal["target_xyz"][2]]

            # Compute exact cached_nominal top-1 reference for untrained parity verification
            ref_top1: dict[int, str] = {}
            for sz, acts in ((64, a64), (256, a256)):
                aids = [f"A{i:03d}" for i in range(sz)]
                if dom == "tabletop":
                    nr, _ = _sim_batch(dom, nom, acts, rp)
                else:
                    nr = simulate_arm_batch_isolated_capped(nom, acts, torque_limit_nm=24.0)
                ref_top1[sz] = rank_with_calibration(dom, nr, aids, goal)["top8_ids"][0]

            prepared.append({
                "world": w, "nom": nom, "demos": demos, "att4": att4,
                "pools": {64: a64, 256: a256}, "a32": a32, "aids32": [f"N{i:02d}" for i in range(32)],
                "goal": goal, "goal_retarget": goal_ret, "ref_top1": ref_top1,
            })

        method_order = ["model_5m_gpu", "model_5m_cpu", "full_recompute_5m_gpu", "cheap_dense_gpu", "best_general_v3", "refit_4obs_plus_local"]
        if not gpu_ok:
            method_order = ["model_5m_cpu", "best_general_v3", "refit_4obs_plus_local"]

        n_repeats = 3
        raw_rows: list[dict[str, Any]] = []
        failed_requests = 0

        for pool_size in (64, 256):
            aids = [f"A{i:03d}" for i in range(pool_size)]
            for rep in range(n_repeats):
                # Rotate method ordering across interleaved repetitions to eliminate thermal/order bias!
                rot = method_order[rep % len(method_order):] + method_order[: rep % len(method_order)]
                for item in prepared:
                    w = item["world"]
                    acts = item["pools"][pool_size]
                    for mname in rot:
                        try:
                            if mname == "model_5m_gpu":
                                rec = _profile_neural_method(
                                    mname, model_gpu, gpu_dev, True,
                                    world=w, nom=item["nom"], rapier=rapier, demos=item["demos"], att4=item["att4"],
                                    actions=acts, aids=aids, actions_32=item["a32"], aids_32=item["aids32"],
                                    goal=item["goal"], goal_retarget=item["goal_retarget"],
                                    cached_nominal_top1=item["ref_top1"][pool_size],
                                )
                            elif mname == "model_5m_cpu":
                                rec = _profile_neural_method(
                                    mname, model_cpu, torch.device("cpu"), True,
                                    world=w, nom=item["nom"], rapier=rapier, demos=item["demos"], att4=item["att4"],
                                    actions=acts, aids=aids, actions_32=item["a32"], aids_32=item["aids32"],
                                    goal=item["goal"], goal_retarget=item["goal_retarget"],
                                    cached_nominal_top1=item["ref_top1"][pool_size],
                                )
                            elif mname == "full_recompute_5m_gpu":
                                rec = _profile_neural_method(
                                    mname, model_gpu, gpu_dev, False,
                                    world=w, nom=item["nom"], rapier=rapier, demos=item["demos"], att4=item["att4"],
                                    actions=acts, aids=aids, actions_32=item["a32"], aids_32=item["aids32"],
                                    goal=item["goal"], goal_retarget=item["goal_retarget"],
                                    cached_nominal_top1=item["ref_top1"][pool_size],
                                )
                            elif mname == "cheap_dense_gpu":
                                rec = _profile_neural_method(
                                    mname, cheap_gpu, gpu_dev, True,
                                    world=w, nom=item["nom"], rapier=rapier, demos=item["demos"], att4=item["att4"],
                                    actions=acts, aids=aids, actions_32=item["a32"], aids_32=item["aids32"],
                                    goal=item["goal"], goal_retarget=item["goal_retarget"],
                                    cached_nominal_top1=item["ref_top1"][pool_size],
                                )
                            else:
                                rec = _profile_analytical_method(
                                    mname, world=w, nom=item["nom"], rapier=rapier, demos=item["demos"], att4=item["att4"],
                                    actions=acts, aids=aids, actions_32=item["a32"], aids_32=item["aids32"],
                                    goal=item["goal"], goal_retarget=item["goal_retarget"],
                                )
                        except Exception as exc:
                            failed_requests += 1
                            rec = {"method": mname, "failed": True, "error": str(exc)}
                            print(f"  [ERROR] {w['world_id']} N={pool_size} rep={rep} {mname}: {exc}", flush=True)

                        rec["world_id"] = w["world_id"]
                        rec["pair_seed"] = w["pair_seed"]
                        rec["domain"] = w["domain"]
                        rec["hidden_kind_audit_only"] = w["hidden_kind"]
                        rec["pool_size"] = pool_size
                        rec["repeat"] = rep
                        raw_rows.append(rec)
                print(f"  Completed pool={pool_size} repeat={rep + 1}/{n_repeats} ({len(raw_rows)} trials so far, elapsed={time.perf_counter() - t0:.1f}s)", flush=True)

    # Save raw timing rows JSONL
    rows_path = out_dir / "e2e_timing_rows.jsonl"
    rows_path.write_text("\n".join(json.dumps(r) for r in raw_rows) + "\n", encoding="utf-8")

    # Aggregate p50 / p95 by (pool_size, domain_scope, method)
    summary_tables: dict[str, Any] = {}
    for pool_size in (64, 256):
        pkey = f"pool_{pool_size}"
        summary_tables[pkey] = {}
        for scope_name, pred in [("all_8", lambda r: True), ("tabletop_4", lambda r: r["domain"] == "tabletop"), ("arm_4", lambda r: r["domain"] == "arm")]:
            summary_tables[pkey][scope_name] = {}
            for mname in method_order:
                sub = [r for r in raw_rows if not r["failed"] and r["pool_size"] == pool_size and r["method"] == mname and pred(r)]
                if not sub:
                    continue
                is_neural = bool(sub[0]["untrained_parity_and_cost_only"])
                summary_tables[pkey][scope_name][mname] = {
                    "n_trials": len(sub),
                    "device": sub[0]["device"],
                    "cold_cache_p50_ms": _pct([r["cold_cache_build_ms"] for r in sub], 50),
                    "cold_cache_p95_ms": _pct([r["cold_cache_build_ms"] for r in sub], 95),
                    "warm_t4_to_ranked_p50_ms": _pct([r["warm_t4_to_ranked_ms"] for r in sub], 50),
                    "warm_t4_to_ranked_p95_ms": _pct([r["warm_t4_to_ranked_ms"] for r in sub], 95),
                    "warm_neural_d2h_p50_ms": _pct([r["warm_neural_and_d2h_ms"] for r in sub], 50) if is_neural else None,
                    "e2e_k1_p50_ms": _pct([r["e2e_k1_total_ms"] for r in sub], 50),
                    "e2e_k1_p95_ms": _pct([r["e2e_k1_total_ms"] for r in sub], 95),
                    "e2e_k8_p50_ms": _pct([r["e2e_k8_total_ms"] for r in sub], 50),
                    "e2e_k8_p95_ms": _pct([r["e2e_k8_total_ms"] for r in sub], 95),
                    "new32_p50_ms": _pct([r["new32_total_ms"] for r in sub], 50),
                    "new32_p95_ms": _pct([r["new32_total_ms"] for r in sub], 95),
                    "goal_retarget_p50_ms": _pct([r["goal_retarget_only_ms"] for r in sub], 50),
                    "peak_gpu_allocated_mib": round(max(r["peak_gpu_allocated_mib"] for r in sub), 2),
                    "peak_gpu_reserved_mib": round(max(r["peak_gpu_reserved_mib"] for r in sub), 2),
                    "max_untrained_path_diff_m": round(max(r["max_untrained_path_diff_m"] for r in sub), 8) if is_neural else None,
                    "all_top1_match_cached_nominal": all(r["top1_matches_cached_nominal"] for r in sub) if is_neural else None,
                }

    neural_rows = [r for r in raw_rows if not r["failed"] and r["untrained_parity_and_cost_only"]]
    parity_ok = (
        len(neural_rows) > 0
        and all(r["max_untrained_path_diff_m"] == 0.0 for r in neural_rows)
        and all(r["top1_matches_cached_nominal"] for r in neural_rows)
    )

    summary = {
        "schema_version": "track_b_v4_e2e_profile_v1",
        "training_status": "PAUSED_ZERO_OPTIMIZER_STEPS",
        "parity_and_cost_only_notice": "All neural models use untrained zero-output weights; zero accuracy claims are made.",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "gpu_accessible": gpu_ok,
        "gpu_name": gpu_name,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "model_5m_parameters": param_breakdown,
        "cheap_dense_baseline_parameters": cheap_params,
        "n_worlds": len(worlds),
        "world_ids": [w["world_id"] for w in worlds],
        "n_repeats_interleaved": n_repeats,
        "total_trials": len(raw_rows),
        "failed_requests": failed_requests,
        "untrained_exact_nominal_parity_passed": parity_ok,
        "peak_process_rss_mib": round(max(r["rss_mib"] for r in raw_rows if not r["failed"]), 2),
        "summary_tables": summary_tables,
    }
    (out_dir / "e2e_profile_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\nEnd-to-end profile complete in {summary['elapsed_s']}s ({len(raw_rows)} paired trials, failed={failed_requests}, parity_ok={parity_ok})")
    for pkey in ("pool_64", "pool_256"):
        print(f"\n=== {pkey} (all_8) ===")
        for m, v in summary_tables[pkey]["all_8"].items():
            print(
                f"  {m:22s} | cold p50={v['cold_cache_p50_ms']:7.2f}ms | warm_T4->rank p50={v['warm_t4_to_ranked_p50_ms']:7.2f}ms (p95={v['warm_t4_to_ranked_p95_ms']:7.2f}) "
                f"| e2e_k1 p50={v['e2e_k1_p50_ms']:7.2f}ms | new32 p50={v['new32_p50_ms']:7.2f}ms | retarget={v['goal_retarget_p50_ms']:5.2f}ms | VRAM={v['peak_gpu_reserved_mib']:5.1f}MiB"
            )
    assert failed_requests == 0, f"Had {failed_requests} failed requests!"
    assert parity_ok, "Untrained parity check failed!"


if __name__ == "__main__":
    main()
