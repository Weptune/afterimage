"""All Track B rivals, controls, refresh-guard mechanics, and the untrained Dense Late-Conditioned MLP interface.

Model training is strictly PAUSED. Every probe, fit rollout, cache build, and refresh is explicitly charged
in both simulation count and wall-clock milliseconds.
"""
from __future__ import annotations

import copy
import math
import time
from typing import Any

import numpy as np

from .arm_sim import simulate_arm_batch, simulate_arm_one
from .evaluator import assert_world_revision_match, score_trajectory_on_goal, trajectory_errors
from .rapier_client import RapierTabletopBridge


# ---------------------------------------------------------------------------
# Shared Simulation Accounting Helper
# ---------------------------------------------------------------------------

def _sim_batch(
    domain: str,
    world: dict[str, Any],
    actions: list[list[float]],
    rapier: RapierTabletopBridge | None,
) -> tuple[list[dict[str, Any]], float]:
    t0 = time.perf_counter()
    if domain == "tabletop":
        assert rapier is not None
        rows, _ = rapier.simulate_batch(world, actions, rate_hz=120)
    else:
        rows = simulate_arm_batch(world, actions, rate_hz=250)
    return rows, (time.perf_counter() - t0) * 1000.0


def _obs_fit_rmse(pred_row: dict[str, Any], obs: dict[str, Any]) -> float:
    p = np.asarray(pred_row["actor_path"], dtype=np.float64)
    o = np.asarray(obs["actor_path"], dtype=np.float64)
    n = min(len(p), len(o))
    if n == 0:
        return 99.0
    d = np.linalg.norm(p[:n] - o[:n], axis=1)
    # Huber-like damping above 0.4 m prevents a single collision timing jump from blowing up gradient steps
    h = np.where(d <= 0.4, d * d, 0.4 * (2.0 * d - 0.4))
    return float(np.sqrt(np.mean(h)))


# ---------------------------------------------------------------------------
# Extended Analytical Parameter Fitters (Tabletop & Articulated Arm)
# ---------------------------------------------------------------------------

def apply_tabletop_params(nominal_world: dict[str, Any], params: dict[str, float]) -> dict[str, Any]:
    w = copy.deepcopy(nominal_world)
    w["friction_scale"] = float(np.clip(params.get("friction_scale", 1.0), 0.15, 3.5))
    w["bounce_scale"] = float(np.clip(params.get("bounce_scale", 1.0), 0.20, 2.2))
    w["drag_add"] = float(np.clip(params.get("drag_add", 0.0), 0.0, 2.5))
    w["global_accel"] = [
        float(np.clip(params.get("ax", 0.0), -6.0, 6.0)),
        0.0,
        float(np.clip(params.get("az", 0.0), -6.0, 6.0)),
    ]
    return w


def fit_tabletop_extended(
    nominal_world: dict[str, Any],
    observations: list[dict[str, Any]],
    rapier: RapierTabletopBridge,
    *,
    max_rounds: int = 2,
) -> dict[str, Any]:
    """Fit extended uniform tabletop physics (friction_scale, drag_add, ax, az, bounce_scale) on all observations."""
    t0 = time.perf_counter()
    sims_used = 0
    params = {"friction_scale": 1.0, "bounce_scale": 1.0, "drag_add": 0.0, "ax": 0.0, "az": 0.0}
    if not observations:
        return {"params": params, "world": copy.deepcopy(nominal_world), "fit_rmse_m": 0.0, "sims_used": 0, "elapsed_ms": 0.0, "per_obs_rows": []}

    obs_actions = [o["action"] for o in observations]

    def eval_p(p: dict[str, float]) -> tuple[float, list[dict[str, Any]]]:
        nonlocal sims_used
        w = apply_tabletop_params(nominal_world, p)
        rows, _ = rapier.simulate_batch(w, obs_actions, rate_hz=120)
        sims_used += len(obs_actions)
        errs = [_obs_fit_rmse(r, o) for r, o in zip(rows, observations)]
        return float(np.mean(errs)), rows

    best_err, best_rows = eval_p(params)
    step_table = [
        ("friction_scale", [0.45, 0.20]),
        ("drag_add", [0.35, 0.14]),
        ("az", [1.6, 0.65]),
        ("ax", [1.2, 0.50]),
        ("bounce_scale", [0.35, 0.15]),
    ]
    for r_idx in range(max_rounds):
        if best_err < 0.012:
            break
        for key, steps in step_table:
            st = steps[min(r_idx, len(steps) - 1)]
            for sgn in (1.0, -1.0):
                cand = dict(params)
                cand[key] = cand[key] + sgn * st
                if key == "drag_add" and cand[key] < 0.0:
                    continue
                if key in ("friction_scale", "bounce_scale") and cand[key] < 0.15:
                    continue
                err, rows = eval_p(cand)
                if err < best_err - 0.002:
                    best_err = err
                    params = cand
                    best_rows = rows
                    break

    return {
        "params": {k: round(float(v), 4) for k, v in params.items()},
        "world": apply_tabletop_params(nominal_world, params),
        "fit_rmse_m": round(best_err, 4),
        "sims_used": sims_used,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "per_obs_rows": best_rows,
    }


def apply_arm_params(nominal_world: dict[str, Any], params: dict[str, float]) -> dict[str, Any]:
    w = copy.deepcopy(nominal_world)
    w["delay_s"] = float(np.clip(params.get("delay_s", 0.0), 0.0, 0.16))
    w["torque_scale"] = [
        float(np.clip(params.get("ts0", 1.0), 0.25, 1.45)),
        float(np.clip(params.get("ts1", 1.0), 0.25, 1.45)),
        float(np.clip(params.get("ts2", 1.0), 0.25, 1.45)),
    ]
    kp_s = float(np.clip(params.get("kp_scale", 1.0), 0.45, 1.55))
    w["kp"] = [round(v * kp_s, 4) for v in nominal_world["kp"]]
    return w


def fit_arm_extended(
    nominal_world: dict[str, Any],
    observations: list[dict[str, Any]],
    *,
    max_rounds: int = 2,
) -> dict[str, Any]:
    """Fit extended arm drive model (delay_s, per-joint torque_scale[0..2], kp_scale) on all observations."""
    t0 = time.perf_counter()
    sims_used = 0
    params = {"delay_s": 0.0, "ts0": 1.0, "ts1": 1.0, "ts2": 1.0, "kp_scale": 1.0}
    if not observations:
        return {"params": params, "world": copy.deepcopy(nominal_world), "fit_rmse_m": 0.0, "sims_used": 0, "elapsed_ms": 0.0, "per_obs_rows": []}

    obs_actions = [o["action"] for o in observations]

    def eval_p(p: dict[str, float]) -> tuple[float, list[dict[str, Any]]]:
        nonlocal sims_used
        w = apply_arm_params(nominal_world, p)
        rows = simulate_arm_batch(w, obs_actions, rate_hz=250)
        sims_used += len(obs_actions)
        errs = [_obs_fit_rmse(r, o) for r, o in zip(rows, observations)]
        return float(np.mean(errs)), rows

    best_err, best_rows = eval_p(params)
    # Coarse delay check first (delay has discrete jump sensitivity)
    for d_try in (0.04, 0.08, 0.11):
        cand = dict(params, delay_s=d_try)
        err, rows = eval_p(cand)
        if err < best_err - 0.002:
            best_err, params, best_rows = err, cand, rows

    step_table = [
        ("ts0", [0.22, 0.09]),
        ("ts1", [0.22, 0.09]),
        ("ts2", [0.22, 0.09]),
        ("delay_s", [0.025, 0.012]),
        ("kp_scale", [0.18, 0.08]),
    ]
    for r_idx in range(max_rounds):
        if best_err < 0.006:
            break
        for key, steps in step_table:
            st = steps[min(r_idx, len(steps) - 1)]
            for sgn in (-1.0, 1.0):
                cand = dict(params)
                cand[key] = cand[key] + sgn * st
                if key == "delay_s" and cand[key] < 0.0:
                    continue
                if key != "delay_s" and cand[key] < 0.25:
                    continue
                err, rows = eval_p(cand)
                if err < best_err - 0.001:
                    best_err, params, best_rows = err, cand, rows
                    break

    return {
        "params": {k: round(float(v), 4) for k, v in params.items()},
        "world": apply_arm_params(nominal_world, params),
        "fit_rmse_m": round(best_err, 4),
        "sims_used": sims_used,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "per_obs_rows": best_rows,
    }


def fit_extended(
    domain: str,
    nominal_world: dict[str, Any],
    observations: list[dict[str, Any]],
    rapier: RapierTabletopBridge | None = None,
) -> dict[str, Any]:
    if domain == "tabletop":
        assert rapier is not None
        return fit_tabletop_extended(nominal_world, observations, rapier)
    return fit_arm_extended(nominal_world, observations)


# ---------------------------------------------------------------------------
# Retry-Style Local Non-Neural Residual Correction (faithful to retry-29dec)
# ---------------------------------------------------------------------------

def apply_local_residual_correction(
    domain: str,
    fitted_rows: list[dict[str, Any]],
    candidate_actions: list[list[float]],
    observations: list[dict[str, Any]],
    obs_fitted_rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[float]]:
    """Shift each candidate's fitted trajectory by a Gaussian action-similarity weighted residual from observations.

    Returns (corrected_rows, uncertainty_m_per_candidate).
    """
    if not observations or not obs_fitted_rows:
        return copy.deepcopy(fitted_rows), [0.15] * len(fitted_rows)

    obs_u = np.asarray([o["action"] for o in observations], dtype=np.float64)
    # Normalize action dimensions for fair similarity distance (tight sigma prevents cross-corridor bleed!)
    scale = np.array([2.2, 1.0, 1.3]) if domain == "tabletop" else np.array([0.65, 0.45, 0.45, 0.45])
    sigma = 0.48
    reg = 0.22

    residuals = []
    for obs, frow in zip(observations, obs_fitted_rows):
        op = np.asarray(obs["actor_path"], dtype=np.float64)
        fp = np.asarray(frow["actor_path"], dtype=np.float64)
        n = min(len(op), len(fp))
        residuals.append(op[:n] - fp[:n])

    corrected: list[dict[str, Any]] = []
    uncertainties: list[float] = []
    for frow, act in zip(fitted_rows, candidate_actions):
        u = np.asarray(act, dtype=np.float64)
        dists = np.linalg.norm((obs_u - u) / scale, axis=1)
        weights = np.exp(-0.5 * (dists / sigma) ** 2)
        w_sum = float(np.sum(weights))

        fp = np.asarray(frow["actor_path"], dtype=np.float64)
        n = min(len(fp), min(len(r) for r in residuals))
        shift = np.zeros((n, 3), dtype=np.float64)
        if w_sum > 1e-6:
            for w, r in zip(weights, residuals):
                shift += float(w) * r[:n]
            shift /= (reg + w_sum)

        new_path = fp.copy()
        new_path[:n] += shift
        if len(fp) > n and n > 0:
            new_path[n:] += shift[-1]

        out = copy.deepcopy(frow)
        out["actor_path"] = [[round(float(x), 4) for x in pt] for pt in new_path]
        out["end_pos"] = out["actor_path"][-1]
        # Uncertainty grows with residual magnitude and distance from nearest observed action
        mean_res_end = float(np.mean([np.linalg.norm(r[-1]) for r in residuals]))
        unc = mean_res_end * (0.35 + 0.65 * float(1.0 - min(1.0, w_sum)))
        uncertainties.append(round(unc, 4))
        corrected.append(out)
    return corrected, uncertainties


# ---------------------------------------------------------------------------
# Finite-Difference Response Operator + Contact-Aware Refresh Guard (Ceiling #3)
# ---------------------------------------------------------------------------

class FiniteDifferenceRevisionBank:
    """Builds anchor forecasts + FD parameter sensitivities (charging EVERY probe & cache byte)
    and supports guarded sparse revision vs refresh-none vs refresh-all vs offline refresh oracle."""

    def __init__(
        self,
        domain: str,
        anchor_world: dict[str, Any],
        anchor_params: dict[str, float],
        actions: list[list[float]],
        action_ids: list[str],
        rapier: RapierTabletopBridge | None = None,
    ) -> None:
        self.domain = domain
        self.anchor_world = copy.deepcopy(anchor_world)
        self.anchor_params = dict(anchor_params)
        self.actions = copy.deepcopy(actions)
        self.action_ids = list(action_ids)
        self.rapier = rapier

        t0 = time.perf_counter()
        self.anchor_rows, _ = _sim_batch(domain, anchor_world, actions, rapier)
        self.build_sims = len(actions)

        # Build FD sensitivity basis U_k(t) = (p(theta + d_k) - p(theta)) / d_k — explicitly charging EVERY probe!
        if domain == "tabletop":
            self.param_deltas = [("friction_scale", 0.25), ("drag_add", 0.20), ("ax", 0.8), ("az", 0.8)]
            apply_fn = apply_tabletop_params
        else:
            self.param_deltas = [("delay_s", 0.03), ("ts0", -0.15), ("ts1", -0.15), ("ts2", -0.15)]
            apply_fn = apply_arm_params

        self.U_end = np.zeros((len(actions), 3, len(self.param_deltas)), dtype=np.float32)
        self.U_path: list[np.ndarray] = []  # [B] each [T, 3, K] FP32
        base_paths = [np.asarray(r["actor_path"], dtype=np.float32) for r in self.anchor_rows]
        self.probe_min_clear = np.array([r.get("min_obstacle_clearance_m", 99.0) for r in self.anchor_rows], dtype=np.float32)
        self.probe_contact_changed = np.zeros(len(actions), dtype=bool)

        for k_idx, (pname, delta) in enumerate(self.param_deltas):
            p_pert = dict(anchor_params)
            p_pert[pname] = p_pert.get(pname, 0.0) + delta
            w_pert = apply_fn(anchor_world, p_pert)
            p_rows, _ = _sim_batch(domain, w_pert, actions, rapier)
            self.build_sims += len(actions)
            for i, (br, pr) in enumerate(zip(self.anchor_rows, p_rows)):
                pp = np.asarray(pr["actor_path"], dtype=np.float32)
                bp = base_paths[i]
                n = min(len(bp), len(pp))
                if k_idx == 0:
                    self.U_path.append(np.zeros((len(bp), 3, len(self.param_deltas)), dtype=np.float32))
                self.U_path[i][:n, :, k_idx] = (pp[:n] - bp[:n]) / float(delta)
                self.U_end[i, :, k_idx] = (np.asarray(pr["end_pos"], dtype=np.float32) - np.asarray(br["end_pos"], dtype=np.float32)) / float(delta)
                c = float(pr.get("min_obstacle_clearance_m", 99.0))
                if c < self.probe_min_clear[i]:
                    self.probe_min_clear[i] = c
                if pr.get("contact_order") != br.get("contact_order"):
                    self.probe_contact_changed[i] = True

        self.build_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        # Account exact cache memory in bytes (anchor paths + U_path + U_end + metadata)
        path_bytes = sum(p.nbytes for p in base_paths)
        u_bytes = sum(u.nbytes for u in self.U_path) + self.U_end.nbytes
        self.cache_bytes = int(path_bytes + u_bytes)

    def revise(
        self,
        new_world: dict[str, Any],
        new_params: dict[str, float],
        *,
        obs_residual_m: float = 0.0,
        clearance_thresh_m: float | None = None,
        allow_revision_change: bool = False,
    ) -> dict[str, Any]:
        """Revise all cached candidates using linear response + contact-aware refresh guard."""
        if not allow_revision_change:
            assert_world_revision_match(str(self.anchor_world.get("revision", "")), new_world)
        t0 = time.perf_counter()
        dtheta = np.array([new_params.get(p, 0.0) - self.anchor_params.get(p, 0.0) for p, _ in self.param_deltas], dtype=np.float32)
        clear_th = clearance_thresh_m if clearance_thresh_m is not None else (0.10 if self.domain == "tabletop" else 0.055)
        shift_th = 0.35 if self.domain == "tabletop" else 0.11

        linear_rows: list[dict[str, Any]] = []
        guard_flags: list[bool] = []
        guard_reasons: list[str] = []

        for i, br in enumerate(self.anchor_rows):
            bp = np.asarray(br["actor_path"], dtype=np.float32)
            delta_p = self.U_path[i] @ dtheta  # [T, 3]
            lin_p = bp + delta_p
            max_shift = float(np.max(np.linalg.norm(delta_p, axis=1))) if len(delta_p) else 0.0

            lr = copy.deepcopy(br)
            lr["actor_path"] = [[round(float(x), 4) for x in pt] for pt in lin_p]
            lr["end_pos"] = lr["actor_path"][-1]
            linear_rows.append(lr)

            # Analytical contact-aware validity guard (never peeks at edited ground truth!)
            reasons = []
            if len(br.get("contacts", [])) > 0:
                reasons.append("anchor_has_contact")
            if self.probe_contact_changed[i]:
                reasons.append("probe_contact_order_changed")
            if float(self.probe_min_clear[i]) < clear_th:
                reasons.append("near_obstacle_clearance")
            if float(br.get("min_forbidden_clearance_m", 99.0)) < clear_th:
                reasons.append("near_forbidden_zone")
            if max_shift > shift_th:
                reasons.append("large_linear_shift")
            if obs_residual_m > (0.14 if self.domain == "tabletop" else 0.055):
                reasons.append("high_unmodeled_obs_residual")

            guard_flags.append(len(reasons) > 0)
            guard_reasons.append(",".join(reasons) if reasons else "retained_cached")

        linear_ms = (time.perf_counter() - t0) * 1000.0

        # Refresh ONLY guard-flagged candidates via fresh native simulation
        refresh_indices = [i for i, fl in enumerate(guard_flags) if fl]
        refreshed_map: dict[int, dict[str, Any]] = {}
        t_ref = time.perf_counter()
        if refresh_indices:
            sub_acts = [self.actions[i] for i in refresh_indices]
            sub_rows, _ = _sim_batch(self.domain, new_world, sub_acts, self.rapier)
            for idx, r in zip(refresh_indices, sub_rows):
                refreshed_map[idx] = r
        refresh_ms = (time.perf_counter() - t_ref) * 1000.0

        guarded_rows = [refreshed_map[i] if i in refreshed_map else linear_rows[i] for i in range(len(self.actions))]
        return {
            "linear_rows": linear_rows,
            "guarded_rows": guarded_rows,
            "guard_flags": guard_flags,
            "guard_reasons": guard_reasons,
            "refresh_count": len(refresh_indices),
            "retained_count": len(self.actions) - len(refresh_indices),
            "refresh_fraction": round(len(refresh_indices) / max(1, len(self.actions)), 4),
            "linear_ms": round(linear_ms, 2),
            "refresh_ms": round(refresh_ms, 2),
            "total_revision_ms": round(linear_ms + refresh_ms, 2),
            "revision_sims": len(refresh_indices),
            "build_sims": self.build_sims,
            "build_ms": self.build_ms,
            "cache_bytes": self.cache_bytes,
        }


# ---------------------------------------------------------------------------
# Candidate Selection Helpers
# ---------------------------------------------------------------------------

def rank_candidates_for_goal(
    domain: str,
    rows: list[dict[str, Any]],
    action_ids: list[str],
    goal: dict[str, Any],
    *,
    uncertainties: list[float] | None = None,
    abstain_loss_thresh: float = 0.95,
) -> dict[str, Any]:
    scored = []
    for i, (aid, r) in enumerate(zip(action_ids, rows)):
        sc = score_trajectory_on_goal(domain, r, goal)
        unc = uncertainties[i] if uncertainties else 0.0
        scored.append({
            "idx": i,
            "action_id": aid,
            "pass": sc["pass"],
            "loss": sc["loss"],
            "endpoint_dist_m": sc["endpoint_dist_m"],
            "violation": sc["violation"],
            "uncertainty_m": unc,
            "row": r,
        })
    scored.sort(key=lambda s: (0 if s["pass"] else 1, s["loss"], s["action_id"]))
    top1 = scored[0]
    top8 = scored[:8]
    abstained = (not top1["pass"]) and (top1["loss"] > abstain_loss_thresh)
    return {
        "ranked": scored,
        "first_choice_id": top1["action_id"],
        "first_choice_idx": top1["idx"],
        "first_choice_pred_pass": top1["pass"],
        "first_choice_pred_loss": top1["loss"],
        "first_choice_uncertainty_m": top1["uncertainty_m"],
        "top8_ids": [s["action_id"] for s in top8],
        "top8_indices": [s["idx"] for s in top8],
        "abstained": abstained,
    }


# ---------------------------------------------------------------------------
# Untrained Dense Late-Conditioned MLP Interface (DESIGN.md comparator contract ONLY!)
# ---------------------------------------------------------------------------

class DenseLateConditionedMLPInterface:
    """Interface-only PyTorch skeleton matching DESIGN.md's cached-trunk + dense late-conditioned head.

    CRITICAL: Model training is PAUSED. Weights are UNTRAINED. This class provides ONLY:
      - Exact tensor contract for Track B integration
      - Real RTX 3050 VRAM & latency profiling for the 5M and 18M interface shapes
    It explicitly refuses to be scored for prediction quality.
    """

    def __init__(self, width: int = 512, horizon: int = 24, context_dim: int = 64) -> None:
        import torch
        import torch.nn as nn

        self.is_trained = False
        self.width = int(width)
        self.horizon = int(horizon)
        self.context_dim = int(context_dim)

        class _Trunk(nn.Module):
            def __init__(self, w: int) -> None:
                super().__init__()
                self.in_proj = nn.Linear(64, w)
                self.blocks = nn.ModuleList([
                    nn.Sequential(nn.LayerNorm(w), nn.Linear(w, w * 2), nn.GELU(), nn.Linear(w * 2, w))
                    for _ in range(4)
                ])

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                h = self.in_proj(x)
                for blk in self.blocks:
                    h = h + blk(h)
                return h

        class _LateHead(nn.Module):
            def __init__(self, w: int, c_dim: int, t_steps: int) -> None:
                super().__init__()
                self.ctx_proj = nn.Linear(c_dim, w)
                self.out = nn.Sequential(nn.LayerNorm(w), nn.Linear(w, w // 2), nn.GELU(), nn.Linear(w // 2, t_steps * 3))

            def forward(self, cached_trunk: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
                return self.out(cached_trunk + self.ctx_proj(ctx))

        self.trunk = _Trunk(width)
        self.head = _LateHead(width, context_dim, horizon)
        self.param_count = sum(p.numel() for p in self.trunk.parameters()) + sum(p.numel() for p in self.head.parameters())

    def predict_for_benchmark(self, *_: Any, **__: Any) -> None:
        raise RuntimeError(
            "DenseLateConditionedMLPInterface is UNTRAINED (training paused). "
            "Random weights cannot establish prediction quality; use profile_interface() for compute cost only."
        )

    def profile_interface(self, batch_candidates: int = 256, active_slots: int = 8, reps: int = 20) -> dict[str, Any]:
        import torch

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.trunk.to(device).eval()
        self.head.to(device).eval()

        with torch.inference_mode():
            x = torch.randn(batch_candidates * active_slots, 64, device=device, dtype=torch.float16 if device.type == "cuda" else torch.float32)
            ctx = torch.randn(1, self.context_dim, device=device, dtype=x.dtype)
            if device.type == "cuda":
                self.trunk.half()
                self.head.half()
                torch.cuda.reset_peak_memory_stats(device)
                torch.cuda.synchronize(device)

            # Warmup
            for _ in range(5):
                tr = self.trunk(x)
                _ = self.head(tr, ctx)
            if device.type == "cuda":
                torch.cuda.synchronize(device)

            build_times, revise_times = [], []
            for _ in range(reps):
                t0 = time.perf_counter()
                tr = self.trunk(x)
                _ = self.head(tr, ctx)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                build_times.append((time.perf_counter() - t0) * 1000.0)

                t1 = time.perf_counter()
                _ = self.head(tr, ctx)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                revise_times.append((time.perf_counter() - t1) * 1000.0)

            peak_mib = (torch.cuda.max_memory_reserved(device) / (1024 ** 2)) if device.type == "cuda" else 0.0

        return {
            "status": "untrained_interface_only",
            "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
            "width": self.width,
            "param_count": int(self.param_count),
            "batch_candidates": batch_candidates,
            "active_slots": active_slots,
            "build_p50_ms": round(float(np.median(build_times)), 3),
            "build_p95_ms": round(float(np.percentile(build_times, 95)), 3),
            "cached_revise_p50_ms": round(float(np.median(revise_times)), 3),
            "cached_revise_p95_ms": round(float(np.percentile(revise_times, 95)), 3),
            "peak_reserved_mib": round(float(peak_mib), 1),
        }
