"""Strictly isolated hidden-truth evaluator for Track B.

Enforces the exact anti-leakage protocol:
  1. Planners receive ONLY nominal world, action IDs, and 3 noisy demonstrations.
  2. Planners MUST commit pre-evidence cached forecasts before the shared attempt is revealed.
  3. The ONE shared measured attempt is revealed (selected without consulting hidden outcomes).
  4. Planners update their world estimate BEFORE the new world-frame goal is revealed.
  5. Unrevealed hidden trajectories live strictly behind this evaluator; mutating any unrevealed
     outcome CANNOT affect cached forecasts, refresh masks, or next actions.
"""
from __future__ import annotations

import copy
import math
from typing import Any

import numpy as np

from .arm_sim import simulate_arm_one
from .rapier_client import RapierTabletopBridge


def assert_world_revision_match(cached_revision: str, active_world: dict[str, Any]) -> None:
    """Runtime guard rejecting stale cached forecasts when world revision changes."""
    cur = str(active_world.get("revision", ""))
    if str(cached_revision) != cur:
        raise ValueError(
            f"Stale world revision: cache built at '{cached_revision}', active world is '{cur}'"
        )


def score_trajectory_on_goal(domain: str, sim_row: dict[str, Any], goal: dict[str, Any]) -> dict[str, Any]:
    """Evaluate a trajectory against a world-frame goal (target proximity + forbidden zone avoidance)."""
    end_p = sim_row["end_pos"]
    if domain == "tabletop":
        tx, tz = goal["target_xz"]
        dist = math.hypot(end_p[0] - tx, end_p[2] - tz)
    else:
        tx, ty, tz = goal["target_xyz"]
        dist = math.hypot(end_p[0] - tx, end_p[1] - ty, end_p[2] - tz)

    rad = float(goal["radius_m"])
    forb_hit = bool(sim_row.get("forbidden_hit", False))
    obs_hit = bool(sim_row.get("obstacle_hit", False)) if domain == "arm" else False
    violation = forb_hit or obs_hit
    margin = rad - dist
    passed = (dist <= rad) and (not violation if goal.get("avoid_forbidden", True) else True)
    # Continuous score: lower is better (violation adds heavy penalty)
    loss = dist + (1.5 if violation else 0.0)
    return {
        "pass": bool(passed),
        "endpoint_dist_m": round(dist, 4),
        "signed_margin_m": round(margin, 4),
        "forbidden_hit": forb_hit,
        "obstacle_hit": obs_hit,
        "violation": violation,
        "loss": round(loss, 4),
    }


def trajectory_errors(pred_row: dict[str, Any], true_row: dict[str, Any]) -> dict[str, Any]:
    """Compute path RMSE, max path error, endpoint error, and contact-order agreement."""
    p = np.asarray(pred_row["actor_path"], dtype=np.float64)
    t = np.asarray(true_row["actor_path"], dtype=np.float64)
    n = min(len(p), len(t))
    if n == 0:
        return {"path_rmse_m": 99.0, "path_max_m": 99.0, "endpoint_err_m": 99.0, "contact_order_match": False}
    diffs = np.linalg.norm(p[:n] - t[:n], axis=1)
    end_err = float(np.linalg.norm(np.asarray(pred_row["end_pos"]) - np.asarray(true_row["end_pos"])))
    pred_order = list(pred_row.get("contact_order", []))
    true_order = list(true_row.get("contact_order", []))
    return {
        "path_rmse_m": round(float(np.sqrt(np.mean(diffs * diffs))), 4),
        "path_max_m": round(float(np.max(diffs)), 4),
        "endpoint_err_m": round(end_err, 4),
        "contact_order_match": pred_order == true_order,
        "pred_contact_order": pred_order,
        "true_contact_order": true_order,
    }


class HiddenWorldEvaluator:
    """Action-indexed privileged evaluator isolating true world dynamics from all planners."""

    def __init__(
        self,
        world_spec: dict[str, Any],
        *,
        pool_size: int = 64,
        rapier: RapierTabletopBridge | None = None,
    ) -> None:
        self._spec = copy.deepcopy(world_spec)
        self.domain = world_spec["domain"]
        self.world_id = world_spec["world_id"]
        self.pool_size = int(pool_size)
        self._rapier = rapier
        self._actions: list[list[float]] = (
            copy.deepcopy(world_spec["actions_256"]) if pool_size == 256 else copy.deepcopy(world_spec["actions_64"])
        )
        self._new_commands: list[list[float]] = copy.deepcopy(world_spec["new_commands"])
        self._rng = np.random.default_rng(int(world_spec["seed"]) * 101 + 17)
        self._phase = "INIT"
        self._committed_forecasts: dict[str, Any] | None = None
        self._truth_cache: dict[str, dict[str, Any]] = {}
        self._unrevealed_mutation: dict[str, list[float]] = {}

        # Generate the 3 noisy demonstrations strictly from the hidden true world
        self._demo_obs = [
            self._observe_action_internal(act, f"demo_{i}", idx_seed=i + 1)
            for i, act in enumerate(world_spec["demo_actions"])
        ]
        self._shared_attempt_obs = self._observe_action_internal(
            world_spec["shared_attempt_action"], "shared_attempt", idx_seed=99
        )

    def _run_true(self, action: list[float], *, rate_hz: int | None = None) -> dict[str, Any]:
        key = f"{rate_hz or 'nom'}:{','.join(f'{v:.4f}' for v in action)}"
        if key in self._truth_cache:
            return copy.deepcopy(self._truth_cache[key])
        tw = self._spec["true_world"]
        if self.domain == "tabletop":
            assert self._rapier is not None, "Rapier bridge required for tabletop domain"
            row = self._rapier.simulate_one(tw, action, rate_hz=rate_hz or 120)
        else:
            row = simulate_arm_one(tw, action, rate_hz=rate_hz or 250)
        self._truth_cache[key] = row
        return copy.deepcopy(row)

    def _observe_action_internal(self, action: list[float], label: str, idx_seed: int) -> dict[str, Any]:
        raw = self._run_true(action)
        rng = np.random.default_rng(int(self._spec["seed"]) * 1009 + idx_seed * 37)
        std = float(self._spec.get("noise_std_m", 0.003))
        noisy_path = [
            [round(float(p[0] + rng.normal(0, std)), 4),
             round(float(p[1] + rng.normal(0, std)), 4),
             round(float(p[2] + rng.normal(0, std)), 4)]
            for p in raw["actor_path"]
        ]
        obs: dict[str, Any] = {
            "label": label,
            "world_id": self.world_id,
            "world_revision": self._spec["nominal_world"]["revision"],
            "epistemic_label": "observed",
            "action": list(action),
            "timestamps": list(raw["timestamps"]),
            "actor_path": noisy_path,
            "end_pos": noisy_path[-1],
            "noise_std_m": std,
            "contacts": copy.deepcopy(raw["contacts"]),
            "contact_order": list(raw["contact_order"]),
        }
        if "q_path" in raw:
            q_std = 0.004
            obs["q_path"] = [
                [round(float(q[0] + rng.normal(0, q_std)), 4),
                 round(float(q[1] + rng.normal(0, q_std)), 4),
                 round(float(q[2] + rng.normal(0, q_std)), 4)]
                for q in raw["q_path"]
            ]
        return obs

    # ---- Public Safe API exposed to Planners (NEVER leaks hidden truth!) ----

    def get_public_bundle(self) -> dict[str, Any]:
        return {
            "world_id": self.world_id,
            "domain": self.domain,
            "world_revision": self._spec["nominal_world"]["revision"],
            "nominal_world": copy.deepcopy(self._spec["nominal_world"]),
            "action_pool": copy.deepcopy(self._actions),
            "action_ids": [f"A{i:03d}" for i in range(len(self._actions))],
            "demos": copy.deepcopy(self._demo_obs),
            "initial_goal": copy.deepcopy(self._spec["goal_initial"]),
        }

    def commit_pre_evidence_forecasts(self, method_name: str, forecasts_by_id: dict[str, Any]) -> None:
        if len(forecasts_by_id) != len(self._actions):
            raise ValueError(f"{method_name} must commit forecasts for all {len(self._actions)} actions!")
        self._committed_forecasts = copy.deepcopy(forecasts_by_id)
        self._phase = "PRE_COMMITTED"

    def reveal_shared_attempt(self) -> dict[str, Any]:
        if self._phase not in ("PRE_COMMITTED", "ATTEMPT_REVEALED"):
            raise RuntimeError("Protocol violation: must commit pre-evidence forecasts before revealing shared attempt!")
        self._phase = "ATTEMPT_REVEALED"
        return copy.deepcopy(self._shared_attempt_obs)

    def reveal_new_goal_and_commands(self) -> dict[str, Any]:
        if self._phase not in ("ATTEMPT_REVEALED", "GOAL_REVEALED"):
            raise RuntimeError("Protocol violation: must observe shared attempt and update belief before revealing new goal!")
        self._phase = "GOAL_REVEALED"
        return {
            "new_goal": copy.deepcopy(self._spec["goal_new"]),
            "new_commands": copy.deepcopy(self._new_commands),
            "new_command_ids": [f"N{i:02d}" for i in range(len(self._new_commands))],
        }

    def execute_interactive_try(self, action: list[float], try_idx: int) -> dict[str, Any]:
        """Execute one live interactive retry on the hidden world (only after goal reveal)."""
        if self._phase != "GOAL_REVEALED":
            raise RuntimeError("Interactive retries allowed only after new goal is revealed!")
        obs = self._observe_action_internal(action, f"retry_{try_idx}", idx_seed=200 + try_idx)
        true_row = self._run_true(action)
        sc = score_trajectory_on_goal(self.domain, true_row, self._spec["goal_new"])
        return {"observation": obs, "outcome": sc, "true_row": true_row}

    # ---- Privileged Grading & Leakage-Testing API (NEVER passed to planners!) ----

    def mutate_unrevealed_action(self, action_id: str, fake_end_pos: list[float]) -> None:
        """Test hook: mutate an unexecuted candidate's privileged grading output to verify zero leakage."""
        self._unrevealed_mutation[action_id] = list(fake_end_pos)

    def grade_candidate(
        self,
        action_id: str,
        action: list[float],
        goal: dict[str, Any],
        *,
        verify_dual_rate: bool = True,
    ) -> dict[str, Any]:
        true_nom = self._run_true(action)
        if action_id in self._unrevealed_mutation:
            true_nom = copy.deepcopy(true_nom)
            true_nom["end_pos"] = list(self._unrevealed_mutation[action_id])
        sc_nom = score_trajectory_on_goal(self.domain, true_nom, goal)
        rate_agreed = True
        sc_hi = sc_nom
        if verify_dual_rate:
            hi_hz = 240 if self.domain == "tabletop" else 500
            true_hi = self._run_true(action, rate_hz=hi_hz)
            sc_hi = score_trajectory_on_goal(self.domain, true_hi, goal)
            rate_agreed = (sc_nom["pass"] == sc_hi["pass"])
        return {
            "action_id": action_id,
            "pass_nom": sc_nom["pass"],
            "pass_verified": bool(sc_nom["pass"] and sc_hi["pass"] and rate_agreed),
            "rate_agreed": rate_agreed,
            "score": sc_nom,
            "true_row": true_nom,
        }

    def get_privileged_true_world(self) -> dict[str, Any]:
        """Strictly for Ceiling #2 (privileged_true_physics) and offline analysis."""
        return copy.deepcopy(self._spec["true_world"])

    def compute_pool_oracle(self, goal: dict[str, Any], *, include_new_commands: bool = False) -> dict[str, Any]:
        """Ceiling #1: Exhaustively evaluate action pool on hidden truth to measure feasibility upper bound."""
        items: list[tuple[str, list[float]]] = [(f"A{i:03d}", a) for i, a in enumerate(self._actions)]
        if include_new_commands:
            items.extend((f"N{i:02d}", a) for i, a in enumerate(self._new_commands))
        rows = []
        for aid, act in items:
            g = self.grade_candidate(aid, act, goal, verify_dual_rate=False)
            rows.append({
                "action_id": aid,
                "action": act,
                "pass": g["pass_nom"],
                "loss": g["score"]["loss"],
                "endpoint_dist_m": g["score"]["endpoint_dist_m"],
                "violation": g["score"]["violation"],
                "true_row": g["true_row"],
            })
        rows.sort(key=lambda r: (0 if r["pass"] else 1, r["loss"]))
        passing = [r for r in rows if r["pass"]]
        best = rows[0]
        # Verify best passing action at dual rate
        best_ver = self.grade_candidate(best["action_id"], best["action"], goal, verify_dual_rate=True) if passing else None
        return {
            "pool_size": len(items),
            "solvable": len(passing) > 0,
            "passing_count": len(passing),
            "best_action_id": best["action_id"],
            "best_verified": bool(best_ver["pass_verified"]) if best_ver else False,
            "best_loss": best["loss"],
            "all_true_by_id": {r["action_id"]: r["true_row"] for r in rows},
            "all_pass_by_id": {r["action_id"]: r["pass"] for r in rows},
        }
