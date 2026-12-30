"""Hardened Track B v4 Comparison Harness with Strict Selection Binding & Isolated Grading.

Fixes EVERY contract weakness identified in REVIEW.md:
  - Rejects unknown IDs, wrong dimensions, nonfinite (NaN/Inf) actions, changed goals,
    stale revisions, cross-session selections, and inconsistent top-1 vs top-8 tickets BEFORE grading.
  - Always grades canonical exact action vectors.
  - Binds a real pre-Test-4 forecast digest (64 paths) and post-Test-4 revision digest (64 paths)
    BEFORE revealing the new objective and new commands.
  - Stores ordered selected IDs, per-attempt grades, and separate sim-check vs total elapsed timings.
  - Predictor callbacks receive ONLY public inputs (stripped of all IDs, twin labels, and hidden laws).
  - Separates pool dual-rate feasibility from actual privileged top-8 performance & timing.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import time
import uuid
from typing import Any, Callable

import numpy as np

from track_b.evaluator import score_trajectory_on_goal
from track_b.manifest import stable_hash


def _is_finite_vec(vec: Any) -> bool:
    if not isinstance(vec, (list, tuple)) or len(vec) == 0:
        return False
    for x in vec:
        if not isinstance(x, (int, float)) or not math.isfinite(float(x)):
            return False
    return True


def strip_non_public_fields(nominal_world: dict[str, Any]) -> dict[str, Any]:
    """Return a clean deep copy guaranteed free of IDs, twin labels, and hidden mechanism fields."""
    clean = copy.deepcopy(nominal_world)
    for k in (
        "world_id", "pair_id", "twin_slot", "pair_regime",
        "hidden_mechanism", "hidden_kind", "true_world", "setup_split",
    ):
        clean.pop(k, None)
    return clean


def forecast_bank_digest(rows: list[dict[str, Any]], expected_len: int) -> str:
    """Compute a real canonical SHA-256 digest over a complete bank of predicted trajectories."""
    if len(rows) != expected_len:
        raise ValueError(f"Expected {expected_len} forecast rows, got {len(rows)}")
    compact = []
    for i, r in enumerate(rows):
        if "actor_path" not in r or "end_pos" not in r:
            raise ValueError(f"Forecast row {i} missing actor_path or end_pos")
        ep = r["end_pos"]
        if not _is_finite_vec(ep):
            raise ValueError(f"Forecast row {i} has nonfinite end_pos: {ep}")
        compact.append([round(float(x), 4) for x in ep])
    return stable_hash(compact)


def make_selection_ticket(
    *,
    session_id: str,
    world_revision: str,
    goal: dict[str, Any],
    action_id: str,
    action: list[float],
    epistemic_source: str = "deployable_planner",
) -> dict[str, Any]:
    """Create a strict selection ticket bound to session, revision, canonical goal hash, and exact action."""
    if not _is_finite_vec(action):
        raise ValueError(f"Nonfinite or empty action vector for {action_id}: {action}")
    return {
        "session_id": str(session_id),
        "world_revision": str(world_revision),
        "goal_hash": stable_hash(goal),
        "goal": copy.deepcopy(goal),
        "action_id": str(action_id),
        "action": [float(x) for x in action],
        "epistemic_source": str(epistemic_source),
    }


def validate_ticket_bundle(
    *,
    top1_ticket: dict[str, Any],
    top8_tickets: list[dict[str, Any]],
    active_session_id: str,
    active_world_revision: str,
    active_goal: dict[str, Any],
    canonical_actions_by_id: dict[str, list[float]],
) -> list[tuple[str, list[float]]]:
    """Strictly validate top-1 and top-8 tickets BEFORE any call to the grader.

    Returns ordered list of canonical exact (action_id, canonical_action) pairs.
    """
    if not top8_tickets:
        raise ValueError("top8_tickets must be non-empty")
    if top8_tickets[0]["action_id"] != top1_ticket["action_id"]:
        raise ValueError(
            f"Inconsistent top-1 vs top-8 ticket: top1={top1_ticket['action_id']} != top8[0]={top8_tickets[0]['action_id']}"
        )

    expected_gh = stable_hash(active_goal)
    seen_ids: set[str] = set()
    validated: list[tuple[str, list[float]]] = []

    for tk in [top1_ticket, *top8_tickets]:
        if tk.get("session_id") != active_session_id:
            raise ValueError(f"Cross-session ticket rejected: {tk.get('session_id')} != {active_session_id}")
        if tk.get("world_revision") != active_world_revision:
            raise ValueError(f"Stale world revision rejected: {tk.get('world_revision')} != {active_world_revision}")
        if tk.get("goal_hash") != expected_gh:
            raise ValueError(f"Changed goal rejected: {tk.get('goal_hash')} != {expected_gh}")

        aid = tk.get("action_id")
        if aid not in canonical_actions_by_id:
            raise ValueError(f"Unknown action ID rejected: {aid}")
        act = tk.get("action")
        if not _is_finite_vec(act):
            raise ValueError(f"Nonfinite action vector rejected for {aid}: {act}")
        canon = [float(x) for x in canonical_actions_by_id[aid]]
        if len(act) != len(canon):
            raise ValueError(f"Wrong action dimension for {aid}: got {len(act)}, expected {len(canon)}")
        if any(abs(float(a) - b) > 1e-6 for a, b in zip(act, canon)):
            raise ValueError(f"Action vector mismatch for {aid}: got {act}, canonical {canon}")

    for tk in top8_tickets:
        aid = tk["action_id"]
        if aid in seen_ids:
            raise ValueError(f"Duplicate action ID in top-8 ticket list: {aid}")
        seen_ids.add(aid)
        # Always pass canonical exact action vector downstream to grader!
        validated.append((aid, [float(x) for x in canonical_actions_by_id[aid]]))

    return validated


class StrictComparisonSessionV4:
    """Enforces 5-phase forecast/revision commitment, public-only inputs, and exact ticket validation."""

    def __init__(
        self,
        *,
        nominal_world: dict[str, Any],
        actions_64: list[list[float]],
        new_commands_32: list[list[float]],
        demos_3: list[dict[str, Any]],
        attempt_4: dict[str, Any],
        goal_new: dict[str, Any],
        world_revision: str,
    ) -> None:
        self.session_id = f"v4s_{uuid.uuid4().hex[:12]}"
        self._nom = strip_non_public_fields(nominal_world)
        self._nom["revision"] = str(world_revision)
        self._world_revision = str(world_revision)
        self._acts64 = [[float(x) for x in a] for a in actions_64]
        self._aids64 = [f"A{i:03d}" for i in range(len(self._acts64))]
        self._acts32 = [[float(x) for x in a] for a in new_commands_32]
        self._aids32 = [f"N{i:02d}" for i in range(len(self._acts32))]
        self._demos = copy.deepcopy(demos_3)
        self._att4 = copy.deepcopy(attempt_4)
        self._goal_new = copy.deepcopy(goal_new)
        self._phase = "INIT"

        self.pre_test4_digest: str | None = None
        self.post_test4_digest: str | None = None
        self.committed_bundles: dict[str, list[tuple[str, list[float]]]] = {}

    def get_public_initial(self) -> dict[str, Any]:
        self._phase = "INIT_GIVEN"
        return {
            "session_id": self.session_id,
            "domain": self._nom["domain"],
            "world_revision": self._world_revision,
            "nominal_world": copy.deepcopy(self._nom),
            "action_pool": copy.deepcopy(self._acts64),
            "action_ids": list(self._aids64),
            "demos": copy.deepcopy(self._demos),
        }

    def commit_pre_test4_forecasts(self, forecast_rows_64: list[dict[str, Any]]) -> str:
        if self._phase != "INIT_GIVEN":
            raise RuntimeError(f"Expected phase INIT_GIVEN, got {self._phase}")
        self.pre_test4_digest = forecast_bank_digest(forecast_rows_64, len(self._acts64))
        self._phase = "PRE_TEST4_COMMITTED"
        return self.pre_test4_digest

    def reveal_test4(self) -> dict[str, Any]:
        if self._phase != "PRE_TEST4_COMMITTED":
            raise RuntimeError("Protocol violation: must commit real pre-Test-4 forecasts first!")
        self._phase = "TEST4_REVEALED"
        return copy.deepcopy(self._att4)

    def commit_post_test4_revision(self, revised_rows_64: list[dict[str, Any]]) -> str:
        if self._phase != "TEST4_REVEALED":
            raise RuntimeError("Protocol violation: must observe Test 4 before committing revision!")
        self.post_test4_digest = forecast_bank_digest(revised_rows_64, len(self._acts64))
        self._phase = "POST_TEST4_COMMITTED"
        return self.post_test4_digest

    def reveal_new_objective(self) -> dict[str, Any]:
        if self._phase != "POST_TEST4_COMMITTED":
            raise RuntimeError("Protocol violation: must commit real post-Test-4 revision BEFORE seeing new goal & commands!")
        self._phase = "OBJECTIVE_REVEALED"
        return {
            "new_goal": copy.deepcopy(self._goal_new),
            "new_commands": copy.deepcopy(self._acts32),
            "new_command_ids": list(self._aids32),
        }

    def commit_and_validate_selections(
        self,
        pool_name: str,
        top1_ticket: dict[str, Any],
        top8_tickets: list[dict[str, Any]],
    ) -> list[tuple[str, list[float]]]:
        if self._phase != "OBJECTIVE_REVEALED":
            raise RuntimeError("Must reveal new objective before committing selections!")
        if pool_name == "orig64":
            cmap = dict(zip(self._aids64, self._acts64))
        elif pool_name == "new32":
            cmap = dict(zip(self._aids32, self._acts32))
        else:
            raise ValueError(f"Unknown pool_name: {pool_name}")
        ordered = validate_ticket_bundle(
            top1_ticket=top1_ticket,
            top8_tickets=top8_tickets,
            active_session_id=self.session_id,
            active_world_revision=self._world_revision,
            active_goal=self._goal_new,
            canonical_actions_by_id=cmap,
        )
        self.committed_bundles[pool_name] = ordered
        return ordered


def grade_ordered_attempts(
    ordered_attempts: list[tuple[str, list[float]]],
    goal: dict[str, Any],
    grade_one_fn: Callable[[str, list[float], dict[str, Any]], dict[str, Any]],
    *,
    budgets: tuple[int, ...] = (1, 2, 4, 8),
) -> dict[str, Any]:
    """Grade ordered committed attempts cleanly, separating per-attempt sim checks from total elapsed time."""
    t_wall0 = time.perf_counter()
    per_attempt: list[dict[str, Any]] = []
    sim_check_ms_total = 0.0
    sim_check_ms_to_first_ver: float | None = None
    first_ver_idx: int | None = None

    for k_idx, (aid, act) in enumerate(ordered_attempts[: max(budgets)], 1):
        g = grade_one_fn(aid, act, goal)
        ms = float(g.get("cold_verify_ms", 0.0))
        sim_check_ms_total += ms
        pv = bool(g["pass_verified"])
        if pv and first_ver_idx is None:
            first_ver_idx = k_idx
            sim_check_ms_to_first_ver = sim_check_ms_total
        per_attempt.append({
            "attempt": k_idx,
            "action_id": aid,
            "pass_nom": bool(g["pass_nom"]),
            "pass_ver": pv,
            "rate_agreed": bool(g["rate_agreed"]),
            "endpoint_dist_m": float(g["score"]["endpoint_dist_m"]),
            "sim_check_ms": round(ms, 2),
        })

    wall_ms = (time.perf_counter() - t_wall0) * 1000.0
    hits_by_budget = {
        f"k{b}": bool(first_ver_idx is not None and first_ver_idx <= b)
        for b in budgets
    }
    return {
        "ordered_ids": [a["action_id"] for a in per_attempt],
        "first_ver_attempt": first_ver_idx,
        "hits_by_budget": hits_by_budget,
        "per_attempt": per_attempt,
        "sim_check_ms_to_first_ver": round(sim_check_ms_to_first_ver, 2) if sim_check_ms_to_first_ver is not None else None,
        "sim_check_ms_all8": round(sim_check_ms_total, 2),
        "total_grading_wall_ms": round(wall_ms, 2),
    }
