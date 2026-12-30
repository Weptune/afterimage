"""Track B v5 Auditable Comparison Harness: Full-Path/Hazard Digests & Immutable Phase Locks.

Upgrades track_b_v4/harness.py to close every audit finding in track-b-v4-review/REVIEW.md:
  1. forecast_bank_digest_v5 hashes FULL finite trajectories, action IDs, endpoint consistency,
     uncertainties, invalidation probabilities, and ALL hazard/contact fields used by ranking.
  2. Rejects empty paths, non-finite coordinates, mismatched dimensions, and endpoint discrepancies.
  3. Refuses reopening a phase or overwriting an already-committed forecast/revision bank.
"""
from __future__ import annotations

import copy
import math
import time
from typing import Any

from track_b.manifest import stable_hash
from track_b_v4.harness import (
    grade_ordered_attempts,
    make_selection_ticket,
    validate_ticket_bundle,
)


def _is_finite_vec(vec: Any, expected_len: int) -> bool:
    if not isinstance(vec, (list, tuple)) or len(vec) != expected_len:
        return False
    for x in vec:
        if not isinstance(x, (int, float)) or not math.isfinite(float(x)):
            return False
    return True


def canonical_action(act: list[float]) -> list[float]:
    return [float(x) for x in act]


def forecast_bank_digest_v5(
    rows: list[dict[str, Any]],
    action_ids: list[str],
    expected_count: int,
    *,
    uncertainties: list[float] | None = None,
    invalid_probs: list[float] | None = None,
) -> str:
    """Compute canonical SHA-256 over FULL validated paths, IDs, hazards, contacts & uncertainty."""
    if not isinstance(rows, list) or len(rows) != expected_count:
        raise ValueError(f"Expected {expected_count} forecast rows, got {len(rows) if isinstance(rows, list) else type(rows)}")
    if not isinstance(action_ids, list) or len(action_ids) != expected_count:
        raise ValueError(f"Expected {expected_count} action_ids, got {len(action_ids)}")
    if len(set(action_ids)) != expected_count:
        raise ValueError("Duplicate action_ids in forecast bank!")

    uncs = uncertainties if uncertainties is not None else [0.0] * expected_count
    invs = invalid_probs if invalid_probs is not None else [0.0] * expected_count
    if len(uncs) != expected_count or len(invs) != expected_count:
        raise ValueError("Uncertainty/invalidation length mismatch in forecast bank!")

    summary = []
    for idx, (aid, r, u, inv) in enumerate(zip(action_ids, rows, uncs, invs)):
        if not isinstance(r, dict):
            raise ValueError(f"Row {idx} ({aid}) is not a dict")
        path = r.get("actor_path")
        if not isinstance(path, list) or len(path) < 2:
            raise ValueError(f"Row {idx} ({aid}) has empty or <2-step actor_path!")
        clean_path = []
        for step_i, pt in enumerate(path):
            if not _is_finite_vec(pt, 3):
                raise ValueError(f"Row {idx} ({aid}) step {step_i} has non-finite or non-3D coords: {pt}")
            clean_path.append([round(float(x), 4) for x in pt])

        ep = r.get("end_pos")
        if not _is_finite_vec(ep, 3):
            raise ValueError(f"Row {idx} ({aid}) has invalid end_pos: {ep}")
        clean_ep = [round(float(x), 4) for x in ep]
        if any(abs(clean_ep[k] - clean_path[-1][k]) > 1e-3 for k in range(3)):
            raise ValueError(f"Row {idx} ({aid}) end_pos {clean_ep} inconsistent with actor_path[-1] {clean_path[-1]}")

        if not math.isfinite(float(u)) or not math.isfinite(float(inv)):
            raise ValueError(f"Row {idx} ({aid}) has non-finite uncertainty or invalid_prob")

        summary.append({
            "action_id": str(aid),
            "actor_path": clean_path,
            "end_pos": clean_ep,
            "forbidden_hit": bool(r.get("forbidden_hit", False)),
            "obstacle_hit": bool(r.get("obstacle_hit", False)),
            "min_forbidden_clearance_m": round(float(r.get("min_forbidden_clearance_m", 99.0)), 4),
            "min_obstacle_clearance_m": round(float(r.get("min_obstacle_clearance_m", 99.0)), 4),
            "contact_prediction_status": str(r.get("contact_prediction_status", "")),
            "contact_order": [str(x) for x in r.get("contact_order", [])],
            "uncertainty_m": round(float(u), 5),
            "invalid_prob": round(float(inv), 5),
        })
    return stable_hash(summary)


class StrictComparisonSessionV5:
    """Immutable 5-phase comparison session refusing phase reopening, bank overwrites, & invalid tickets."""

    def __init__(self, world_spec: dict[str, Any], grader) -> None:
        self._spec = copy.deepcopy(world_spec)
        self._grader = grader
        self.domain = world_spec["domain"]
        self.world_revision = str(world_spec["nominal_world"]["revision"])
        self.session_id = stable_hash({"wid": world_spec["world_id"], "rev": self.world_revision, "v": 5})[:16]
        self.phase = 0
        self._committed_banks: dict[str, str] = {}
        self.pre_t4_forecast_digest: str | None = None
        self.post_t4_revision_digest: str | None = None
        self.new32_revision_digest: str | None = None

        self._public_nominal = copy.deepcopy(world_spec["nominal_world"])
        for k in ("world_id", "pair_id", "twin_slot", "hidden_mechanism", "hidden_kind", "pair_regime", "setup_tier", "mech_tier"):
            self._public_nominal.pop(k, None)

        self._pool64_ids = [f"A{i:03d}" for i in range(len(world_spec["actions_64"]))]
        self._pool64_map = {aid: canonical_action(a) for aid, a in zip(self._pool64_ids, world_spec["actions_64"])}
        self._new32_ids = [f"N{i:02d}" for i in range(len(world_spec["new_commands_32"]))]
        self._new32_map = {aid: canonical_action(a) for aid, a in zip(self._new32_ids, world_spec["new_commands_32"])}
        self._goal_new = copy.deepcopy(world_spec["goal_new"])
        self._demos = [grader.observe(d, f"demo_{i}", i + 1) for i, d in enumerate(world_spec["demo_actions"])]
        self._att4 = grader.observe(world_spec["shared_attempt_action"], "shared_attempt", 99)

    def phase1_public_setup(self) -> dict[str, Any]:
        if self.phase != 0:
            raise RuntimeError("Phase 1 already opened; session phases cannot be reopened!")
        self.phase = 1
        return {
            "session_id": self.session_id,
            "domain": self.domain,
            "world_revision": self.world_revision,
            "nominal_world": copy.deepcopy(self._public_nominal),
            "demos": copy.deepcopy(self._demos),
            "action_ids_64": list(self._pool64_ids),
            "actions_64": [list(self._pool64_map[aid]) for aid in self._pool64_ids],
        }

    def phase2_commit_pre_t4_forecast(
        self,
        forecast_rows_64: list[dict[str, Any]],
        *,
        uncertainties: list[float] | None = None,
        invalid_probs: list[float] | None = None,
    ) -> str:
        if self.phase != 1 or "pre_t4" in self._committed_banks:
            raise RuntimeError("Phase 2 requires phase 1 and refuses overwriting pre-Test-4 bank!")
        digest = forecast_bank_digest_v5(
            forecast_rows_64, self._pool64_ids, len(self._pool64_ids),
            uncertainties=uncertainties, invalid_probs=invalid_probs,
        )
        self._committed_banks["pre_t4"] = digest
        self.pre_t4_forecast_digest = digest
        self.phase = 2
        return digest

    def phase3_reveal_attempt4(self) -> dict[str, Any]:
        if self.phase != 2 or self.pre_t4_forecast_digest is None:
            raise RuntimeError("Must commit full pre-Test-4 forecast bank before revealing Test 4!")
        self.phase = 3
        return copy.deepcopy(self._att4)

    def phase4_commit_post_t4_revision(
        self,
        revised_rows_64: list[dict[str, Any]],
        *,
        uncertainties: list[float] | None = None,
        invalid_probs: list[float] | None = None,
    ) -> dict[str, Any]:
        if self.phase != 3 or "post_t4" in self._committed_banks:
            raise RuntimeError("Phase 4 requires phase 3 and refuses overwriting post-Test-4 bank!")
        digest = forecast_bank_digest_v5(
            revised_rows_64, self._pool64_ids, len(self._pool64_ids),
            uncertainties=uncertainties, invalid_probs=invalid_probs,
        )
        self._committed_banks["post_t4"] = digest
        self.post_t4_revision_digest = digest
        self.phase = 4
        return {
            "post_t4_revision_digest": digest,
            "goal_new": copy.deepcopy(self._goal_new),
            "new_action_ids_32": list(self._new32_ids),
            "new_commands_32": [list(self._new32_map[aid]) for aid in self._new32_ids],
        }

    def phase5_submit_and_grade(
        self,
        pool: str,
        top1_ticket: dict[str, Any],
        top8_tickets: list[dict[str, Any]],
        *,
        new32_rows: list[dict[str, Any]] | None = None,
        new32_uncertainties: list[float] | None = None,
        new32_invalid_probs: list[float] | None = None,
        budget_k: int = 8,
    ) -> dict[str, Any]:
        if self.phase != 4 or self.post_t4_revision_digest is None:
            raise RuntimeError("Must complete phase 4 revision commit before phase 5 grading!")
        if pool == "orig64":
            amap = self._pool64_map
            bank_digest = self.post_t4_revision_digest
        elif pool == "new32":
            if new32_rows is not None:
                if "new32" in self._committed_banks:
                    raise RuntimeError("new32 bank already committed and cannot be overwritten!")
                self.new32_revision_digest = forecast_bank_digest_v5(
                    new32_rows, self._new32_ids, len(self._new32_ids),
                    uncertainties=new32_uncertainties, invalid_probs=new32_invalid_probs,
                )
                self._committed_banks["new32"] = self.new32_revision_digest
            amap = self._new32_map
            bank_digest = self.new32_revision_digest
        else:
            raise ValueError(f"Unknown pool '{pool}'")

        validated = validate_ticket_bundle(
            top1_ticket=top1_ticket,
            top8_tickets=top8_tickets,
            active_session_id=self.session_id,
            active_world_revision=self.world_revision,
            active_goal=self._goal_new,
            canonical_actions_by_id=amap,
        )
        budgets = (1,) if budget_k <= 1 else (1, 2, 4, 8)
        graded = grade_ordered_attempts(
            validated,
            self._goal_new,
            lambda aid, act, goal: self._grader.grade_bound(aid, act, goal, dual_rate=True),
            budgets=budgets,
        )
        graded["pre_t4_forecast_digest"] = self.pre_t4_forecast_digest
        graded["post_t4_revision_digest"] = self.post_t4_revision_digest
        graded["bound_bank_digest"] = bank_digest
        graded["pool"] = pool
        return graded
