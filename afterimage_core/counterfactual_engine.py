"""System 3: Counterfactual Engine — Imagine, Observe & Revise, Intervene, Explain, & Bound Verify.

Connects WorldRepresentation (System 1) and UnifiedWorldModel (System 2) into one coherent
interactive product loop while preserving strict anti-staleness and epistemic contracts.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from dataclasses import asdict, dataclass
from typing import Any, Callable

import numpy as np

from .world_model import OperatingMode, TrajectoryForecast, UnifiedWorldModel
from .world_state import InterventionSpec, ObservationRecord, WorldRepresentation


def _canon_hash(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def forecast_list_digest(forecasts: list[TrajectoryForecast]) -> str:
    """Full-path + hazard commitment digest across a cached bank of imagined futures."""
    compact = [
        {
            "id": f.action_id,
            "action": f.action,
            "end": f.end_pos,
            "times": f.timestamps,
            "path": [[round(float(x), 4) for x in pt] for pt in f.path],
            "hazard_hit": f.hazard_hit,
            "obstacle_hit": f.obstacle_hit,
            "unc": round(float(f.uncertainty_m), 4),
            "inv": round(float(f.invalid_prob), 4),
            "rev": f.source_revision,
        }
        for f in forecasts
    ]
    return _canon_hash(compact)


@dataclass
class VerificationTicket:
    """Immutable selection ticket preventing stale, cross-branch, or cross-goal verification."""
    world_id: str
    branch_id: str
    world_revision: str
    goal_hash: str
    action_id: str
    action: list[float]
    forecast_digest: str
    epistemic_source: str = "unified_counterfactual_engine"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def score_forecast_on_goal(fc: TrajectoryForecast, goal: dict[str, Any]) -> dict[str, Any]:
    """Score a canonical TrajectoryForecast on a 2D/3D target goal with hazard/obstacle constraints."""
    if "target_xz" in goal:
        tx, tz = float(goal["target_xz"][0]), float(goal["target_xz"][1])
        dist = math.hypot(fc.end_pos[0] - tx, fc.end_pos[2] - tz)
    else:
        tx, ty, tz = [float(x) for x in goal["target_xyz"]]
        dist = math.sqrt((fc.end_pos[0] - tx) ** 2 + (fc.end_pos[1] - ty) ** 2 + (fc.end_pos[2] - tz) ** 2)
    rad = float(goal.get("radius_m", 0.5))
    avoid_haz = bool(goal.get("avoid_hazard", True))
    avoid_obs = bool(goal.get("avoid_obstacle", True))
    safe = (not avoid_haz or not fc.hazard_hit) and (not avoid_obs or not fc.obstacle_hit)
    pred_pass = bool(safe and dist <= rad)
    # Prefer fast safe trajectories when duration_s is tracked
    speed_bonus = float(goal.get("time_weight", 0.0)) * float(fc.timestamps[-1] if fc.timestamps else 0.0)
    loss = dist + (10.0 if not safe else 0.0) + speed_bonus + 0.15 * fc.uncertainty_m
    return {"pred_pass": pred_pass, "dist_m": round(dist, 4), "safe": safe, "loss": round(loss, 4)}


class CounterfactualEngine:
    """Unified product loop: Imagine -> Observe & Revise -> Intervene -> Verify -> Explain."""

    def __init__(self, world_model: UnifiedWorldModel) -> None:
        self.world_model = world_model
        self._branch_cache: dict[tuple[str, str], list[TrajectoryForecast]] = {}

    def _rank(self, forecasts: list[TrajectoryForecast], goal: dict[str, Any]) -> list[tuple[TrajectoryForecast, dict[str, Any]]]:
        scored = [(fc, score_forecast_on_goal(fc, goal)) for fc in forecasts]
        scored.sort(key=lambda item: (not item[1]["pred_pass"], item[1]["loss"], item[0].action_id))
        return scored

    def imagine(
        self,
        world: WorldRepresentation,
        action_ids: list[str],
        actions: list[list[float]],
        goal: dict[str, Any],
        *,
        mode: OperatingMode | None = None,
    ) -> dict[str, Any]:
        """Generate & cache candidate futures for the active branch and select the top recommendation."""
        used_mode, forecasts = self.world_model.forecast(world, action_ids, actions, mode=mode)
        digest = forecast_list_digest(forecasts)
        self._branch_cache[(world.world_id, world.active_branch_id)] = forecasts

        br = world.branches[world.active_branch_id]
        br.cached_futures_digest = digest
        ranked = self._rank(forecasts, goal)
        top_fc, top_sc = ranked[0]
        br.selected_action_id = top_fc.action_id
        br.verification_status = "unverified"

        ticket = VerificationTicket(
            world_id=world.world_id,
            branch_id=world.active_branch_id,
            world_revision=world.revision,
            goal_hash=_canon_hash(goal),
            action_id=top_fc.action_id,
            action=list(top_fc.action),
            forecast_digest=digest,
        )
        return {
            "mode_used": used_mode.value,
            "world_revision": world.revision,
            "branch_id": world.active_branch_id,
            "n_futures": len(forecasts),
            "n_predicted_pass": sum(int(sc["pred_pass"]) for _, sc in ranked),
            "forecast_digest": digest,
            "recommended_action_id": top_fc.action_id,
            "recommended_score": top_sc,
            "top8_ids": [fc.action_id for fc, _ in ranked[:8]],
            "ticket": ticket,
            "forecasts": forecasts,
        }

    def observe_and_revise(
        self,
        world: WorldRepresentation,
        observation: ObservationRecord,
        action_ids: list[str],
        actions: list[list[float]],
        goal: dict[str, Any],
    ) -> dict[str, Any]:
        """Ingest a real observation, update persistent memory, revise cached futures, and explain changes."""
        before = self._branch_cache.get((world.world_id, world.active_branch_id))
        if (before is None or len(before) != len(action_ids) or len(actions) != len(action_ids)
                or any(f.source_revision != world.revision or f.action_id != aid or f.action != act
                       for f, aid, act in zip(before, action_ids, actions))):
            before = self.imagine(world, action_ids, actions, goal)["forecasts"]

        # 1. Localize surprise & update persistent physical memory inside world
        inference = self.world_model.infer_from_observation(world, observation, before)
        world.add_observation(observation)

        # 2. Revise cached futures under updated persistent world state
        used_mode, after = self.world_model.forecast(
            world, action_ids, actions, mode=OperatingMode.HYBRID_REVISION, cached_nominal=before
        )
        diff = self.explain_diff(before, after, goal)

        # Tag each revised future with its revision status
        inv_set = set(diff["newly_invalidated_ids"])
        resc_set = set(diff["newly_rescued_ids"])
        for b, a in zip(before, after):
            shift = float(np.linalg.norm(np.asarray(a.end_pos) - np.asarray(b.end_pos)))
            if a.action_id in inv_set:
                a.revision_status = "newly_invalidated"
            elif a.action_id in resc_set:
                a.revision_status = "newly_rescued"
            elif shift > 0.03:
                a.revision_status = "revised"
            else:
                a.revision_status = "reused"

        digest = forecast_list_digest(after)
        self._branch_cache[(world.world_id, world.active_branch_id)] = after
        ranked = self._rank(after, goal)
        top_fc, top_sc = ranked[0]

        br = world.branches[world.active_branch_id]
        br.world_revision = world.revision
        br.cached_futures_digest = digest
        br.selected_action_id = top_fc.action_id
        br.verification_status = "unverified"  # invalidates prior verification immediately!

        ticket = VerificationTicket(
            world_id=world.world_id,
            branch_id=world.active_branch_id,
            world_revision=world.revision,
            goal_hash=_canon_hash(goal),
            action_id=top_fc.action_id,
            action=list(top_fc.action),
            forecast_digest=digest,
        )
        return {
            "mode_used": used_mode.value,
            "world_revision": world.revision,
            "inference": inference,
            "diff_summary": diff,
            "recommended_action_id": top_fc.action_id,
            "recommended_score": top_sc,
            "top8_ids": [fc.action_id for fc, _ in ranked[:8]],
            "ticket": ticket,
            "forecasts": after,
        }

    def intervene_and_replan(
        self,
        world: WorldRepresentation,
        intervention: InterventionSpec,
        branch_id: str,
        branch_label: str,
        action_ids: list[str],
        actions: list[list[float]],
        goal: dict[str, Any],
    ) -> tuple[WorldRepresentation, dict[str, Any]]:
        """Fork a new counterfactual branch with the intervention applied and replan on the altered world."""
        forked = world.apply_intervention_on_new_branch(intervention, branch_id, branch_label)
        res = self.imagine(forked, action_ids, actions, goal)
        return forked, res

    def verify_bound(
        self,
        world: WorldRepresentation,
        ticket: VerificationTicket,
        goal: dict[str, Any],
        verifier_fn: Callable[[WorldRepresentation, list[float], dict[str, Any]], dict[str, Any]],
    ) -> dict[str, Any]:
        """Strictly bind verification to current world_id, branch_id, revision, & goal before running check."""
        if ticket.world_id != world.world_id:
            raise ValueError(f"Cross-world ticket rejected: {ticket.world_id} != {world.world_id}")
        if ticket.branch_id != world.active_branch_id:
            raise ValueError(f"Cross-branch ticket rejected: {ticket.branch_id} != {world.active_branch_id}")
        if ticket.world_revision != world.revision:
            raise ValueError(f"Stale world revision rejected: {ticket.world_revision} != {world.revision}")
        if ticket.goal_hash != _canon_hash(goal):
            raise ValueError("Changed goal rejected for verification ticket!")

        bank = self._branch_cache.get((world.world_id, world.active_branch_id))
        if not bank or world.compute_revision() != world.revision or forecast_list_digest(bank) != ticket.forecast_digest:
            raise ValueError("Forecast bank no longer matches the selected world")
        matches = [f for f in bank if f.action_id == ticket.action_id]
        if len(matches) != 1 or matches[0].source_revision != world.revision or matches[0].action != ticket.action:
            raise ValueError("Selection does not match the forecast action")
        ver = verifier_fn(world, list(matches[0].action), goal)
        br = world.branches[world.active_branch_id]
        br.selected_action_id = ticket.action_id
        br.verification_status = "verified_in_simulator" if ver.get("verified_pass") else "failed_in_simulator"
        return {
            "ticket": ticket.to_dict(),
            "epistemic_disclaimer": "SIMULATED_WORLD_VERIFICATION_NOT_PHYSICAL_PROOF",
            **ver,
        }

    def explain_diff(
        self,
        before: list[TrajectoryForecast],
        after: list[TrajectoryForecast],
        goal: dict[str, Any],
    ) -> dict[str, Any]:
        """Identify reused, revised, newly invalidated, newly rescued futures & newly discovered risks."""
        b_rank = self._rank(before, goal)
        a_rank = self._rank(after, goal)
        newly_invalidated = []
        newly_rescued = []
        new_collision_risks = []
        reused = 0
        revised = 0

        for bf, af in zip(before, after):
            bs = score_forecast_on_goal(bf, goal)
            as_ = score_forecast_on_goal(af, goal)
            shift = float(np.linalg.norm(np.asarray(af.end_pos) - np.asarray(bf.end_pos)))
            if shift <= 0.03:
                reused += 1
            else:
                revised += 1
            if bs["pred_pass"] and not as_["pred_pass"]:
                newly_invalidated.append(af.action_id)
            if not bs["pred_pass"] and as_["pred_pass"]:
                newly_rescued.append(af.action_id)
            if (not bf.hazard_hit and af.hazard_hit) or (not bf.obstacle_hit and af.obstacle_hit):
                new_collision_risks.append(af.action_id)

        old_top = b_rank[0][0].action_id
        new_top = a_rank[0][0].action_id
        old_top_now_safe = score_forecast_on_goal(
            next(f for f in after if f.action_id == old_top), goal
        )["safe"]
        return {
            "reused_count": reused,
            "revised_count": revised,
            "newly_invalidated_ids": newly_invalidated,
            "newly_rescued_ids": newly_rescued,
            "new_collision_risk_ids": new_collision_risks,
            "old_recommended_id": old_top,
            "new_recommended_id": new_top,
            "old_recommended_now_safe": old_top_now_safe,
            "recommendation_changed": old_top != new_top,
        }
