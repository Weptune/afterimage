"""Strictly isolated Track B v2 Evaluator & Privileged Grader.

Fixes every isolation/hygiene issue flagged in REVIEW.md:
  - PlannerSession exposes ONLY nominal_world, actions, sanitized observations (zero hidden contact names!),
    and enforces strict 5-phase lifecycle:
      1. get_initial_bundle() -> nominal_world + 3 demos + 64 actions + initial_goal
      2. commit_3demo_forecasts() -> planner MUST fit 3 demos and commit 64 forecasts BEFORE seeing attempt 4!
      3. reveal_shared_attempt() -> reveals 4th observation (sanitized!)
      4. commit_4obs_update() -> planner commits updated belief BEFORE seeing new_goal & new_commands_32!
      5. reveal_new_objective() -> reveals new_goal + 32 disjoint new commands
      6. submit_choices() -> planner commits chosen action IDs BEFORE grading!
  - PrivilegedGrader is a SEPARATE object holding true_world; planners NEVER receive a reference to it!
  - Cold vs warm verification timings are measured without prepopulated truth-cache shortcuts!
"""
from __future__ import annotations

import copy
import time
from typing import Any

import numpy as np

from track_b.arm_sim import simulate_arm_one
from track_b.evaluator import assert_world_revision_match, score_trajectory_on_goal, trajectory_errors
from track_b.rapier_client import RapierTabletopBridge


def _sanitize_contacts(contacts: list[dict[str, Any]], public_item_names: set[str]) -> list[dict[str, Any]]:
    """Strip any hidden/non-public contact object names so observations never leak hidden mechanism labels!"""
    clean = []
    for c in contacts:
        cc = copy.deepcopy(c)
        if cc.get("b") not in public_item_names and cc.get("b") != "Obstacle":
            cc["b"] = "UnlistedContact"
        if cc.get("a") not in public_item_names and cc.get("a") != "Arm":
            cc["a"] = "UnlistedContact"
        clean.append(cc)
    return clean


class PrivilegedGraderV2:
    """Isolated grading authority holding true_world. NEVER passed to planners."""

    def __init__(self, world_spec: dict[str, Any], rapier: RapierTabletopBridge | None = None) -> None:
        self._spec = copy.deepcopy(world_spec)
        self.domain = world_spec["domain"]
        self.world_id = world_spec["world_id"]
        self._rapier = rapier
        self._public_names = {it["name"] for it in world_spec["nominal_world"].get("items", [])}
        self._unrevealed_mutation: dict[str, list[float]] = {}

    def simulate_true_uncached(self, action: list[float], *, rate_hz: int | None = None) -> tuple[dict[str, Any], float]:
        """Run true world WITHOUT cache shortcuts so cold verification latency is measured honestly."""
        t0 = time.perf_counter()
        tw = self._spec["true_world"]
        if self.domain == "tabletop":
            assert self._rapier is not None
            row = self._rapier.simulate_one(tw, action, rate_hz=rate_hz or 120)
        else:
            row = simulate_arm_one(tw, action, rate_hz=rate_hz or 250)
        return row, (time.perf_counter() - t0) * 1000.0

    def observe_action(self, action: list[float], label: str, noise_offset: int) -> dict[str, Any]:
        raw, _ = self.simulate_true_uncached(action)
        rng = np.random.default_rng(int(self._spec["noise_seed"]) + noise_offset * 97)
        std = float(self._spec.get("noise_std_m", 0.003))
        noisy_path = [
            [round(float(p[0] + rng.normal(0, std)), 4),
             round(float(p[1] + rng.normal(0, std)), 4),
             round(float(p[2] + rng.normal(0, std)), 4)]
            for p in raw["actor_path"]
        ]
        san_contacts = _sanitize_contacts(raw.get("contacts", []), self._public_names)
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
            "contacts": san_contacts,
            "contact_order": [c["b"] for c in san_contacts],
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

    def mutate_unrevealed_action(self, action_id: str, fake_end_pos: list[float]) -> None:
        self._unrevealed_mutation[action_id] = list(fake_end_pos)

    def grade_committed_action(
        self,
        action_id: str,
        action: list[float],
        goal: dict[str, Any],
        *,
        verify_dual_rate: bool = True,
    ) -> dict[str, Any]:
        """Grade a committed action choice with honest uncached cold timing at both integration rates."""
        true_nom, nom_ms = self.simulate_true_uncached(action)
        if action_id in self._unrevealed_mutation:
            true_nom = copy.deepcopy(true_nom)
            true_nom["end_pos"] = list(self._unrevealed_mutation[action_id])
        sc_nom = score_trajectory_on_goal(self.domain, true_nom, goal)
        hi_ms = 0.0
        rate_agreed = True
        sc_hi = sc_nom
        if verify_dual_rate:
            hi_hz = 240 if self.domain == "tabletop" else 500
            true_hi, hi_ms = self.simulate_true_uncached(action, rate_hz=hi_hz)
            sc_hi = score_trajectory_on_goal(self.domain, true_hi, goal)
            rate_agreed = (sc_nom["pass"] == sc_hi["pass"])
        return {
            "action_id": action_id,
            "pass_nom": bool(sc_nom["pass"]),
            "pass_verified": bool(sc_nom["pass"] and sc_hi["pass"] and rate_agreed),
            "rate_agreed": bool(rate_agreed),
            "score": sc_nom,
            "true_row": true_nom,
            "cold_verify_ms": round(nom_ms + hi_ms, 2),
        }

    def compute_dual_rate_feasibility(
        self,
        actions: list[list[float]],
        action_ids: list[str],
        goal: dict[str, Any],
    ) -> dict[str, Any]:
        """Evaluate every action at nominal rate and recheck EVERY nominally passing action at 2x rate."""
        pass_nom: dict[str, bool] = {}
        pass_ver: dict[str, bool] = {}
        true_rows: dict[str, dict[str, Any]] = {}
        losses: dict[str, float] = {}
        for aid, act in zip(action_ids, actions):
            g_nom = self.grade_committed_action(aid, act, goal, verify_dual_rate=False)
            pass_nom[aid] = g_nom["pass_nom"]
            true_rows[aid] = g_nom["true_row"]
            losses[aid] = g_nom["score"]["loss"]
            if g_nom["pass_nom"]:
                g_ver = self.grade_committed_action(aid, act, goal, verify_dual_rate=True)
                pass_ver[aid] = g_ver["pass_verified"]
            else:
                pass_ver[aid] = False
        return {
            "nom_feasible": any(pass_nom.values()),
            "dual_rate_feasible": any(pass_ver.values()),
            "nom_passing_count": int(sum(pass_nom.values())),
            "dual_rate_passing_count": int(sum(pass_ver.values())),
            "pass_nom_by_id": pass_nom,
            "pass_ver_by_id": pass_ver,
            "losses_by_id": losses,
            "true_rows_by_id": true_rows,
        }


class PlannerSessionV2:
    """Strictly public planner-facing session. Holds ZERO access to true_world or PrivilegedGraderV2."""

    def __init__(
        self,
        world_spec: dict[str, Any],
        demos: list[dict[str, Any]],
        shared_attempt: dict[str, Any],
    ) -> None:
        self._nominal = copy.deepcopy(world_spec["nominal_world"])
        self._actions_64 = copy.deepcopy(world_spec["actions_64"])
        self._aids_64 = [f"A{i:03d}" for i in range(len(self._actions_64))]
        self._new_32 = copy.deepcopy(world_spec["new_commands_32"])
        self._nids_32 = [f"N{i:02d}" for i in range(len(self._new_32))]
        self._demos = copy.deepcopy(demos)
        self._shared_attempt = copy.deepcopy(shared_attempt)
        self._goal_initial = copy.deepcopy(world_spec["goal_initial"])
        self._goal_new = copy.deepcopy(world_spec["goal_new"])
        self._phase = "INIT"
        self.committed_3demo_forecasts: dict[str, Any] | None = None
        self.committed_4obs_summary: dict[str, Any] | None = None
        self.committed_choices: dict[str, Any] | None = None

    def get_initial_bundle(self) -> dict[str, Any]:
        self._phase = "INITIAL_GIVEN"
        return {
            "world_id": self._nominal["world_id"],
            "world_revision": self._nominal["revision"],
            "domain": self._nominal["domain"],
            "nominal_world": copy.deepcopy(self._nominal),
            "action_pool": copy.deepcopy(self._actions_64),
            "action_ids": list(self._aids_64),
            "demos": copy.deepcopy(self._demos),
            "initial_goal": copy.deepcopy(self._goal_initial),
        }

    def commit_3demo_forecasts(self, forecasts_by_id: dict[str, Any]) -> None:
        if self._phase != "INITIAL_GIVEN":
            raise RuntimeError(f"Must call get_initial_bundle() first (current phase: {self._phase})")
        if len(forecasts_by_id) != len(self._actions_64):
            raise ValueError(f"Must commit forecasts for all {len(self._actions_64)} actions!")
        self.committed_3demo_forecasts = copy.deepcopy(forecasts_by_id)
        self._phase = "FORECASTS_3DEMO_COMMITTED"

    def reveal_shared_attempt(self) -> dict[str, Any]:
        if self._phase != "FORECASTS_3DEMO_COMMITTED":
            raise RuntimeError("Protocol violation: must commit 3-demo forecasts before seeing 4th attempt!")
        self._phase = "ATTEMPT_REVEALED"
        return copy.deepcopy(self._shared_attempt)

    def commit_4obs_belief_update(self, update_summary: dict[str, Any]) -> None:
        if self._phase != "ATTEMPT_REVEALED":
            raise RuntimeError("Protocol violation: must observe 4th attempt before committing belief update!")
        self.committed_4obs_summary = copy.deepcopy(update_summary)
        self._phase = "BELIEF_UPDATED"

    def reveal_new_objective(self) -> dict[str, Any]:
        if self._phase != "BELIEF_UPDATED":
            raise RuntimeError("Protocol violation: must update world estimate BEFORE receiving new goal & new commands!")
        self._phase = "OBJECTIVE_REVEALED"
        return {
            "new_goal": copy.deepcopy(self._goal_new),
            "new_commands": copy.deepcopy(self._new_32),
            "new_command_ids": list(self._nids_32),
        }

    def commit_action_choices(self, choices: dict[str, Any]) -> None:
        if self._phase != "OBJECTIVE_REVEALED":
            raise RuntimeError("Must receive new objective before committing action choices!")
        self.committed_choices = copy.deepcopy(choices)
        self._phase = "CHOICES_COMMITTED"
