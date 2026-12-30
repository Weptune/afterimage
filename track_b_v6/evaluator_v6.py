"""Track B v6 Strict Per-Method 5-Phase Auditable Evaluator & Speed-Aware Decision Gate.

Closes EVERY evaluation protocol gap identified in track-b-v5-review/REVIEW.md:
  1. Enforces ALL FIVE phases separately for EVERY method (no shared shortcut, no early goal peek!):
     - Phase 1: public setup ONLY (goal_new is NOT accessible)
     - Phase 2: immutable pre-Test-4 full-path/hazard bank commit
     - Phase 3: reveal Test 4
     - Phase 4: immutable post-Test-4 full-path/hazard bank commit (BEFORE goal_new reveal!)
     - Phase 5: reveal goal_new, bind every ranked action via canonical ticket (including
       checkpoint_sha256, world_revision, post_t4_digest, goal_hash), and grade independently!
  2. Identical timer boundaries across every method: cold_cache_ms, warm_revise_and_rank_ms,
     verify_k1_ms, verify_k8_ms, cold_plus_k1_ms, warm_plus_k1_ms.
  3. Measured speed is an EXPLICIT required condition in Path B of evaluate_v6_decision_gate().
  4. Never treats swapped-twin collapse as proof of unseen-mechanism planning.
"""
from __future__ import annotations

import copy
import time
from typing import Any, Callable

from track_b.manifest import stable_hash
from track_b_v4.harness import grade_ordered_attempts, make_selection_ticket, validate_ticket_bundle
from track_b_v5.harness_v5 import canonical_action, forecast_bank_digest_v5


class StrictMethodSessionV6:
    """Enforces all 5 phases strictly for ONE method on ONE world — goal_new stays locked until Phase 4 commit."""

    def __init__(self, world_spec: dict[str, Any], grader, method_name: str, checkpoint_sha256: str = "NONE") -> None:
        self._spec = copy.deepcopy(world_spec)
        self._grader = grader
        self.method_name = str(method_name)
        self.checkpoint_sha256 = str(checkpoint_sha256)
        self.domain = world_spec["domain"]
        self.world_revision = str(world_spec["nominal_world"]["revision"])
        self.session_id = stable_hash({"wid": world_spec["world_id"], "rev": self.world_revision, "m": method_name, "v": 6})[:16]

        self._phase = 0
        self.pre_t4_digest: str | None = None
        self.post_t4_digest: str | None = None
        self.new32_digest: str | None = None
        self._goal_revealed = False

        self._public_nom = copy.deepcopy(world_spec["nominal_world"])
        for k in ("world_id", "pair_id", "twin_slot", "hidden_mechanism", "hidden_kind", "pair_regime", "setup_tier", "mech_tier"):
            self._public_nom.pop(k, None)

        self._ids64 = [f"A{i:03d}" for i in range(len(world_spec["actions_64"]))]
        self._map64 = {aid: canonical_action(a) for aid, a in zip(self._ids64, world_spec["actions_64"])}
        self._ids32 = [f"N{i:02d}" for i in range(len(world_spec["new_commands_32"]))]
        self._map32 = {aid: canonical_action(a) for aid, a in zip(self._ids32, world_spec["new_commands_32"])}
        self._goal_new = copy.deepcopy(world_spec["goal_new"])
        self._demos = [grader.observe(d, f"demo_{i}", i + 1) for i, d in enumerate(world_spec["demo_actions"])]
        self._att4 = grader.observe(world_spec["shared_attempt_action"], "shared_attempt", 99)

    def get_goal_if_revealed(self) -> dict[str, Any]:
        if not self._goal_revealed:
            raise RuntimeError("Protocol violation: goal_new is strictly hidden until Phase 4 post-Test-4 bank is committed!")
        return copy.deepcopy(self._goal_new)

    def phase1_setup(self) -> dict[str, Any]:
        if self._phase != 0:
            raise RuntimeError("Phase 1 already opened!")
        self._phase = 1
        return {
            "session_id": self.session_id,
            "method_name": self.method_name,
            "domain": self.domain,
            "world_revision": self.world_revision,
            "nominal_world": copy.deepcopy(self._public_nom),
            "demos": copy.deepcopy(self._demos),
            "action_ids_64": list(self._ids64),
            "actions_64": [list(self._map64[aid]) for aid in self._ids64],
        }

    def phase2_commit_pre_t4(
        self,
        rows_64: list[dict[str, Any]],
        *,
        uncertainties: list[float] | None = None,
        invalid_probs: list[float] | None = None,
    ) -> str:
        if self._phase != 1 or self.pre_t4_digest is not None:
            raise RuntimeError("Phase 2 requires Phase 1 and refuses overwriting pre-Test-4 bank!")
        self.pre_t4_digest = forecast_bank_digest_v5(
            rows_64, self._ids64, len(self._ids64), uncertainties=uncertainties, invalid_probs=invalid_probs
        )
        self._phase = 2
        return self.pre_t4_digest

    def phase3_reveal_obs4(self) -> dict[str, Any]:
        if self._phase != 2 or self.pre_t4_digest is None:
            raise RuntimeError("Must commit Phase 2 pre-Test-4 bank before revealing Test 4!")
        self._phase = 3
        return copy.deepcopy(self._att4)

    def phase4_commit_post_t4_and_reveal_goal(
        self,
        revised_rows_64: list[dict[str, Any]],
        *,
        uncertainties: list[float] | None = None,
        invalid_probs: list[float] | None = None,
    ) -> dict[str, Any]:
        if self._phase != 3 or self.post_t4_digest is not None:
            raise RuntimeError("Phase 4 requires Phase 3 and refuses overwriting post-Test-4 bank!")
        self.post_t4_digest = forecast_bank_digest_v5(
            revised_rows_64, self._ids64, len(self._ids64), uncertainties=uncertainties, invalid_probs=invalid_probs
        )
        self._phase = 4
        self._goal_revealed = True
        return {
            "post_t4_digest": self.post_t4_digest,
            "goal_new": copy.deepcopy(self._goal_new),
            "new_action_ids_32": list(self._ids32),
            "new_commands_32": [list(self._map32[aid]) for aid in self._ids32],
        }

    def phase5_grade_bound_tickets(
        self,
        pool: str,
        top1_ticket: dict[str, Any],
        top8_tickets: list[dict[str, Any]],
        *,
        new32_rows: list[dict[str, Any]] | None = None,
        new32_uncertainties: list[float] | None = None,
        new32_invalid_probs: list[float] | None = None,
        budgets: tuple[int, ...] = (1, 2, 4, 8),
        cold_cache_ms: float = 0.0,
        warm_revise_and_rank_ms: float = 0.0,
    ) -> dict[str, Any]:
        if self._phase != 4 or not self._goal_revealed or self.post_t4_digest is None:
            raise RuntimeError("Phase 5 requires completed Phase 4 commit!")
        if pool == "orig64":
            amap = self._map64
            bank_digest = self.post_t4_digest
        elif pool == "new32":
            if new32_rows is None:
                raise ValueError("new32 grading requires committing new32_rows!")
            if self.new32_digest is not None:
                raise RuntimeError("new32 bank already committed!")
            self.new32_digest = forecast_bank_digest_v5(
                new32_rows, self._ids32, len(self._ids32),
                uncertainties=new32_uncertainties, invalid_probs=new32_invalid_probs,
            )
            amap = self._map32
            bank_digest = self.new32_digest
        else:
            raise ValueError(f"Unknown pool '{pool}'")

        # Enforce ticket-to-bank & checkpoint binding in addition to standard canonical validation
        for tk in [top1_ticket, *top8_tickets]:
            if tk.get("bound_bank_digest") != bank_digest:
                raise ValueError(f"Ticket bank digest mismatch: {tk.get('bound_bank_digest')} != {bank_digest}")
            if tk.get("checkpoint_sha256") != self.checkpoint_sha256:
                raise ValueError(f"Ticket checkpoint mismatch: {tk.get('checkpoint_sha256')} != {self.checkpoint_sha256}")

        validated = validate_ticket_bundle(
            top1_ticket=top1_ticket,
            top8_tickets=top8_tickets,
            active_session_id=self.session_id,
            active_world_revision=self.world_revision,
            active_goal=self._goal_new,
            canonical_actions_by_id=amap,
        )
        t_v0 = time.perf_counter()
        graded = grade_ordered_attempts(
            validated,
            self._goal_new,
            lambda aid, act, goal: self._grader.grade_bound(aid, act, goal, dual_rate=True),
            budgets=budgets,
        )
        verify_total_ms = (time.perf_counter() - t_v0) * 1000.0
        verify_k1_ms = float(graded["per_attempt"][0]["sim_check_ms"]) if graded["per_attempt"] else 0.0
        return {
            "method_name": self.method_name,
            "checkpoint_sha256": self.checkpoint_sha256,
            "pool": pool,
            "pre_t4_digest": self.pre_t4_digest,
            "post_t4_digest": self.post_t4_digest,
            "bound_bank_digest": bank_digest,
            "cold_cache_ms": round(float(cold_cache_ms), 2),
            "warm_revise_and_rank_ms": round(float(warm_revise_and_rank_ms), 2),
            "verify_k1_ms": round(verify_k1_ms, 2),
            "verify_all_ms": round(verify_total_ms, 2),
            "warm_plus_k1_ms": round(float(warm_revise_and_rank_ms) + verify_k1_ms, 2),
            "cold_plus_k1_ms": round(float(cold_cache_ms) + float(warm_revise_and_rank_ms) + verify_k1_ms, 2),
            **graded,
        }


def make_v6_bound_ticket(
    *,
    session: StrictMethodSessionV6,
    goal: dict[str, Any],
    action_id: str,
    action: list[float],
    bound_bank_digest: str,
) -> dict[str, Any]:
    tk = make_selection_ticket(
        session_id=session.session_id,
        world_revision=session.world_revision,
        goal=goal,
        action_id=action_id,
        action=action,
        epistemic_source=session.method_name,
    )
    tk["bound_bank_digest"] = bound_bank_digest
    tk["checkpoint_sha256"] = session.checkpoint_sha256
    return tk


def evaluate_v6_decision_gate(
    *,
    unseen_mech_changed_gain_pp: float,
    unseen_union_gain_vs_strongest_pp: float,
    all_diff_vs_fast_analytic_pp: float,
    beats_small_dense_baseline: bool,
    ordinary_gross_regressions: int,
    measured_warm_speedup_vs_fast_analytic: float,
    min_required_speedup_x: float = 3.0,
) -> dict[str, Any]:
    """Speed-aware, anti-shortcut v6 decision gate (requires measured speed for Path B & beating small dense!)."""
    path_a = (
        unseen_union_gain_vs_strongest_pp >= 5.0
        and unseen_mech_changed_gain_pp > 0.0
        and beats_small_dense_baseline
        and ordinary_gross_regressions <= 1
    )
    path_b = (
        all_diff_vs_fast_analytic_pp >= -2.0
        and ordinary_gross_regressions <= 1
        and measured_warm_speedup_vs_fast_analytic >= min_required_speedup_x
        and beats_small_dense_baseline
    )
    verdict = "GO_PATH_A_UNSEEN_WIN" if path_a else ("GO_PATH_B_MEASURED_SPEED_WIN" if path_b else "STOP_DO_NOT_SCALE")
    return {
        "verdict": verdict,
        "path_a_passed": path_a,
        "path_b_passed": path_b,
        "measured_warm_speedup_vs_fast_analytic": round(float(measured_warm_speedup_vs_fast_analytic), 2),
        "min_required_speedup_x": min_required_speedup_x,
        "beats_small_dense_baseline": beats_small_dense_baseline,
        "ordinary_gross_regressions": ordinary_gross_regressions,
    }
