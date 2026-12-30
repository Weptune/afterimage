"""Deterministic regression test suite for Track B.

Covers every required verification check:
  1. Manifest determinism, SHA-256 split hashes, reserved panel exclusion & disjoint new commands
  2. Strict 4-phase protocol enforcement & zero unrevealed-outcome leakage (mutate_unrevealed_action)
  3. Changed contact order & lost contacts detection + contact-aware refresh guard firing
  4. Stale world revision detection on declared edits
  5. Matched history swap sensitivity (right vs matched wrong-world evidence)
  6. Timestamp monotonicity & SO-100 causal earlier-only leakage separation + zero recording-name leak
  7. Bit-identical deterministic reproducibility in both Rapier tabletop and MuJoCo arm
  8. Untrained DenseLateConditionedMLPInterface refusal to be scored for prediction quality
"""
from __future__ import annotations

import copy
import json
import unittest
from pathlib import Path

from .arm_sim import simulate_arm_one
from .evaluator import HiddenWorldEvaluator, assert_world_revision_match, trajectory_errors
from .manifest import assert_fresh_dev_seed, build_frozen_manifest
from .rapier_client import RapierTabletopBridge
from .real_audit import _parse_so100_episode_key, is_strictly_earlier_clip, run_real_audit
from .rivals import (
    DenseLateConditionedMLPInterface,
    FiniteDifferenceRevisionBank,
    _sim_batch,
    apply_local_residual_correction,
    fit_extended,
    rank_candidates_for_goal,
)


class TrackBRegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.manifest = build_frozen_manifest()
        cls.worlds_by_id = {w["world_id"]: w for w in cls.manifest["worlds"]}
        cls.rapier = RapierTabletopBridge()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.rapier.close()

    def test_1_manifest_determinism_and_seed_hygiene(self) -> None:
        m2 = build_frozen_manifest()
        self.assertEqual(self.manifest["manifest_sha256"], m2["manifest_sha256"])
        self.assertEqual(self.manifest["split_hashes"], m2["split_hashes"])
        self.assertEqual(self.manifest["total_worlds"], 52)
        self.assertIn("UNGENERATED", self.manifest["confirmation_partition_status"])

        for bad_seed in (1, 500, 2001, 2150, 9010, 79001):
            with self.assertRaises(ValueError):
                assert_fresh_dev_seed(bad_seed)

        # Verify genuinely-new commands are strictly disjoint from actions_64
        for w in self.manifest["worlds"]:
            pool_set = {tuple(a) for a in w["actions_64"]}
            new_set = {tuple(a) for a in w["new_commands"]}
            self.assertEqual(len(pool_set & new_set), 0, f"Overlap in {w['world_id']}")

    def test_2_protocol_order_and_unrevealed_outcome_leakage_invariance(self) -> None:
        w = self.worlds_by_id["tt_71005"]

        # Protocol violation checks
        ev_bad = HiddenWorldEvaluator(w, pool_size=64, rapier=self.rapier)
        with self.assertRaises(RuntimeError):
            ev_bad.reveal_shared_attempt()
        with self.assertRaises(RuntimeError):
            ev_bad.reveal_new_goal_and_commands()

        # Leakage invariance: run once clean, once with mutated unrevealed candidate A012
        def _run_planner(mutate: bool) -> tuple[dict, list[bool], str]:
            ev = HiddenWorldEvaluator(w, pool_size=64, rapier=self.rapier)
            if mutate:
                ev.mutate_unrevealed_action("A012", [99.0, 0.0, -99.0])
            pub = ev.get_public_bundle()
            nom = pub["nominal_world"]
            acts = pub["action_pool"]
            aids = pub["action_ids"]
            bank = FiniteDifferenceRevisionBank(
                "tabletop", nom, {"friction_scale": 1.0, "bounce_scale": 1.0, "drag_add": 0.0, "ax": 0.0, "az": 0.0},
                acts, aids, rapier=self.rapier
            )
            ev.commit_pre_evidence_forecasts("leak_test", {aid: r["end_pos"] for aid, r in zip(aids, bank.anchor_rows)})
            att = ev.reveal_shared_attempt()
            fit = fit_extended("tabletop", nom, pub["demos"] + [att], rapier=self.rapier)
            rev = bank.revise(fit["world"], fit["params"], obs_residual_m=fit["fit_rmse_m"])
            goal = ev.reveal_new_goal_and_commands()["new_goal"]
            rk = rank_candidates_for_goal("tabletop", rev["guarded_rows"], aids, goal)
            # Confirm mutation actually changes privileged grading of A012 (so test isn't vacuous!)
            g12 = ev.grade_candidate("A012", acts[12], goal, verify_dual_rate=False)
            if mutate:
                self.assertGreater(g12["score"]["endpoint_dist_m"], 50.0)
            return fit["params"], rev["guard_flags"], rk["first_choice_id"]

        p1, g1, c1 = _run_planner(mutate=False)
        p2, g2, c2 = _run_planner(mutate=True)
        self.assertEqual(p1, p2)
        self.assertEqual(g1, g2)
        self.assertEqual(c1, c2)

    def test_3_changed_contact_order_and_lost_contacts(self) -> None:
        # Changed contact order via hidden bumper in tt_71017
        w = self.worlds_by_id["tt_71017"]
        act = w["actions_64"][42]  # hits BankWall nominally, HiddenBumper in true world
        r_nom = self.rapier.simulate_one(w["nominal_world"], act, rate_hz=120)
        r_tru = self.rapier.simulate_one(w["true_world"], act, rate_hz=120)
        err = trajectory_errors(r_nom, r_tru)
        self.assertFalse(err["contact_order_match"])
        self.assertIn("HiddenBumper", err["true_contact_order"])

        # Lost contact: reduce launch speed so BankWall is never reached
        act_slow = [2.2, 0.0, -0.9]
        r_fast = self.rapier.simulate_one(w["nominal_world"], [5.6, 0.0, -2.5], rate_hz=120)
        r_slow = self.rapier.simulate_one(w["nominal_world"], act_slow, rate_hz=120)
        self.assertGreater(len(r_fast["contact_order"]), 0)
        self.assertEqual(len(r_slow["contact_order"]), 0)
        self.assertFalse(trajectory_errors(r_fast, r_slow)["contact_order_match"])

        # Contact-aware guard MUST flag contact-bearing action for refresh
        bank = FiniteDifferenceRevisionBank(
            "tabletop", w["nominal_world"],
            {"friction_scale": 1.0, "bounce_scale": 1.0, "drag_add": 0.0, "ax": 0.0, "az": 0.0},
            [act, act_slow], ["A0", "A1"], rapier=self.rapier,
        )
        rev = bank.revise(w["nominal_world"], {"friction_scale": 1.1, "drag_add": 0.0, "ax": 0.0, "az": 0.0})
        self.assertTrue(rev["guard_flags"][0], "Contact-bearing action A0 must be flagged by guard!")
        self.assertIn("anchor_has_contact", rev["guard_reasons"][0])

    def test_4_stale_world_revision_rejection(self) -> None:
        w = copy.deepcopy(self.worlds_by_id["tt_71001"]["nominal_world"])
        cached_rev = w["revision"]
        assert_world_revision_match(cached_rev, w)  # runtime helper OK
        bank = FiniteDifferenceRevisionBank(
            "tabletop", w,
            {"friction_scale": 1.0, "bounce_scale": 1.0, "drag_add": 0.0, "ax": 0.0, "az": 0.0},
            self.worlds_by_id["tt_71001"]["actions_64"][:2], ["A0", "A1"], rapier=self.rapier,
        )
        w_edited = copy.deepcopy(w)
        w_edited["revision"] = "rev_1_mass_edit"
        w_edited["mass_scale"] = 1.75
        # Actual runtime bank.revise() MUST reject stale world revision by default!
        with self.assertRaises(ValueError):
            bank.revise(w_edited, {"friction_scale": 1.0, "drag_add": 0.0, "ax": 0.0, "az": 0.0})
        # Explicit opt-in override succeeds
        rev = bank.revise(w_edited, {"friction_scale": 1.0, "drag_add": 0.0, "ax": 0.0, "az": 0.0}, allow_revision_change=True)
        self.assertEqual(len(rev["guarded_rows"]), 2)

    def test_5_matched_history_swap_sensitivity(self) -> None:
        w_right = self.worlds_by_id["tt_71005"]  # localized_rough_strip
        w_wrong = self.worlds_by_id["tt_71013"]  # localized_crosswind_zone

        ev_r = HiddenWorldEvaluator(w_right, pool_size=64, rapier=self.rapier)
        pub_r = ev_r.get_public_bundle()
        ev_r.commit_pre_evidence_forecasts("r", {aid: {} for aid in pub_r["action_ids"]})
        obs_right = pub_r["demos"] + [ev_r.reveal_shared_attempt()]

        ev_w = HiddenWorldEvaluator(w_wrong, pool_size=64, rapier=self.rapier)
        pub_w = ev_w.get_public_bundle()
        ev_w.commit_pre_evidence_forecasts("w", {aid: {} for aid in pub_w["action_ids"]})
        obs_wrong = pub_w["demos"] + [ev_w.reveal_shared_attempt()]

        fit_r = fit_extended("tabletop", pub_r["nominal_world"], obs_right, rapier=self.rapier)
        fit_w = fit_extended("tabletop", pub_r["nominal_world"], obs_wrong, rapier=self.rapier)
        self.assertNotEqual(fit_r["params"], fit_w["params"])

        goal = ev_r.reveal_new_goal_and_commands()["new_goal"]
        rows_r, _ = _sim_batch("tabletop", fit_r["world"], pub_r["action_pool"], self.rapier)
        corr_r, _ = apply_local_residual_correction("tabletop", rows_r, pub_r["action_pool"], obs_right, fit_r["per_obs_rows"])
        rows_w, _ = _sim_batch("tabletop", fit_w["world"], pub_r["action_pool"], self.rapier)
        corr_w, _ = apply_local_residual_correction("tabletop", rows_w, pub_r["action_pool"], obs_wrong, fit_w["per_obs_rows"])

        rk_r = rank_candidates_for_goal("tabletop", corr_r, pub_r["action_ids"], goal)
        rk_w = rank_candidates_for_goal("tabletop", corr_w, pub_r["action_ids"], goal)
        g_r = ev_r.grade_candidate(rk_r["first_choice_id"], pub_r["action_pool"][rk_r["first_choice_idx"]], goal, verify_dual_rate=False)
        g_w = ev_r.grade_candidate(rk_w["first_choice_id"], pub_r["action_pool"][rk_w["first_choice_idx"]], goal, verify_dual_rate=False)
        self.assertLess(g_r["score"]["endpoint_dist_m"], g_w["score"]["endpoint_dist_m"])

    def test_6_timestamps_monotonic_and_real_causal_ordering_privacy(self) -> None:
        # Check monotonic timestamps in both domains
        for wid in ("tt_71005", "arm_72017"):
            w = self.worlds_by_id[wid]
            ev = HiddenWorldEvaluator(w, pool_size=64, rapier=self.rapier if w["domain"] == "tabletop" else None)
            pub = ev.get_public_bundle()
            for obs in pub["demos"]:
                ts = obs["timestamps"]
                self.assertEqual(ts[0], 0.0)
                self.assertTrue(all(ts[i + 1] > ts[i] for i in range(len(ts) - 1)))

        # Check SO-100 strict chronological rule: demo clip END must precede query START!
        p_q, ep_q, fr_q = _parse_so100_episode_key("sess_a task 5 300")
        p_e, ep_e, _ = _parse_so100_episode_key("sess_a task 3 500")
        p_same, ep_same, fr_same = _parse_so100_episode_key("sess_a task 5 120")
        p_f, ep_f, _ = _parse_so100_episode_key("sess_a task 8 100")
        p_other, ep_other, _ = _parse_so100_episode_key("sess_b task 1 10")
        ok_e, cat_e = is_strictly_earlier_clip(p_e, ep_e, None, p_q, ep_q, fr_q)
        self.assertTrue(ok_e)
        self.assertEqual(cat_e, "strict_earlier_episode")
        # Same episode with unknown clip end MUST be rejected (could overlap query!)
        ok_unk, cat_unk = is_strictly_earlier_clip(p_same, ep_same, None, p_q, ep_q, fr_q)
        self.assertFalse(ok_unk)
        self.assertEqual(cat_unk, "same_ep_end_unknown")
        # Same episode with explicit end_frame <= query_start passes; end_frame > query_start fails!
        self.assertTrue(is_strictly_earlier_clip(p_same, ep_same, 280, p_q, ep_q, fr_q)[0])
        self.assertFalse(is_strictly_earlier_clip(p_same, ep_same, 350, p_q, ep_q, fr_q)[0])
        # Future episode fails; cross-recording is marked unverified (not future-proven)
        self.assertFalse(is_strictly_earlier_clip(p_f, ep_f, None, p_q, ep_q, fr_q)[0])
        ok_cr, cat_cr = is_strictly_earlier_clip(p_other, ep_other, None, p_q, ep_q, fr_q)
        self.assertFalse(ok_cr)
        self.assertEqual(cat_cr, "cross_recording_unverified")

        # Check privacy & schema on real audit if present
        ra = Path("outputs_track_b_v2/v1_reconciliation/real_audit_v2.json")
        if ra.is_file():
            txt = ra.read_text(encoding="utf-8")
            self.assertNotIn(".h5", txt)
            self.assertNotIn("?/", txt)
            data = json.loads(txt)
            # Pushing planning regret must be ~1.94 mm (NOT ~6.71 mm spread!)
            c3 = data["real_planar_pushing"]["mix_split_scores"]["corrected@3"]
            self.assertAlmostEqual(c3["planning_regret_mm"], 1.94367, places=3)
            self.assertGreater(c3["predicted_spread_mean_mm"], 6.0)

    def test_9_variant_specific_feasibility_labels(self) -> None:
        fp = Path("outputs_track_b_v2/v1_reconciliation/per_request_rows_fixed.jsonl")
        if not fp.is_file():
            self.skipTest("Run python -m track_b.v1_reconcile first")
        rows = [json.loads(line) for line in fp.read_text(encoding="utf-8").splitlines() if line.strip()]
        new_rows = [r for r in rows if r["command_group"] == "genuinely_new_16" and r["method"] == "no_update"]
        self.assertEqual(len(new_rows), 52)
        self.assertEqual(sum(r["pool_solvable_nom"] for r in new_rows), 20)
        self.assertEqual(sum(r["pool_solvable_dual_rate"] for r in new_rows), 20)
        orig_rows = [r for r in rows if r["command_group"] == "previously_forecast_64" and r["method"] == "no_update"]
        self.assertEqual(sum(r["pool_solvable_nom"] for r in orig_rows), 40)
        self.assertEqual(sum(r["pool_solvable_dual_rate"] for r in orig_rows), 36)

    def test_7_deterministic_reproducibility(self) -> None:
        w_tt = self.worlds_by_id["tt_71005"]
        r1 = self.rapier.simulate_one(w_tt["true_world"], w_tt["actions_64"][10], rate_hz=120)
        r2 = self.rapier.simulate_one(w_tt["true_world"], w_tt["actions_64"][10], rate_hz=120)
        self.assertEqual(r1["actor_path"], r2["actor_path"])
        self.assertEqual(r1["contact_order"], r2["contact_order"])

        w_arm = self.worlds_by_id["arm_72017"]
        a1 = simulate_arm_one(w_arm["true_world"], w_arm["actions_64"][10], rate_hz=250)
        a2 = simulate_arm_one(w_arm["true_world"], w_arm["actions_64"][10], rate_hz=250)
        self.assertEqual(a1["actor_path"], a2["actor_path"])
        self.assertEqual(a1["q_path"], a2["q_path"])

    def test_8_untrained_mlp_interface_refuses_scoring(self) -> None:
        mlp = DenseLateConditionedMLPInterface(width=512)
        self.assertFalse(mlp.is_trained)
        with self.assertRaises(RuntimeError):
            mlp.predict_for_benchmark()
        prof = mlp.profile_interface(batch_candidates=64, active_slots=8, reps=3)
        self.assertEqual(prof["status"], "untrained_interface_only")
        self.assertGreater(prof["param_count"], 4_000_000)


if __name__ == "__main__":
    unittest.main(verbosity=2)
