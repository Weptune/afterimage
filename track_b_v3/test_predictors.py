"""Regression tests for Track B v3 isolated predictors, tabletop hazard checks, and verification binding."""
from __future__ import annotations

import copy
import unittest

import numpy as np

from track_b.arm_sim import _compiled_arm_model
from track_b.rapier_client import RapierTabletopBridge
from track_b.rivals import _sim_batch
from track_b_v2.evaluator import PrivilegedGraderV2
from track_b_v2.generator import build_pilot_pairs

from .predictors import (
    apply_tabletop_spatial_correction_v3,
    bind_selection_for_verification,
    fit_arm_motor_limit_fast,
    revise_arm_pool_with_reuse,
    simulate_arm_batch_isolated_capped,
    simulate_arm_isolated_capped,
    verify_bound_selection,
)


class TrackBV3PredictorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.pilot = build_pilot_pairs()
        cls.rapier = RapierTabletopBridge()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.rapier.close()

    def test_1_isolated_mujoco_model_never_mutates_cached_grader_model(self) -> None:
        arm_pair = next(p for p in self.pilot if p["domain"] == "arm" and p["pair_regime"] == "informative_hidden")
        wa = arm_pair["twins"][0]
        nom = wa["nominal_world"]
        cached = _compiled_arm_model(*[round(float(x), 4) for x in [nom["l1"], nom["l2"], nom["m1"], nom["m2"], *nom["obstacle"]]])
        orig_range = cached.actuator_ctrlrange.copy()
        self.assertTrue(np.all(orig_range[:, 1] == 25.0))

        # Run capped isolated simulation at 5.0 N*m
        r1 = simulate_arm_isolated_capped(nom, wa["shared_attempt_action"], torque_limit_nm=5.0)
        r2 = simulate_arm_batch_isolated_capped(nom, [wa["shared_attempt_action"]], torque_limit_nm=4.5)[0]
        self.assertEqual(r1["diagnostics"]["torque_limit_nm"], 5.0)
        self.assertEqual(r2["diagnostics"]["torque_limit_nm"], 4.5)
        # Cached shared model MUST remain 100% untouched!
        self.assertTrue(np.array_equal(cached.actuator_ctrlrange, orig_range))

        # Rejects hidden_mechanism input!
        with self.assertRaises(ValueError):
            simulate_arm_isolated_capped(arm_pair["twins"][1]["true_world"], wa["shared_attempt_action"], torque_limit_nm=8.0)

    def test_2_independent_sessions_and_swapped_histories_arm_limit(self) -> None:
        arm_pair = next(p for p in self.pilot if p["domain"] == "arm" and p["pair_regime"] == "informative_hidden")
        wa, wb = arm_pair["twins"]
        ga, gb = PrivilegedGraderV2(wa), PrivilegedGraderV2(wb)
        att_a = ga.observe_action(wa["shared_attempt_action"], "shared_attempt", 99)
        att_b = gb.observe_action(wb["shared_attempt_action"], "shared_attempt", 99)

        fa = fit_arm_motor_limit_fast(wa["nominal_world"], att_a)
        fb = fit_arm_motor_limit_fast(wb["nominal_world"], att_b)
        self.assertFalse(fa["effect_detected"])
        self.assertEqual(fa["torque_limit_nm"], 24.0)
        self.assertTrue(fb["effect_detected"])
        self.assertLess(fb["torque_limit_nm"], 18.0)
        # Exact reuse check: low-torque gentle demos stay reused!
        gentle = wa["demo_actions"]
        pre = simulate_arm_batch_isolated_capped(wa["nominal_world"], gentle, torque_limit_nm=24.0)
        rev = revise_arm_pool_with_reuse(wa["nominal_world"], gentle, pre, fb["torque_limit_nm"])
        self.assertEqual(rev["reused_count"], len(gentle))
        self.assertEqual(rev["resimulated_count"], 0)

    def test_3_tabletop_hazard_reevaluation_and_contact_uncertainty(self) -> None:
        tt_pair = next(p for p in self.pilot if p["domain"] == "tabletop" and p["pair_regime"] == "informative_hidden")
        wa, wb = tt_pair["twins"]
        nom = copy.deepcopy(wa["nominal_world"])
        # Place forbidden zone directly along the shifted +z path so corrected trajectory enters it!
        nom["forbidden_zone"] = {"cx": 2.4, "cz": 1.15, "hx": 0.45, "hz": 0.45}
        gb = PrivilegedGraderV2(wb, rapier=self.rapier)
        demos = [gb.observe_action(d, f"demo_{i}", i + 1) for i, d in enumerate(wb["demo_actions"])]
        att = gb.observe_action(wb["shared_attempt_action"], "shared_attempt", 99)
        obs4 = demos + [att]
        obs_base, _ = _sim_batch("tabletop", nom, [o["action"] for o in obs4], self.rapier)
        cand_acts = [wb["shared_attempt_action"], wb["demo_actions"][0]]
        cand_base, _ = _sim_batch("tabletop", nom, cand_acts, self.rapier)
        # Artificially clear forbidden_hit on base row 0 to prove re-evaluation sets it from corrected coords!
        cand_base[0]["forbidden_hit"] = False
        cand_base[0]["contact_order"] = ["CenterPillar"]

        out = apply_tabletop_spatial_correction_v3(nom, cand_base, cand_acts, obs4, obs_base)
        self.assertTrue(out["effect_detected"])
        # Shifted +z action MUST mark contact list uncertain and clear stale copied events!
        r_shifted = out["rows"][0]
        self.assertTrue(r_shifted["contacts_uncertain"])
        self.assertEqual(r_shifted["contact_prediction_status"], "uncertain_post_correction")
        self.assertEqual(r_shifted["contact_order"], ["UNCERTAIN_POST_CORRECTION"])
        self.assertTrue(r_shifted["forbidden_hit"], "Hazard re-evaluation must detect forbidden zone entry!")
        # Unshifted -z ordinary demo stays nominal_unchanged!
        self.assertFalse(out["rows"][1]["contacts_uncertain"])

    def test_4_selection_and_verification_binding_contract(self) -> None:
        tk = bind_selection_for_verification("A001", [4.0, 0.0, 1.2], "rev_0", {"target_xz": [3.5, 1.2], "radius_m": 0.6})
        # Stale revision MUST fail!
        with self.assertRaises(ValueError):
            verify_bound_selection(tk, "rev_1", {"A001": [4.0, 0.0, 1.2]}, lambda *_: {})
        # Tampered action vector MUST fail!
        with self.assertRaises(ValueError):
            verify_bound_selection(tk, "rev_0", {"A001": [5.0, 0.0, 1.2]}, lambda *_: {})
        # Exact match succeeds and returns non-real-world epistemic label!
        res = verify_bound_selection(tk, "rev_0", {"A001": [4.0, 0.0, 1.2]}, lambda aid, a, g: {"pass_verified": True})
        self.assertTrue(res["pass_verified"])
        self.assertIn("not_real_world_proof", res["verification_epistemic_label"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
