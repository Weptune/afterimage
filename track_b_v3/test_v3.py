"""Deterministic integrity tests for Track B v3 unbiased crossed mechanism-holdout benchmark."""
from __future__ import annotations

import unittest

from .run_v3 import StrictSessionV3, _strip_ids_from_public_world
from .v3_arm_sim import simulate_arm_v3_truth
from .v3_generator import assert_v3_dev_seed, audit_v3_geometry_to_mechanism_shortcuts, build_frozen_v3_manifest


class TrackBV3BenchmarkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.manifest = build_frozen_v3_manifest()

    def test_1_seed_hygiene_and_complete_code_hashes(self) -> None:
        for bad in (5, 2005, 71005, 74001, 75001, 79001):
            with self.assertRaises(ValueError):
                assert_v3_dev_seed(bad)
        self.assertIn("track_b/arm_sim.py", self.manifest["code_sha256"])
        self.assertIn("track_b/rapier_worker.mjs", self.manifest["code_sha256"])
        self.assertIn("track_b_v3/predictors.py", self.manifest["code_sha256"])
        self.assertIn("mujoco", self.manifest["dependencies"])

    def test_2_orthogonal_tabletop_crossing_and_arm_diversity(self) -> None:
        audit = audit_v3_geometry_to_mechanism_shortcuts(self.manifest["pairs"])
        self.assertTrue(audit["shape_mechanism_perfectly_orthogonal"])
        self.assertEqual(audit["arm_distinct_geometries"], 6)
        self.assertEqual(len(audit["arm_distinct_informative_mechanisms"]), 4)

    def test_3_id_stripping_and_strict_phase_enforcement(self) -> None:
        p = self.manifest["pairs"][0]
        wa = p["twins"][0]
        cleaned = _strip_ids_from_public_world(wa["nominal_world"])
        for forbidden in ("world_id", "pair_id", "twin_slot", "hidden_mechanism", "pair_regime"):
            self.assertNotIn(forbidden, cleaned)

        sess = StrictSessionV3(wa, [], {})
        with self.assertRaises(RuntimeError):
            sess.reveal_attempt4()
        sess.get_initial_bundle()
        with self.assertRaises(RuntimeError):
            sess.reveal_objective()

    def test_4_v3_arm_heldout_mechanisms_silent_on_gentle_demos_active_on_fast_test4(self) -> None:
        for p in self.manifest["pairs"]:
            if p["domain"] != "arm":
                continue
            wa, wb = p["twins"]
            ra0 = simulate_arm_v3_truth(wa["true_world"], wa["demo_actions"][0])
            rb0 = simulate_arm_v3_truth(wb["true_world"], wb["demo_actions"][0])
            self.assertEqual(ra0["actor_path"], rb0["actor_path"], f"Demo 0 leaked in {p['hidden_kind']} ({p['setup_family']})!")
            ra4 = simulate_arm_v3_truth(wa["true_world"], wa["shared_attempt_action"])
            rb4 = simulate_arm_v3_truth(wb["true_world"], wb["shared_attempt_action"])
            if p["pair_regime"].startswith("informative_"):
                self.assertNotEqual(ra4["actor_path"], rb4["actor_path"], f"Test 4 failed to trigger {p['hidden_kind']}!")
            elif p["pair_regime"] == "uninformative_fourth":
                self.assertEqual(ra4["actor_path"], rb4["actor_path"], "Uninformative 4th should stay silent!")


if __name__ == "__main__":
    unittest.main(verbosity=2)
