"""Deterministic unit & protocol-integrity tests for Track B v2."""
from __future__ import annotations

import unittest

from track_b.rapier_client import RapierTabletopBridge
from track_b.rivals import _sim_batch, fit_extended

from .evaluator import PlannerSessionV2, PrivilegedGraderV2, _sanitize_contacts
from .generator import assert_v2_dev_seed, build_frozen_v2_manifest, build_pilot_pairs
from .pilot import run_public_metadata_shortcut_audit
from .rivals import apply_overlap_or_regime_correction, calibrated_pass_probability, rank_with_calibration


class TrackBV2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.pub, cls.priv = build_frozen_v2_manifest()
        cls.rapier = RapierTabletopBridge()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.rapier.close()

    def test_1_seed_hygiene_and_canonical_digest_determinism(self) -> None:
        pub2, priv2 = build_frozen_v2_manifest()
        self.assertEqual(self.pub["public_manifest_sha256"], pub2["public_manifest_sha256"])
        self.assertEqual(self.priv["full_private_canonical_sha256"], priv2["full_private_canonical_sha256"])
        self.assertIn("UNGENERATED", self.pub["confirmation_partition_status"])
        for bad in (10, 2005, 2110, 9020, 71005, 72017, 79001):
            with self.assertRaises(ValueError):
                assert_v2_dev_seed(bad)

    def test_2_twin_symmetry_disjoint_pools_and_split_separation(self) -> None:
        split_fams: dict[str, set[str]] = {"dev_split_a": set(), "dev_split_b": set()}
        for p in self.priv["pairs"]:
            wa, wb = p["twins"]
            # Twin pairs stay together in the same split
            self.assertEqual(wa["split_name"], wb["split_name"])
            split_fams[wa["split_name"]].add(f"{wa['domain']}:{wa['setup_family']}")
            # Public fields identical excluding opaque world_id
            na = {k: v for k, v in wa["nominal_world"].items() if k != "world_id"}
            nb = {k: v for k, v in wb["nominal_world"].items() if k != "world_id"}
            self.assertEqual(na, nb)
            self.assertEqual(wa["demo_actions"], wb["demo_actions"])
            self.assertEqual(wa["shared_attempt_action"], wb["shared_attempt_action"])
            self.assertEqual(wa["actions_64"], wb["actions_64"])
            self.assertEqual(wa["new_commands_32"], wb["new_commands_32"])
            self.assertEqual(wa["goal_new"], wb["goal_new"])
            self.assertEqual(wa["noise_seed"], wb["noise_seed"])
            self.assertNotEqual(wa["world_id"], wb["world_id"])
            # Disjoint 64 vs 32 command pools
            s64 = {tuple(a) for a in wa["actions_64"]}
            s32 = {tuple(a) for a in wa["new_commands_32"]}
            self.assertEqual(len(s64 & s32), 0)
        # Setup families strictly separated across dev_split_a and dev_split_b!
        self.assertEqual(len(split_fams["dev_split_a"] & split_fams["dev_split_b"]), 0)

    def test_3_public_metadata_shortcut_audit_at_chance(self) -> None:
        audit = run_public_metadata_shortcut_audit(self.priv["pairs"])
        self.assertEqual(audit["max_public_feature_diff_within_twin_pair_excluding_id"], 0.0)
        self.assertAlmostEqual(audit["lopo_accuracy_public_features_no_id"], 0.5, places=3)
        self.assertTrue(audit["shortcut_free"])

    def test_4_contact_sanitization_strips_hidden_names(self) -> None:
        raw = [{"a": "SliderBox", "b": "HiddenBumper", "time_s": 0.4}, {"a": "SliderBox", "b": "BankWall", "time_s": 0.8}]
        clean = _sanitize_contacts(raw, {"SliderBox", "CenterPillar", "BankWall"})
        self.assertEqual(clean[0]["b"], "UnlistedContact")
        self.assertEqual(clean[1]["b"], "BankWall")

    def test_5_strict_5phase_session_and_unrevealed_leakage_invariance(self) -> None:
        pair = build_pilot_pairs()[0]
        wb = pair["twins"][1]
        grader = PrivilegedGraderV2(wb, rapier=self.rapier)
        demos = [grader.observe_action(d, f"demo_{i}", i + 1) for i, d in enumerate(wb["demo_actions"])]
        att = grader.observe_action(wb["shared_attempt_action"], "shared_attempt", 99)

        # Protocol ordering checks
        sess = PlannerSessionV2(wb, demos, att)
        with self.assertRaises(RuntimeError):
            sess.reveal_shared_attempt()
        pub = sess.get_initial_bundle()
        with self.assertRaises(RuntimeError):
            sess.reveal_shared_attempt()
        with self.assertRaises(RuntimeError):
            sess.reveal_new_objective()

        # Leakage invariance: mutating an unrevealed action in grader cannot change session choices!
        def _run(mutate: bool) -> str:
            g = PrivilegedGraderV2(wb, rapier=self.rapier)
            if mutate:
                g.mutate_unrevealed_action("A010", [88.0, 0.0, -88.0])
            ds = [g.observe_action(d, f"demo_{i}", i + 1) for i, d in enumerate(wb["demo_actions"])]
            at = g.observe_action(wb["shared_attempt_action"], "shared_attempt", 99)
            s = PlannerSessionV2(wb, ds, at)
            b = s.get_initial_bundle()
            f3 = fit_extended("tabletop", b["nominal_world"], b["demos"], rapier=self.rapier)
            r3, _ = _sim_batch("tabletop", f3["world"], b["action_pool"], self.rapier)
            s.commit_3demo_forecasts({aid: r["end_pos"] for aid, r in zip(b["action_ids"], r3)})
            a4 = s.reveal_shared_attempt()
            obs4 = b["demos"] + [a4]
            o_base, _ = _sim_batch("tabletop", f3["world"], [o["action"] for o in obs4], self.rapier)
            r4, u4 = apply_overlap_or_regime_correction("tabletop", b["nominal_world"], r3, b["action_pool"], obs4, o_base)
            s.commit_4obs_belief_update({"method": "overlap"})
            obj = s.reveal_new_objective()
            rk = rank_with_calibration("tabletop", r4, b["action_ids"], obj["new_goal"], u4)
            s.commit_action_choices({"orig64": rk["first_choice_id"]})
            return rk["first_choice_id"]

        self.assertEqual(_run(False), _run(True))

    def test_6_continuous_calibration_probability_bounds(self) -> None:
        p_near = calibrated_pass_probability("tabletop", {"end_pos": [3.5, 0.16, 1.5], "forbidden_hit": False},
                                             {"target_xz": [3.5, 1.5], "radius_m": 0.56}, 0.12)
        p_far = calibrated_pass_probability("tabletop", {"end_pos": [1.0, 0.16, -1.5], "forbidden_hit": False},
                                            {"target_xz": [3.5, 1.5], "radius_m": 0.56}, 0.12)
        self.assertGreater(p_near, 0.90)
        self.assertLess(p_far, 0.05)


if __name__ == "__main__":
    unittest.main(verbosity=2)
