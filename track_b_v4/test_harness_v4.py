"""Unit tests for Track B v4 hardened selection binding, strict session commits, freeze/drift refusal, and split hygiene."""
from __future__ import annotations

import copy
import json
import math
import tempfile
import unittest
from pathlib import Path

from .freeze_v4 import assert_v4_fresh_dev_seed, build_v4_manifest_object, freeze_to_disk
from .harness import (
    StrictComparisonSessionV4,
    grade_ordered_attempts,
    make_selection_ticket,
    strip_non_public_fields,
    validate_ticket_bundle,
)
from .scorer_v4 import verify_frozen_manifest


class TrackBV4HarnessTests(unittest.TestCase):
    def test_1_strict_ticket_validation_rejects_all_malformed_cases(self) -> None:
        goal = {"target_xz": [3.5, 1.5], "radius_m": 0.6}
        canon = {"A000": [3.0, 0.0, 1.0], "A001": [4.0, 0.0, 1.2]}
        good1 = make_selection_ticket(session_id="s1", world_revision="rev_a", goal=goal, action_id="A000", action=[3.0, 0.0, 1.0])
        good2 = make_selection_ticket(session_id="s1", world_revision="rev_a", goal=goal, action_id="A001", action=[4.0, 0.0, 1.2])

        # Valid passes and returns canonical exact vectors
        ordered = validate_ticket_bundle(
            top1_ticket=good1, top8_tickets=[good1, good2],
            active_session_id="s1", active_world_revision="rev_a", active_goal=goal, canonical_actions_by_id=canon,
        )
        self.assertEqual([x[0] for x in ordered], ["A000", "A001"])

        # 1. Unknown ID
        bad_id = make_selection_ticket(session_id="s1", world_revision="rev_a", goal=goal, action_id="A999", action=[3.0, 0.0, 1.0])
        with self.assertRaises(ValueError):
            validate_ticket_bundle(top1_ticket=bad_id, top8_tickets=[bad_id], active_session_id="s1", active_world_revision="rev_a", active_goal=goal, canonical_actions_by_id=canon)

        # 2. Short & long action vectors (zip bug fixed!)
        for bad_vec in ([3.0, 0.0], [3.0, 0.0, 1.0, 9.9]):
            bad_dim = make_selection_ticket(session_id="s1", world_revision="rev_a", goal=goal, action_id="A000", action=bad_vec)
            with self.assertRaises(ValueError):
                validate_ticket_bundle(top1_ticket=bad_dim, top8_tickets=[bad_dim], active_session_id="s1", active_world_revision="rev_a", active_goal=goal, canonical_actions_by_id=canon)

        # 3. Nonfinite action vector (NaN / Inf)
        with self.assertRaises(ValueError):
            make_selection_ticket(session_id="s1", world_revision="rev_a", goal=goal, action_id="A000", action=[math.nan, 0.0, 1.0])
        with self.assertRaises(ValueError):
            make_selection_ticket(session_id="s1", world_revision="rev_a", goal=goal, action_id="A000", action=[math.inf, 0.0, 1.0])

        # 4. Changed goal
        with self.assertRaises(ValueError):
            validate_ticket_bundle(top1_ticket=good1, top8_tickets=[good1], active_session_id="s1", active_world_revision="rev_a", active_goal={"target_xz": [9.9, 1.5], "radius_m": 0.6}, canonical_actions_by_id=canon)

        # 5. Stale revision
        with self.assertRaises(ValueError):
            validate_ticket_bundle(top1_ticket=good1, top8_tickets=[good1], active_session_id="s1", active_world_revision="rev_b", active_goal=goal, canonical_actions_by_id=canon)

        # 6. Cross-session ticket
        with self.assertRaises(ValueError):
            validate_ticket_bundle(top1_ticket=good1, top8_tickets=[good1], active_session_id="s_other", active_world_revision="rev_a", active_goal=goal, canonical_actions_by_id=canon)

        # 7. Inconsistent top-1 vs top-8 & duplicate IDs
        with self.assertRaises(ValueError):
            validate_ticket_bundle(top1_ticket=good1, top8_tickets=[good2, good1], active_session_id="s1", active_world_revision="rev_a", active_goal=goal, canonical_actions_by_id=canon)
        with self.assertRaises(ValueError):
            validate_ticket_bundle(top1_ticket=good1, top8_tickets=[good1, good1], active_session_id="s1", active_world_revision="rev_a", active_goal=goal, canonical_actions_by_id=canon)

    def test_2_session_real_forecast_and_revision_digests_before_reveal(self) -> None:
        nom = {"domain": "tabletop", "world_id": "LEAK_ID", "hidden_mechanism": {"kind": "secret"}, "items": []}
        acts64 = [[float(i), 0.0, 1.0] for i in range(4)]
        acts32 = [[float(i) + 0.5, 0.0, 1.0] for i in range(2)]
        sess = StrictComparisonSessionV4(
            nominal_world=nom, actions_64=acts64, new_commands_32=acts32,
            demos_3=[], attempt_4={"action": [1.0, 0.0, 1.0]}, goal_new={"target_xz": [3.0, 1.0], "radius_m": 0.5},
            world_revision="rev_unique_1",
        )
        pub = sess.get_public_initial()
        self.assertNotIn("world_id", pub["nominal_world"])
        self.assertNotIn("hidden_mechanism", pub["nominal_world"])
        with self.assertRaises(RuntimeError):
            sess.reveal_test4()
        fake_rows = [{"actor_path": [[0, 0, 0], [1, 0, 1]], "end_pos": [1, 0, 1]} for _ in range(4)]
        d1 = sess.commit_pre_test4_forecasts(fake_rows)
        self.assertEqual(len(d1), 64)
        _ = sess.reveal_test4()
        with self.assertRaises(RuntimeError):
            sess.reveal_new_objective()
        d2 = sess.commit_post_test4_revision(fake_rows)
        self.assertEqual(len(d2), 64)
        obj = sess.reveal_new_objective()
        self.assertEqual(len(obj["new_commands"]), 2)

        # Grading records exact budgets 1/2/4/8 & separates sim checks from wall time
        g = grade_ordered_attempts(
            [("A000", [0.0, 0.0, 1.0]), ("A001", [1.0, 0.0, 1.0])],
            obj["new_goal"],
            lambda aid, a, gl: {"pass_nom": aid == "A001", "pass_verified": aid == "A001", "rate_agreed": True, "score": {"endpoint_dist_m": 0.1}, "cold_verify_ms": 5.0},
        )
        self.assertFalse(g["hits_by_budget"]["k1"])
        self.assertTrue(g["hits_by_budget"]["k2"])
        self.assertEqual(g["sim_check_ms_to_first_ver"], 10.0)

    def test_3_v4_split_disjoint_setups_mechanisms_and_drift_refusal(self) -> None:
        for bad in (10, 2005, 71005, 74001, 75001, 76001, 79001):
            with self.assertRaises(ValueError):
                assert_v4_fresh_dev_seed(bad)

        m = build_v4_manifest_object()
        self.assertEqual(m["n_pairs"], 48)
        self.assertEqual(m["n_worlds"], 96)
        # Verify arm in_family_setup geometries and unseen_setup geometries are 100% DISJOINT!
        in_fams = {p["setup_family"] for p in m["pairs"] if p["domain"] == "arm" and p["setup_tier"] == "in_family_setup"}
        un_fams = {p["setup_family"] for p in m["pairs"] if p["domain"] == "arm" and p["setup_tier"] == "unseen_setup"}
        self.assertEqual(len(in_fams), 4)
        self.assertEqual(len(un_fams), 4)
        self.assertEqual(len(in_fams & un_fams), 0)

        # Verify twin presentation order is actually randomized (both orders occur!)
        first_slots = {p["twins"][0]["twin_slot"] for p in m["pairs"]}
        self.assertEqual(first_slots, {"twin_a", "twin_b"})

        # Verify freeze refuses overwrite & scorer refuses drift!
        with tempfile.TemporaryDirectory() as td:
            mp = Path(td) / "test_freeze.json"
            freeze_to_disk(mp, allow_existing=False)
            with self.assertRaises(FileExistsError):
                freeze_to_disk(mp, allow_existing=False)
            # Clean verification succeeds
            rebuilt = verify_frozen_manifest(mp)
            self.assertEqual(rebuilt["n_pairs"], 48)
            # Tampering one file hash MUST cause scorer to refuse!
            tampered = json.loads(mp.read_text(encoding="utf-8"))
            tampered["code_sha256"]["track_b/arm_sim.py"] = "0" * 64
            mp.write_text(json.dumps(tampered), encoding="utf-8")
            with self.assertRaises(RuntimeError):
                verify_frozen_manifest(mp)


if __name__ == "__main__":
    unittest.main(verbosity=2)
