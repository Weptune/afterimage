"""Unit tests for the Delayed-Question Ladder (NumPy-only, runs without PyTorch)."""
from __future__ import annotations

import itertools
import json
import math
from pathlib import Path
import unittest
import numpy as np

from scripts.check_delayed_question_ladder import verify_all

EV = Path("docs/evidence/delayed-question-ladder")


class TestDelayedQuestionLadder(unittest.TestCase):
    def test_permutation_family_balance(self):
        res = json.loads((EV / "ladder_results.json").read_text(encoding="utf-8"))
        r2 = res["rung2_exact_opaque_map"]
        perms = r2["heldout_perms"]
        self.assertEqual(len(perms), 8)
        # All 8 must be valid permutations of {0,1,2,3}
        for p in perms:
            self.assertEqual(sorted(p), [0, 1, 2, 3])
        # Flash (role 3) appears exactly twice in every button position 0..3
        flash_pos = [p.index(3) for p in perms]
        self.assertEqual(sorted(flash_pos), [0, 0, 1, 1, 2, 2, 3, 3])
        # Cand0 (0) before Cand1 (1) appears 4 times, Cand1 before Cand0 appears 4 times
        c0_before_c1 = sum(1 for p in perms if p.index(0) < p.index(1))
        self.assertEqual(c0_before_c1, 4)

    def test_split_audit_and_literal_stale_parity(self):
        split = json.loads((EV / "split_audit.json").read_text(encoding="utf-8"))
        self.assertEqual(split["train_cal_board_overlap"], 0)
        self.assertEqual(split["train_test_board_overlap"], 0)
        self.assertEqual(split["cal_test_board_overlap"], 0)
        self.assertEqual(split["sign_patch_overlap"], 0)
        self.assertEqual(split["literal_stale_exact_eq_rate"], 0.0)
        self.assertLess(abs(split["live_unchanged_l1_mean"] - split["stale_replayed_l1_mean"]), 0.5)

    def test_rung0_m2_reproduction_and_dominance(self):
        res = json.loads((EV / "ladder_results.json").read_text(encoding="utf-8"))
        r0 = res["rung0_clean_exact"]
        for B in ("2", "3"):
            self.assertLess(r0["m2_exact_repro"][B]["max_abs_diff"], 1e-10)
            eq = r0["clean_4role_exact"][B]["equal_price"]
            self.assertGreater(eq["adaptive"]["delayed_norm"], eq["best_fixed"]["delayed_norm"])
            self.assertGreater(eq["adaptive"]["delayed_norm"], eq["history_blind"]["delayed_norm"])
            self.assertAlmostEqual(eq["adaptive"]["q2_net"], eq["adaptive"]["q2_raw"] - eq["adaptive"]["fee"], places=10)

    def test_rung2_unidentifiable_stale_faulty_room_cal(self):
        res = json.loads((EV / "ladder_results.json").read_text(encoding="utf-8"))
        fr = res["rung2_exact_opaque_map"]["equal_price_regimes"]["faulty_room_cal_c4"]["2"]
        stale = fr["adaptive_by_hw"]["stale"]
        # Under stale camera, every button emits 0 -> near-uniform over 24 perms (H ≈ log(24) = 3.1781;
        # tiny 0.0003 nat dip from residual 0.05^k stalled-motor mass on repeated buttons)
        self.assertAlmostEqual(stale["map_ent"], math.log(24.0), delta=1e-3)
        self.assertAlmostEqual(stale["q2_defer"], 1.0, places=10)
        self.assertGreater(stale["q3_acc"], 0.99)

    def test_rung4_literal_stale_camera_audit(self):
        res = json.loads((EV / "ladder_results.json").read_text(encoding="utf-8"))
        r4 = res["rung4_literal_stale_audit"]
        self.assertGreater(r4["distinct_bays_faceB_pixel_diff"], 0)
        self.assertAlmostEqual(r4["distinct_bays_literal_stale_step1_ig_nats"], -0.75 * math.log(0.75) - 0.25 * math.log(0.25), places=6)
        self.assertEqual(r4["identical_base_bays_faceB_pixel_diff"], 0)
        self.assertEqual(r4["identical_base_bays_step1_ig_nats"], 0.0)
        self.assertEqual(r4["action_inferred_context_mismatches"], 0)

    def test_archived_checker_passes_without_torch(self):
        verify_all()


if __name__ == "__main__":
    unittest.main()
