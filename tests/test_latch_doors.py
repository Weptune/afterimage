import itertools
import unittest

import numpy as np

from afterimage.latch_doors import (CASES, Case, LENGTH, TIMINGS, build, cart_path, enumerate_assignments,
                                    joint_status, layout_range, libraries, outcome_candidates, schedule)


class LatchLogicTests(unittest.TestCase):
    def test_four_case_table(self):
        table = {(f, l): "AB"[Case(f, l, 0, 0).jammed] for f in range(2) for l in range(2)}
        self.assertEqual(table, {(0, 0): "A", (0, 1): "B", (1, 0): "B", (1, 1): "A"})

    def test_each_clue_alone_is_at_its_balanced_ceiling(self):
        # Safe identity and safe bay are 50/50 given any single symbolic input.
        for attr in ("fault_bay", "left_at_fault", "swap", "lamp"):
            for value in range(2):
                sub = [c for c in CASES if getattr(c, attr) == value]
                self.assertEqual(np.mean([c.safe for c in sub]), 0.5, attr)
                self.assertEqual(np.mean([c.safe_bay for c in sub]), 0.5, attr)
        # The final arrangement alone (who is on the left now) says nothing either.
        for arrangement in range(2):
            sub = [c for c in CASES if c.occupant(0, True) == arrangement]
            self.assertEqual(np.mean([c.safe_bay for c in sub]), 0.5)
        # Fault side and clue together determine the jammed door; adding the arrangement fixes the bay.
        for f, l in itertools.product(range(2), repeat=2):
            self.assertEqual(len({c.jammed for c in CASES if c.fault_bay == f and c.left_at_fault == l}), 1)

    def test_exact_beliefs(self):
        self.assertEqual(joint_status(), (0.0, 0.5, 0.5, 0.0))
        self.assertEqual(joint_status(fault_bay=0), (0.0, 0.5, 0.5, 0.0))
        self.assertEqual(joint_status(left_at_fault=1), (0.0, 0.5, 0.5, 0.0))
        self.assertEqual(joint_status(0, 0), (0.0, 1.0, 0.0, 0.0))
        self.assertEqual(enumerate_assignments(1, 0), {"A": 0.0, "B": 1.0})

    def test_schedules_fit_and_share_actions(self):
        _, library = libraries()
        for timing in TIMINGS:
            layout = layout_range(7_100_000, 1, library)[0].__class__.from_seed(1, library, timing=timing)
            for q in ("send_left", "send_right", "lamp"):
                actions, seen = schedule(layout, q)
                self.assertEqual(len(actions), LENGTH)
                self.assertTrue(seen[layout.clue] and seen[layout.reveal] and not seen[layout.outcome])
                self.assertFalse(seen[layout.dark_start] or seen[layout.lamp_query])


class LatchRenderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, library = libraries()
        cls.layout = layout_range(7_100_000, 3, library)[2]

    def test_fork_and_complement_pixels(self):
        L = self.layout
        for fault, arrangement in itertools.product(range(2), repeat=2):
            a, b = (build(L, Case(fault, left, left ^ arrangement, 1), "send_left") for left in range(2))
            self.assertTrue(np.array_equal(a.inputs[:L.clue], b.inputs[:L.clue]))
            self.assertFalse(np.array_equal(a.inputs[L.clue], b.inputs[L.clue]))
            self.assertTrue(np.array_equal(a.inputs[L.reveal], b.inputs[L.reveal]))
            self.assertNotEqual(a.case.safe_bay, b.case.safe_bay)
        x, y = (build(L, Case(f, 0, 1, 0), "send_left") for f in range(2))
        diff = np.any(x.inputs != y.inputs, axis=(1, 2, 3))
        self.assertEqual(set(np.where(diff)[0]), {L.event, L.event + 1})
        self.assertNotEqual(x.case.safe_bay, y.case.safe_bay)

    def test_outcomes_and_routes_match_truth(self):
        L = self.layout
        for case in CASES:
            for bay, q in enumerate(("send_left", "send_right")):
                e = build(L, case, q)
                jammed = case.occupant(bay, True) == case.jammed
                self.assertTrue(np.array_equal(e.targets[L.outcome], outcome_candidates(e)[int(jammed)]))
                self.assertEqual(cart_path(L, case, bay)["completed"], not jammed)

    def test_lamp_is_unchanged_by_the_clue(self):
        L = self.layout
        a, b = build(L, Case(0, 0, 0, 1), "lamp"), build(L, Case(0, 1, 1, 1), "lamp")
        self.assertTrue(np.array_equal(a.targets[L.lamp_query], b.targets[L.lamp_query]))
        c = build(L, Case(0, 0, 0, 0), "lamp")
        self.assertFalse(np.array_equal(a.targets[L.lamp_query], c.targets[L.lamp_query]))


if __name__ == "__main__":
    unittest.main()
