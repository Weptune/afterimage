"""Exact checks for the active-inspection and noisy-parity problems."""
import unittest
from collections import Counter
from fractions import Fraction as F

import numpy as np

from afterimage import fourdoor as fd
from afterimage.fourdoor_active import (COMMIT, PAIRINGS, ROUTES, WHEELS, arrangement, build, pairing, role,
                                        sample_case, two_history_table, values)
from afterimage.fourdoor_noisy import POLICIES, conflict, joint_table, policy_accuracy, posterior_h1, purchase_values


class Active(unittest.TestCase):
    def test_worked_example_values(self):
        self.assertEqual(two_history_table(), dict(immediate=F(1, 4), less_informative=F(2, 5), best_fixed=F(13, 20),
                                                   adaptive=F(9, 10)))

    def test_every_bay_is_uniform_in_every_route(self):
        for r in ROUTES:
            rows = [arrangement(r, w) for w in WHEELS]
            self.assertEqual(len(set(rows)), 8)
            for b in range(4):
                self.assertEqual(Counter(x[b] for x in rows), Counter({i: 2 for i in range(4)}))

    def test_values_by_role(self):
        for r in ROUTES:
            for f in range(4):
                for b in range(4):
                    if b == f:
                        continue
                    v = values(r, f, (b, b))[0]
                    self.assertEqual(v, F(9, 10) if role(r, f, b) == "opposite" else F(2, 5))

    def test_balanced_family(self):
        rng = np.random.default_rng(3)
        cases = [sample_case(rng, swaps=1) for _ in range(4000)]
        # The correct button is balanced given any single local cue.
        best = Counter((c.fault, c.best()[0]) for c in cases)
        for f in range(4):
            self.assertAlmostEqual(best[(f, 0)] / (best[(f, 0)] + best[(f, 1)]), 0.5, delta=0.06)
        side = Counter((c.offer[0], c.best()[0]) for c in cases)
        for b in range(4):
            n = side[(b, 0)] + side[(b, 1)]
            self.assertAlmostEqual(side[(b, 0)] / n, 0.5, delta=0.08)
        self.assertEqual(sorted(sum(pairing(r) == p for r in ROUTES) for p in PAIRINGS), [8, 8, 8])

    def test_rendered_episode_and_branches(self):
        rng = np.random.default_rng(1)
        c = sample_case(rng, swaps=1)
        lay = fd.Layout.from_seed(2)
        e0, e1 = build(lay, c, 0, c.repair_bay), build(lay, c, 1, c.repair_bay)
        tl = e0["timeline"]
        self.assertTrue(np.array_equal(e0["inputs"][:tl.photo], e1["inputs"][:tl.photo]))     # no advance glimpse
        self.assertTrue(np.any(e0["inputs"][tl.photo] != e1["inputs"][tl.photo]))
        self.assertTrue(e0["success"])


class Noisy(unittest.TestCase):
    def test_conflict_posteriors(self):
        self.assertEqual(posterior_h1([(1, F(3, 5)), (0, F(3, 4))]), F(1, 3))
        self.assertEqual(posterior_h1([(1, F(9, 10)), (0, F(3, 4))]), F(3, 4))

    def test_policy_accuracies(self):
        self.assertEqual(sum(r["p"] for r in joint_table()), 1)
        self.assertEqual(policy_accuracy(POLICIES["full_posterior"]), F(33, 40))
        self.assertEqual(policy_accuracy(POLICIES["full_posterior"], subset=conflict), F(7, 10))
        self.assertEqual(policy_accuracy(POLICIES["sign_only_follow_cue1"], subset=conflict), F(1, 2))

    def test_purchase(self):
        per, pol = purchase_values()
        self.assertEqual((per["amber"]["buy"], per["green"]["buy"]), (F(1, 5), F(1, 2)))
        self.assertEqual(pol, dict(calibrated=F(3, 8), always_buy=F(7, 20), never_buy=F(1, 4)))


if __name__ == "__main__":
    unittest.main()


class OneBit(unittest.TestCase):
    def test_best_one_bit_memory(self):
        from afterimage.fourdoor_noisy import best_one_bit_memory
        acc, conflict, _ = best_one_bit_memory()
        self.assertEqual((acc, conflict), (F(63, 80), F(3, 5)))
