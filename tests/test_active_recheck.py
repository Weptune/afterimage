"""Invariants for the one-check and sequential evidence tasks."""
import unittest

import numpy as np
import torch

from scripts import active_recheck as ar
from scripts import recheck_learn as learn
from scripts.recheck_monitor import alarms
from scripts.recheck_hybrid import run_policy


class RecheckTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.y, _ = ar.library()
        with np.load(ar.OUT/"mixed.npz") as bank:
            cls.masks = bank["allowed"][0]

    def test_true_four_way_example(self):
        tables = np.array([64, 96, 1562, 1594])
        x = self.masks[tables]
        self.assertTrue((x == x[0]).all())
        plan = ar.choose(self.y, x)
        self.assertTrue((plan["count"] == 4).all())
        self.assertEqual(plan["splits"][0, :6].max(), 2)
        self.assertEqual(plan["splits"][0, 6], 2)
        q = plan["choice"]
        self.assertEqual(len(set(self.y[tables, q])), 4)
        np.testing.assert_array_equal(ar.revise(self.y, x, q, self.y[tables, q]), tables)
        self.assertFalse(ar.choose(self.y, x, price=.75)["buy"].any())

    def test_no_report_no_change(self):
        query = np.full(len(self.y), -1)
        np.testing.assert_array_equal(ar.revise(self.y, self.masks, query, query),
                                      ar.choose(self.y, self.masks)["prior"])
        with self.assertRaises(ValueError):
            ar.revise(self.y, self.masks, query+1, query)

    def test_incompatible_answer_refused(self):
        x = ar.BITS[self.y[:1, :6]]
        self.assertFalse(ar.choose(self.y, x)["buy"][0])
        self.assertEqual(ar.revise(self.y, x, np.array([0]), (self.y[:1, 0]+1)%4)[0], -1)

    def test_six_readout_swap_undetectable_under_uniform_tables(self):
        x = self.y[:, :6]
        swapped = np.array([1, 0, 2, 3])[x]
        np.testing.assert_array_equal(np.sort(swapped @ ar.POW), np.arange(ar.N))
        self.assertEqual(int((swapped == x).all(1).sum()), 64)

    def test_replay_learned_policy(self):
        net = learn.model()
        net.load_state_dict(torch.load(ar.OUT/"balanced-held-1.pt",
                                       weights_only=True, map_location="cpu"))
        q, p, _ = learn.evaluate(net.eval(), self.y, self.masks[None], np.arange(4))
        with np.load(ar.OUT/"balanced-learned.npz") as bank:
            np.testing.assert_array_equal(q, bank["balanced-held-1_actions"][:ar.N])
            np.testing.assert_array_equal(p, bank["balanced-held-1_pred"][:ar.N])

    def test_monitor_is_causal(self):
        x = np.random.default_rng(141).integers(4, size=(3, 128, 6))
        x[0, 10:] = 1
        x[1, 70:] = 2
        t, label, history = alarms(x)
        for k in (1, 40, 90):
            a, b, prefix = alarms(x[:, :k])
            np.testing.assert_array_equal(prefix, history[:, :k])
            np.testing.assert_array_equal(a, np.where(t < k, t, -1))
            np.testing.assert_array_equal(b, np.where(t < k, label, -1))

    def test_guard_uses_only_purchased_reports(self):
        # The first two checks establish a swap. The third can disprove it.
        x = np.tile([0, 1, 2, 3, 2, 3], (1, 32, 1))
        j = np.zeros((1, 32), dtype=int)
        def run(n, fixed):
            log = []
            def take(i, t, q):
                log.append((t, q))
                return int(x[i, t, q]) ^ int(t < fixed)
            r = run_policy(x[:, :n], j[:, :n], take, "periodic", self.y, "target")
            self.assertEqual(log, [(t, r["query"][0, t])
                                    for t in np.flatnonzero(r["query"][0] >= 0)])
            return log, r
        calls, restored = run(32, 18)
        self.assertEqual(calls, [(15, 0), (16, 1), (20, 0)])
        self.assertTrue((restored["phase"][0, 21:] == 5).all())
        self.assertEqual(restored["pred"][0, 20], ar.lookup(self.y)[x[0, 20] @ ar.POW])
        _, persistent = run(32, 33)
        _, prefix = run(20, 18)
        for key in prefix:
            np.testing.assert_array_equal(prefix[key], restored[key][:, :20])
            np.testing.assert_array_equal(prefix[key], persistent[key][:, :20])
        self.assertFalse((persistent["phase"] == 5).any())
