"""Tests for blind sequential decisions, counterfactual cloning and paired scoring."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from afterimage_wm.audit_intervention import audit
from afterimage_wm.build_intervention import Decisions, build
from afterimage_wm.cascade import simulate as uninterrupted
from afterimage_wm.check_intervention import replay
from afterimage_wm.intervention import (AIMS, CLOCK, COMBOS, ERRORS, NOVEL, PULSES,
                                         branch, layout, prefix, scores, simulate)
from afterimage_wm.score_intervention import choose, score


class InterventionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.xy, cls.goals = layout(np.random.default_rng(522))
        cls.data = simulate(cls.xy)

    def test_zero_pulse_reproduces_uninterrupted_motion(self):
        reference = uninterrupted(self.xy, 0, self.goals[0, 0],
                                  (AIMS[COMBOS[:, 0], None]+ERRORS).ravel())
        zero = len(PULSES)//2
        np.testing.assert_allclose(self.data["crossing"][..., zero].ravel(), reference["cross_y"])
        np.testing.assert_allclose(self.data["final"][:, :, zero].reshape(-1, 4, 2),
                                   reference["path"][:, -1], atol=1e-4)

    def test_clone_is_independent(self):
        p, v, *_ = prefix(self.xy, COMBOS)
        snapshot = p.copy(), v.copy()
        for i in (1, 30, 52):
            final, _, _, _, cross = branch(p, v, np.repeat(CLOCK[COMBOS[:, 1]], 3),
                                            self.goals[0, 0], PULSES[i:i+1])
            np.testing.assert_allclose(final, self.data["final"][:, :, i].reshape(-1, 4, 2))
            np.testing.assert_allclose(cross, self.data["crossing"][:, :, i].ravel())
        np.testing.assert_array_equal(snapshot[0], p)
        np.testing.assert_array_equal(snapshot[1], v)

    def test_independent_dynamics(self):
        for j, (a, t) in enumerate(COMBOS):
            for idx in (9, 34, 55):
                (pre, post), y = replay(self.xy, AIMS[a], CLOCK[t], PULSES[idx], self.goals[0, 0])
                np.testing.assert_allclose(pre[1], self.data["velocity"][j, 1], atol=1e-7)
                np.testing.assert_allclose(post[0], self.data["final"][j, 1, idx], atol=1e-7)
                np.testing.assert_allclose(y, self.data["crossing"][j, 1, idx])

    def test_mirror(self):
        other = simulate(self.xy*[1, -1], np.column_stack([3-COMBOS[:, 0], COMBOS[:, 1]]))
        np.testing.assert_allclose(other["crossing"][:, ::-1, ::-1], -self.data["crossing"])
        np.testing.assert_allclose(other["velocity"][:, ::-1]*[1, -1], self.data["velocity"])

    def test_marginals_and_graph_connectivity(self):
        for mask in (NOVEL, ~NOVEL):
            pairs = COMBOS[mask]
            for axis in (0, 1):
                np.testing.assert_array_equal(np.bincount(pairs[:, axis]), np.full(4, 2))
            connected = {0}
            for _ in range(8):
                for a, t in pairs:
                    if a in connected or t+4 in connected:
                        connected.update((a, t+4))
            self.assertEqual(len(connected), 8)

    def test_average_before_selecting(self):
        cross = np.full((1, 3, len(PULSES)), np.nan)
        cross[0, 0, 1] = 0
        cross[0, 1:, 7] = 0
        u, h = scores(cross, np.array([[0., 0.]]))
        self.assertEqual(choose(u).item(), 7)
        self.assertAlmostEqual(u.max(), 2/3)
        np.testing.assert_array_equal(u, h)
        self.assertEqual(PULSES[choose(np.zeros(len(PULSES)))], 0)

    def test_data_and_evaluator(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            build(root, train=2, dev=3)
            report = audit(root)
            self.assertEqual(report["unseen"]["decisions"], 48)
            test = Decisions(root/"dev")
            self.assertEqual(set(test[0]), {"xy", "goal", "launch", "clock", "errors", "pulses", "sigma"})
            self.assertEqual(len(Decisions(root/"train")), 32)
            with np.load(root/"dev"/"truth.npz") as f:
                oracle = f["utility"].reshape(1, len(test), -1)
            test.save(root/"best.npz", oracle)
            test.save(root/"blank.npz", np.zeros_like(oracle))
            result = score(root/"dev", root/"blank.npz", root/"best.npz")
            self.assertGreater(result["unseen"]["gain"], 0)
            self.assertEqual(result["familiar"]["results"]["rollout"][0]["regret"], 0)
            with self.assertRaises(ValueError):
                test.save(root/"bad.npz", oracle*np.nan)
            with self.assertRaises(ValueError):
                score(root/"train", root/"blank.npz", root/"best.npz")
