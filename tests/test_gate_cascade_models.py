"""Check exact-coordinate data boundaries, feedback and scoring."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from afterimage_wm.build_cascade import build
from afterimage_wm.cascade import GRID, TIMES, TRIPLES, simulate
from afterimage_wm.cascade_models import (KINDS, Predictor, coordinates, features, labels,
                                          predict, tensor)
from afterimage_wm.eval_cascade import paired


class ModelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        build(root, [("train3", 3, 2)])
        cls.folder = root/"train3"
        cls.xyz = coordinates(cls.folder)
        cls.x, cls.g = [tensor(a, "cpu") for a in features(*cls.xyz)]

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_splits_and_target_axes(self):
        xy, kicks, goals = self.xyz
        with self.assertRaises(ValueError):
            coordinates(self.folder, True)
        y, paths, contacts = labels(self.folder, xy)
        with np.load(self.folder/"truth.npz") as f:
            np.testing.assert_array_equal(y.swapaxes(-2, -1), f["success"])
        for i, j, k, a in ((0, 1, 0, 32), (1, 0, 1, 45)):
            r = simulate(xy[i, j], kicks[i, k], goals[i, 0, 0], [GRID[a]])
            idx = np.ravel_multi_index((i, j, k, a), y.shape[:-1])
            motion = paths[idx].reshape(15, 4, 2)*100
            np.testing.assert_allclose(motion[:, 1:], r["path"][0, 1:, 1:]-xy[i, j], atol=.0001)
            for n, time in enumerate(TIMES[3::3]):
                pairs = r["edges"][0][r["time"][0] <= time]
                expected = [(pairs == pair).all(-1).any() for pair in zip(*np.triu_indices(4, 1))]
                np.testing.assert_array_equal(contacts[idx, n], expected)

    def test_paired_initialization_and_feedback(self):
        torch.manual_seed(88)
        a = Predictor("parallel")
        b = Predictor("rollout")
        b.load_state_dict(a.state_dict())
        x, g = self.x[0, 0, 1], self.g[0, 0, 1]
        direct, states = a(x, g)
        off, zero = b(x, g, feedback=False)
        torch.testing.assert_close(direct, off)
        torch.testing.assert_close(states, zero)
        predicted, steps = b(x, g)
        torch.testing.assert_close(steps[:, 0], states[:, 0])
        self.assertGreater(float((predicted-direct).detach().abs().max()), 1e-6)
        predicted.sum().backward()
        self.assertGreater(float(b.state.weight.grad.abs().sum()), 0.)

    def test_one_goal_and_one_candidate_in_isolation(self):
        xy, kick, goals = self.xyz
        x, g = features(xy[1:2, 0:1], kick[1:2, 1:2], goals[1:2], GRID[12:13])
        for kind in KINDS:
            model = Predictor(kind)
            full = predict(model, self.x, self.g)
            logits = model(self.x[1, 0, 1], self.g[1, 0, 1, :, 1:])[0]
            value = logits[:, 0].sigmoid().detach().numpy()
            np.testing.assert_allclose(full[1, 0, 1, 1], value[TRIPLES].mean(-1), atol=1e-6)
            solo = model(tensor(x.reshape(1, 7), "cpu"), tensor(g.reshape(1, 2, 1)[:, 1:], "cpu"))[0]
            torch.testing.assert_close(logits[12, 0], solo[0, 0])

    def test_bootstrap_averages_seeds_within_family(self):
        table = np.zeros((5, 10, 2, 2, 2))
        table[0] = 1
        result = paired(table, np.zeros_like(table))
        np.testing.assert_allclose(result["ci95"], [.2, .2])
        self.assertEqual(result["positive_seeds"], 1)
        table[0] = 0
        table[0, 0, 0, 0, :] = [1-2/3, -1/3]
        self.assertEqual(paired(table, np.zeros_like(table))["positive_seeds"], 0)
