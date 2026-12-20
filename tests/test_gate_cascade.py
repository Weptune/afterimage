"""Physics, information boundaries and grouped policy scoring. No model imports."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from afterimage_wm.audit_cascade import audit
from afterimage_wm.build_cascade import build, generate, render
from afterimage_wm.cascade import (AIMS, CUE_X, D, GRID, HALF, K, SAMPLES, SPEED,
                                   TRIPLES, family, outcomes, setup, simulate)
from afterimage_wm.data_cascade import CascadeInputs
from afterimage_wm.score_cascade import choose, compare, evaluate, read_forecast, score_files


class CascadePhysics(unittest.TestCase):
    def test_central_elastic_transfer(self):
        x = np.array([-130., -40., 55., 150.])
        p = np.column_stack([x, np.zeros(4)])
        r = simulate(p, 0, 225, [0, 53])
        np.testing.assert_array_equal(r["edges"][0, :4], [[0, 1], [1, 2], [2, 3], [3, 4]])
        times = (x-CUE_X-D*np.arange(1, 5))/SPEED
        np.testing.assert_allclose(r["time"][0, :4], -np.log(1-K*times)/K)
        np.testing.assert_allclose(r["path"][0, -1, :-1, 0], x-D)
        self.assertAlmostEqual(r["path"][0, -1, -1, 0], CUE_X+SPEED*SAMPLES[-1]+4*D)
        self.assertEqual(r["cross_y"][0], 0)
        self.assertTrue(np.isnan(r["cross_y"][1]))
        self.assertTrue(np.isnan(r["time"][1]).all())

    def test_oblique_analytic_and_cutoff(self):
        # Static target departs along the line of centers at first contact.
        r = simulate([[-130, 0]], 0, -55, [-26, 26, D])
        np.testing.assert_allclose(r["cross_y"][:2], [75/np.sqrt(3), -75/np.sqrt(3)])
        self.assertTrue(np.isnan(r["cross_y"][2]))
        self.assertTrue(np.isnan(simulate([[-130, 0]], 0, 400, [0])["cross_y"][0]))
        with self.assertRaises(ValueError):
            simulate([[-130, 0], [-129, 0]], 0, 0)

    def test_replay_is_independent_and_mirror_symmetric(self):
        for depth in range(1, 5):
            xy, kicks, goals = family(np.random.default_rng(depth), depth)
            p, k, x = xy[0], kicks[0], goals[0, 0]
            a = simulate(p, k, x)
            b = simulate(p*[1, -1], -k, x, -GRID)
            np.testing.assert_allclose(a["path"], b["path"]*[1, -1])
            np.testing.assert_allclose(a["cross_y"], -b["cross_y"])
            for j in (2, 33, 42):
                solo = simulate(p, k, x, [GRID[j]])
                for key in a:
                    np.testing.assert_allclose(a[key][j], solo[key][0])

    def test_goal_labels(self):
        labels = outcomes(np.array([np.nan, -HALF, 0, HALF, HALF+1]), np.array([[0, 0]]))
        np.testing.assert_array_equal(labels, [[False, True, True, True, False]])


class CascadeDesign(unittest.TestCase):
    def test_pairs_and_occlusion(self):
        for depth in (1, 2, 3, 4):
            row = generate(np.random.default_rng(depth+1), depth)
            xy, obs = row["geometry"]["xy"], row["public"]
            self.assertNotIn("path", obs)
            self.assertNotIn("xy", obs)
            self.assertGreater(abs(np.diff(obs["goal"][:, 1]).item()), 2*HALF)
            self.assertFalse(np.array_equal(*obs["rgb"]))
            if depth >= 3:
                np.testing.assert_array_equal(xy[0, [0, -1]], xy[1, [0, -1]])
            for p in xy:
                for k in obs["kick"]:
                    q, _ = setup(p, k)
                    np.testing.assert_array_equal(render(q, True), obs["covered"])
                    self.assertFalse(np.array_equal(render(q), render(p)))
            self.assertTrue((np.diff(xy[0, :, 0]) < 95).any() or depth != 3)

    def test_archives_and_split(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            build(root, [("train3", 3, 2), ("transfer3", 3, 2)])
            for name in ("train3", "transfer3"):
                with np.load(root/name/"geometry.npz") as geo:
                    long = np.all(np.diff(geo["xy"][..., 0], axis=-1) >= 95, axis=-1)
                    self.assertTrue((long == (name == "transfer3")).all())
                self.assertEqual(audit(root/name)["shots"], 8*len(GRID))
            with self.assertRaises(FileExistsError):
                build(root)
            np.savez(root/"forecast.npz", public_sha256="wrong", utility=np.ones(3))
            with self.assertRaises(ValueError):
                read_forecast(root/"forecast.npz", "correct")

    def test_robust_scoring(self):
        y = np.zeros((3, 2, 2, 2, len(GRID)), bool)
        y[:, 0, ..., :3] = True
        y[:, 1, ..., -3:] = True
        oracle = y[..., TRIPLES].mean(-1)
        self.assertEqual(AIMS[choose(np.ones(len(AIMS)))], 0)
        r = compare(y, np.zeros_like(oracle), oracle)
        self.assertEqual(r["gain"], 1)
        self.assertEqual(r["ci95"], [1, 1])
        self.assertEqual(r["rollout"]["pairs"]["geometry"]["both_optimal"], 12)
        self.assertEqual(r["direct"]["pairs"]["goal"]["disjoint_solvable"], 0)
        for scores in (oracle[..., :-1], oracle+1, oracle*np.nan):
            with self.assertRaises(ValueError):
                evaluate(y, scores)
        self.assertIsNone(evaluate(y & False, oracle)[0]["solvable_success"])

    def test_input_modes_and_file_scoring(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            build(root, [("dev3", 3, 2)])
            folder = root/"dev3"
            hidden = CascadeInputs(folder)
            current = CascadeInputs(folder, "last_only")
            self.assertEqual(len(hidden), 16)
            for key in current[0]:
                np.testing.assert_array_equal(current[0][key], current[4][key])
            self.assertFalse(np.array_equal(hidden[0]["initial"], hidden[4]["initial"]))
            self.assertNotIn("xy", hidden[0])
            self.assertNotIn("initial", current[0])
            self.assertIn("xy", CascadeInputs(folder, "geometry")[0])
            show = CascadeInputs(folder, "visible")
            self.assertFalse(np.array_equal(show[0]["current"], show[2]["current"]))
            a, b = root/"a.npz", root/"b.npz"
            values = np.zeros((len(hidden), len(AIMS)))
            hidden.save(a, values)
            show.save(b, values)
            with self.assertRaises(ValueError):
                score_files(folder, a, b)
            hidden.save(b, values)
            self.assertEqual(score_files(folder, a, b)["gain"], 0)


if __name__ == "__main__":
    unittest.main()
