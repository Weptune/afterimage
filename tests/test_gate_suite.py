"""Simulation invariants, split boundaries and end-to-end forecast evaluation."""
import tempfile
from pathlib import Path
import unittest

import numpy as np

from afterimage_wm.audit_suite import independent_motion, known_physics, verify_data
from afterimage_wm.build_suite import Observations, generate, training_rows
from afterimage_wm.score_suite import evaluate, read_data, realized
from afterimage_wm.suite_tasks import KNOWN, NEW, TASKS, marker, reward
from afterimage_wm.suite_worlds import DT, SUB, STEPS, SOURCE, HELD, WORLDS, rollout, sample


class Physics(unittest.TestCase):
    def test_clone_and_delay(self):
        for world in WORLDS:
            b, s, a, _ = sample(np.random.default_rng(51), world)
            x, events = rollout(b, s, a[3])
            y, _ = rollout(b, s, a[7])
            z, contacts = rollout(b, s, a[3])
            np.testing.assert_array_equal(x, z)
            np.testing.assert_array_equal(events, contacts)
            np.testing.assert_array_equal(x[:int(s[3])], y[:int(s[3])])
            self.assertFalse(np.array_equal(x, y))

    def test_velocity_field(self):
        b, s, actions, _ = sample(np.random.default_rng(99), "field")
        for a in actions:
            path, _ = rollout(b, s, a)
            v = path[:, 0, 2:4]
            np.testing.assert_allclose(np.linalg.norm(v, axis=-1), np.linalg.norm(a), atol=1e-6)
            np.testing.assert_allclose(path[:, 0, :2]-b[0, :2],
                                       (v-a)[:, ::-1]*[1, -1]/s[12], atol=1e-6)

    def test_novel_constraints_are_active(self):
        for world in HELD:
            b, s, a, _ = sample(np.random.default_rng(382), world)
            actual = rollout(b, s, a[0])[0]
            control = known_physics(b, s, a[:1])[0]
            if world == "pegs":
                np.testing.assert_array_equal(control, actual)
            else:
                self.assertGreater(np.linalg.norm(control[-1, 0, :2]-actual[-1, 0, :2]), .01)

    def test_pin_and_projectile(self):
        b, s, a, _ = sample(np.random.default_rng(77), "swing")
        x, _ = rollout(b, s, a[11])
        np.testing.assert_allclose(np.linalg.norm(x[:, 0, :2]-s[6:8], axis=1), s[8], atol=.01)
        b, s, a, _ = sample(np.random.default_rng(44), "flight")
        s[1] = 1.
        b[1] = 0.
        x, _ = rollout(b, s, a[2])
        n = np.arange(1, STEPS+1)*SUB
        np.testing.assert_allclose(x[:, 0, 1], b[0, 1]+n*DT*a[2,1]+n*(n-1)*DT**2*s[0]/2, atol=1e-6)

    def test_marker_rotation_and_goal_semantics(self):
        b, s, actions, _ = sample(np.random.default_rng(42), "push")
        x = np.zeros((2, STEPS, len(b), 6))
        x[1, :, 0, 4] = np.pi/2
        np.testing.assert_allclose(marker(x, s)[1, 0], [-s[5], 0.], atol=1e-9)
        s[4:6] = 0
        x[1, -1, 0, 0] = .27
        q = np.zeros(5)
        self.assertGreater(*reward(x, s, actions[:2], q, "place"))
        self.assertLess(*reward(x, s, actions[:2], q, "depart"))
        x[1, :, 0, 0] = .27
        self.assertLess(*reward(x, s, np.zeros((2, 2)), q, "clearance"))
        with self.assertRaises(ValueError):
            reward(x, s, actions[:2], q, "unknown")


class SuiteBoundary(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        generate(cls.root, {"train": 2, "dev": 1, "probe": 2}, 987)
        for name in ("oracle", "control"):
            (cls.root/name).mkdir()

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_hashes_and_partitions(self):
        checks = verify_data(self.root)
        self.assertEqual(checks["layouts"], 38)
        self.assertEqual(set(f.name for f in (self.root/"train").iterdir()), set(SOURCE))
        self.assertFalse(set(SOURCE) & set(HELD))
        data = list(training_rows(self.root))
        self.assertEqual(len(data), 12)
        for obs, labels in data:
            self.assertEqual(labels["utility"].shape[0], len(KNOWN))
            self.assertFalse(np.any(labels["goals"][:, 4]))
            self.assertFalse(set(obs) & {"paths", "contacts", "goals", "utility", "world"})
        with self.assertRaises(ValueError):
            list(training_rows(self.root, ["pegs"]))
        self.assertTrue(set(KNOWN).isdisjoint(NEW))

    def test_occlusion_and_isolation(self):
        x = Observations(self.root/"probe"/"intercept")
        self.assertFalse(x[0]["visible"][0])
        self.assertTrue(x[0]["visible"][1])
        self.assertFalse(np.any(x[0]["current"][0]))
        row = x[0]
        row["bodies"][:] = 0
        self.assertTrue(np.any(x[0]["bodies"]))
        with self.assertRaises(ValueError):
            x.save(self.root/"bad.npz", np.zeros(4), [1])

    def test_paired_end_to_end(self):
        for world in WORLDS:
            obs, _, tasks, _, truth = read_data(self.root/"probe"/world)
            self.assertEqual(tasks, TASKS)
            free = np.stack([independent_motion(o["bodies"], o["scene"], o["actions"]) for o in obs])
            for key, paths in (("oracle", truth), ("control", free)):
                obs.save(self.root/key/(world+".npz"), np.stack([paths, paths]), [17, 19])
        result = evaluate(self.root, "probe", self.root/"oracle", self.root/"control")
        self.assertEqual(len(result["cells"]), 4)
        for k, row in result["cells"].items():
            self.assertAlmostEqual(row["regret"], 0)
            self.assertGreaterEqual(result["candidate_minus_baseline"][k]["gain"], 0)
        self.assertEqual(result["marker_error"]["field"]["mean_m"], 0)
        self.assertEqual(len(result["worlds"]["bank"]), 5)
        obs.save(self.root/"control"/"field.npz", np.stack([free, free]), [19, 17])
        with self.assertRaises(ValueError):
            evaluate(self.root, "probe", self.root/"oracle", self.root/"control")

    def test_permuted_menus(self):
        obs, _, _, u, _ = read_data(self.root/"probe"/"bank")
        actions = obs.data["actions"]
        rng = np.random.default_rng(748)
        perm = rng.permutation(25)
        for pred in (np.zeros_like(u), rng.random(u.shape)):
            np.testing.assert_array_equal(realized(u, pred, actions),
                                          realized(u[..., perm], pred[..., perm], actions[:, perm]))

    def test_test_only_build(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            generate(root, {"test": 1}, 1212)
            self.assertFalse((root/"train").exists())
            self.assertEqual(verify_data(root)["layouts"], 10)
            with self.assertRaises(FileExistsError):
                generate(root, {"train": 1})
