"""No fitting or optimizer. Verify conditioning, physics controls and utility alignment."""
import unittest

import numpy as np

from afterimage_wm.build_demo import make
from afterimage_wm.demo_memory import correct, replay_only, retrieve, weights
from afterimage_wm.score_demo import value
from afterimage_wm.suite_tasks import TASKS, utilities
from afterimage_wm.suite_worlds import HELD


class DemoMemoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(11)
        cls.rows = {w: make(rng,w) for w in HELD}

    def test_boundaries(self):
        for d, clips, truth in self.rows.values():
            self.assertEqual(set(d), {"bodies","actions","scene","demo_bodies","demo_actions"})
            self.assertFalse(d["scene"][6:].any())
            self.assertGreater(np.linalg.norm(d["bodies"][0,:2]-d["demo_bodies"][0,:2]), .04)
            self.assertGreater(np.linalg.norm(d["actions"][:,None]-d["demo_actions"],axis=-1).min(),1e-6)
            self.assertEqual(clips["observed"].shape, (3,20,2))
            np.testing.assert_array_equal(truth["wrong_bodies"][0],d["demo_bodies"][0])
            self.assertTrue(np.isfinite(clips["mismatch"]).all())

    def test_both_pendulums_have_valid_starts(self):
        d, _, truth = self.rows["swing"]
        for s in (truth["scene"],truth["wrong_scene"]):
            for body in (d["bodies"], d["demo_bodies"]):
                self.assertAlmostEqual(np.linalg.norm(body[0,:2]-s[6:8]),s[8])

    def test_affine_transfer_and_degenerate_actions(self):
        for d, _, _ in self.rows.values():
            a, x = d["actions"][None], d["demo_actions"][None]
            w = weights(a,x)
            np.testing.assert_allclose(w.sum(-1),1)
            np.testing.assert_allclose(w@x,a,atol=1e-7)
            np.testing.assert_allclose(weights(x,x)[0],np.eye(3),atol=1e-7)
            with self.assertRaises(ValueError):
                weights(a,x*0)

    def test_counterfactual_isolation(self):
        d, clips, _ = self.rows["tether"]
        a, x = d["actions"][None], d["demo_actions"][None]
        y = clips["observed"][None]
        blank = np.zeros((1,25,20,2))
        np.testing.assert_array_equal(correct(blank,a,x,y,y),blank)
        full = correct(blank,a,x,y,y*0)
        order = [2,0,1]
        shuffled = correct(blank,a,x[:,order],y[:,order],y[:,order]*0)
        np.testing.assert_allclose(full,shuffled,atol=1e-7)
        np.testing.assert_allclose(full[:,7:8],retrieve(a[:,7:8],x,y))
        one = retrieve(a,x[:,:1],y[:,:1])
        np.testing.assert_array_equal(one[:,24],y[:,0])

    def test_exact_field_control(self):
        d, clips, truth = self.rows["field"]
        pred = replay_only(d["bodies"][None,0,:2],d["actions"][None],
                           d["demo_bodies"][None,0,:2],d["demo_actions"][None],clips["observed"][None])
        np.testing.assert_allclose(pred[0],truth["target"],atol=5e-7)

    def test_reward_consistency(self):
        d, _, truth = self.rows["pegs"]
        a, g, s = d["actions"][None], truth["goals"][None], d["scene"][None]
        p = truth["target"][None,None]
        paths = np.zeros((1,25,20,1,6),np.float32)
        paths[...,0,:2] = p[0]
        np.testing.assert_allclose(value(p,g,a)[0],utilities(paths,s,a,g,TASKS),atol=1e-6)
