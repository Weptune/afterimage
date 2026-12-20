"""Verify readout isolation, state boundaries, and production replay."""
import json
import unittest

import numpy as np

from afterimage_wm.probe_puck_position import (gram, centered, registered, solve,
                                                 probe, N, OUT, digest, stage_summary)
from afterimage_wm.trace_puck_position import BASES, PILOT


class PositionTraceTest(unittest.TestCase):
    def test_ridge_matches_primal(self):
        rng = np.random.default_rng(16)
        x, y = rng.normal(size=(30, 8)), rng.normal(size=(20, 4))
        tr, te = np.arange(20), np.arange(20, 30)
        c = np.column_stack((np.ones(30), rng.normal(size=(30, 2))))
        reg = .3
        actual = solve(gram(x), tr, te, y, c, (reg,))[0]
        a = np.column_stack((x,c))
        penalty = np.diag([reg]*8+[0]*3)
        w = np.linalg.solve(a[tr].T@a[tr]+penalty,a[tr].T@y)
        np.testing.assert_allclose(actual, a[te]@w, atol=1e-10)

    def test_no_test_fold_leak(self):
        rng = np.random.default_rng(11)
        x = rng.normal(size=(N+8,6))
        side = np.ones((N+8,1))
        y = rng.normal(size=(N,4))
        r1, a = probe({"full":gram(x)},y,side)
        x[-4:] *= 5
        r2, b = probe({"full":gram(x)},y,side)
        self.assertEqual(a["kernel"], b["kernel"])
        self.assertEqual(a["ridge"], b["ridge"])
        np.testing.assert_allclose(r1[:-1],r2[:-1],atol=1e-8)
        self.assertFalse(np.allclose(r1[-1],r2[-1]))

    def test_location_and_alignment(self):
        x = np.repeat(np.arange(3)[:,None,None],196,1)
        y = registered(x,np.tile([-.33,0],(3,1)))
        np.testing.assert_allclose(y[:,:,0],np.tile(np.arange(3)[:,None],(1,9)))
        z = np.array([1,1,2,2]).reshape(4,1)
        self.assertEqual(stage_summary(z),{"geometry_rms":1,"push_rms":0})
        k = centered(gram(z),np.arange(4))
        self.assertAlmostEqual(k.diagonal().mean(),1)

    @unittest.skipUnless((OUT/"follow.json").exists(),"requires follow-up traces")
    def test_follow_up(self):
        from afterimage_wm.score_puck_head import paired
        first = json.loads((OUT/"results.json").read_text())
        later = json.loads((OUT/"follow.json").read_text())
        self.assertEqual(later["source"],digest(OUT/"follow/index.json"))
        methods = {**first["methods"],**later["methods"]}
        truth = []
        for i in range(64):
            name = f"{i:03d}.npz"
            with np.load(BASES["fresh"]/f"truth_{name}") as f:
                truth.append(f["hidden_xy"][:,1]*1000)
            with np.load(OUT/"fresh"/name) as a, np.load(OUT/"follow/fresh"/name) as b:
                np.testing.assert_array_equal(a["imagined_scores"][:,25],b["center_scores"])
                np.testing.assert_array_equal(b["penultimate"],b["all_penultimate"][:,25])
        self.assertEqual(later["paired"],paired(methods,np.array(truth)))
        for row in methods.values():
            s = row["fresh"]
            self.assertAlmostEqual(abs(np.array(s["predicted_y"])-truth).mean(),s["y_mae"])

    @unittest.skipUnless((OUT/"results.json").exists(),"requires completed probes")
    def test_archive_and_probes(self):
        r = json.loads((OUT/"results.json").read_text())
        index = json.loads((OUT/"index.json").read_text())
        self.assertEqual(digest(OUT/"index.json"),r["source"])
        self.assertEqual(digest(PILOT/"epoch_20.pt"),index["checkpoint"])
        for name,base in BASES.items():
            self.assertEqual(index["sets"][name]["manifest"],digest(base/"manifest.json"))
        self.assertEqual(r["stages"]["dino"]["push_rms"],0)
        self.assertEqual(r["stages"]["occluded"]["geometry_rms"],0)
        self.assertEqual(r["stages"]["occluded"]["push_rms"],0)
        m = r["methods"]
        self.assertEqual(m["calibrated"]["fresh"]["exits"],647)
        self.assertEqual(r["imagined_scores_native"]["dev"]["exits"],71)
        with np.load(OUT/"fresh/000.npz") as f:
            for mode in ("imagined","observed"):
                np.testing.assert_array_equal(f[mode+"_slots_hidden"],f[mode+"_slots_cut"])
                np.testing.assert_allclose(f[mode+"_grid_cut"]-f[mode+"_reference"],
                                           f[mode+"_delta"],atol=1e-6)
        for key in ("dino","imagined_projection","imagined_slots_initial"):
            y = np.asarray(m[key]["fresh"]["predicted_y"])
            np.testing.assert_allclose(y[:,::2], y[:,1::2],atol=1e-6)
