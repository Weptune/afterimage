"""Experiment C: no lookahead, persistent geometry, matched shots and checkpoint integrity."""
import json
import unittest

import numpy as np
import torch

from afterimage_wm.early_geometry import OUT, SEEDS, BranchGeometry, arrays, tensors
from afterimage_wm.score_early_geometry import load_models, predictions
from afterimage_wm.score_gate_b15 import AIM, TRIPLETS, bootstrap, digest


class EarlyGeometryTest(unittest.TestCase):
    def test_step_order_and_hold(self):
        torch.manual_seed(3)
        x = torch.randn(8,5)
        s = torch.randn(8,6,2)
        t = torch.randn(8,6,2)
        for active in (True,False):
            m = BranchGeometry(active).eval()
            m.calibrate(x,s,t)
            ans = m.through_delay(x,s,18)
            torch.testing.assert_close(ans[:,0],x[:,:2])
            torch.testing.assert_close(ans[:,6:],ans[:,5:6].expand(-1,12,-1))
            other = s.clone()
            other[:,4:] += 2
            new = m.through_delay(x,other,18)
            torch.testing.assert_close(ans[:,:4],new[:,:4])
            self.assertEqual(torch.equal(ans[:,5],new[:,5]),not active)
            single = m.through_delay(x[:1],s[:1],18)
            torch.testing.assert_close(ans[:1],single)
            altered = x.clone()
            altered[:,3:] += 1
            torch.testing.assert_close(ans[:,0],m(altered,s)[:,0])

    @unittest.skipUnless((OUT/"summary.json").exists(),"requires completed C evaluation")
    def test_saved_forecasts(self):
        models = load_models(OUT/"models")
        info = json.loads((OUT/"summary.json").read_text())
        self.assertEqual(info["locked"],digest(OUT/"models/locked.json"))
        self.assertEqual(info["features"],digest(OUT/"features.json"))
        for split in ("previous","test"):
            d = arrays(OUT,split)
            x,s = tensors(d)
            np.testing.assert_array_equal(x[::2,:2],x[1::2,:2])
            self.assertTrue(torch.equal(x[::4,2:],x[2::4,2:]))
            rows,traj = predictions(OUT,d,models)
            with np.load(OUT/f"{split}_predictions.npz") as f:
                for k,v in rows.items():
                    np.testing.assert_allclose(f[k],v,atol=1e-4)
                for k,v in traj.items():
                    np.testing.assert_allclose(f[k+"_trajectory"],v,atol=1e-4)
            for key in models:
                np.testing.assert_allclose(rows[key],np.mean([rows[f"{key}_{seed}"] for seed in SEEDS],0),
                                           atol=1e-4)

    @unittest.skipUnless((OUT/"summary.json").exists(),"requires completed C evaluation")
    def test_independent_scoring(self):
        t = json.loads((OUT/"summary.json").read_text())["test"]
        truth = []
        for i in range(128):
            with np.load(OUT/"test"/f"labels_{i:03d}.npz") as f:
                truth.append(f["exits"][:,TRIPLETS])
                np.testing.assert_allclose(t["true_xy"][i],f["trajectory"][:,-1])
        truth = np.stack(truth)
        self.assertEqual(t["oracle"],int(truth.sum(-1).max(-1).sum()))
        for k,m in t["methods"].items():
            idx = np.searchsorted(AIM,m["aim_mm"])
            exits = truth[np.arange(128)[:,None],np.arange(4),idx].sum(-1)
            np.testing.assert_array_equal(exits,m["selected_exits"])
            self.assertEqual(int(exits.sum()),m["exits"])
            if k in t["paired"]:
                diff = np.asarray(t["methods"]["hybrid"]["selected_exits"])-exits
                self.assertEqual(t["paired"][k]["success_ci"],bootstrap(diff/3))
