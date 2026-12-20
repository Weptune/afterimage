"""Experiment B checks for labels, gradients, scoring and frozen comparisons."""
import json
import unittest

import numpy as np
import torch

from afterimage_wm.train_rollout_positions import (OUT, BACKBONE, A, batches, coords,
                                                  crop, digest, objective)
from afterimage_wm.position_head import patches
from afterimage_wm.score_gate_b15 import TRIPLETS, AIM, bootstrap


class RolloutPositionTest(unittest.TestCase):
    def test_gradient_path(self):
        pred = torch.ones(4,16,2,requires_grad=True)
        for arm in ("trajectory","endpoint"):
            pred.grad = None
            objective(pred,torch.zeros_like(pred),arm).backward()
            active = pred.grad.abs().sum((0,2))>0
            self.assertTrue(active[-1])
            self.assertEqual(int(active.sum()),16 if arm=="trajectory" else 1)

    def test_readout_registration(self):
        rng = np.random.default_rng(42)
        z = rng.normal(size=(4,196,384)).astype(np.float32)
        h = rng.uniform([-.37,-.06],[-.29,.06],size=(4,2)).astype(np.float32)
        tensor = torch.tensor(z,requires_grad=True)
        res = crop(tensor,torch.tensor(h))
        np.testing.assert_allclose(res.detach().numpy(),patches(z,h).numpy(),atol=1e-5)
        res.sum().backward()
        self.assertTrue(tensor.grad.abs().sum()>0)

    def test_schedule(self):
        rows = [(None,None,np.zeros((4,t,2))) for t in (10,12,14,16) for i in range(16)]
        for ep in range(5):
            order = batches(rows,ep)
            self.assertEqual(sorted(sum(order,[])),list(range(64)))
            self.assertEqual(order,batches(rows,ep))
            for a,b in order:
                self.assertEqual(rows[a][2].shape,rows[b][2].shape)

    def test_stop_units(self):
        beta = torch.arange(48.).view(4,6,2)
        unit = torch.arange(12.).view(6,2)
        a = torch.ones(1,3)
        base,s = coords(a,beta,unit,18)
        torch.testing.assert_close(base[:,5:],beta[:,5].sum(0).expand(1,13,2))
        torch.testing.assert_close(s[5:],unit[5].expand(13,2))

    @unittest.skipUnless((OUT/"summary.json").exists(),"requires Experiment B")
    def test_locked_results(self):
        result = json.loads((OUT/"summary.json").read_text())
        run = json.loads((OUT/"fit/training.json").read_text())
        self.assertEqual(digest(BACKBONE),run["pilot"])
        self.assertEqual(run["head_lock"],digest(A/"heads/locked.json"))
        for key,row in run["history"].items():
            self.assertEqual(digest(OUT/f"fit/{key}.pt"),row["sha"])
        for name,base in (("previous",A),("holdout",OUT)):
            s = result[name]
            y = np.array(s["true_xy"])[...,1]
            with np.load(base/"holdout/val/planning_check.npz") as f:
                u = f["truth"][...,1][...,TRIPLETS]
            m = s["methods"]
            for key,row in m.items():
                idx = np.searchsorted(AIM,row["aim_mm"])
                exits = u[np.arange(64)[:,None],np.arange(4),idx]
                self.assertEqual(int(exits.sum()),row["exits"])
                err = abs(np.array(row["predicted_y"])-y)
                self.assertAlmostEqual(row["y_mae"],err.mean())
                if key in s["stages"]:
                    self.assertAlmostEqual(row["y_mae"],s["stages"][key]["cut"]["y"])
                diff = np.array(m["trajectory"]["selected_exits"])-np.array(row["selected_exits"])
                self.assertEqual(s["paired"][key]["success_ci"],bootstrap(diff/3))
