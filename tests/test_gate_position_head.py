"""Frozen-head checks, including independence of other situations and saved weights."""
import json
import unittest

import numpy as np
import torch

from afterimage_wm.fit_position_head import BACKBONE, OUT, SOURCES, digest
from afterimage_wm.position_head import (PositionHead, load_heads, patches, commands, recommend,
                                         predict, imagined_prefix, SEEDS)
from afterimage_wm.score_gate_b15 import AIM, TRIPLETS, bootstrap
from afterimage_wm.puck_position import aim_indices


class HeadTest(unittest.TestCase):
    def test_commands_are_relative(self):
        h = np.array([[.01,.02]])
        p = np.array([[[.1,.05],[.03,.04],[.01,.02]]])
        np.testing.assert_allclose(commands(h,p), [[30,20,20]])
        np.testing.assert_array_equal(commands(h,p),commands(h+1,p+1))

    def test_inference_independent(self):
        rng = np.random.default_rng(12)
        z = rng.normal(size=(3,196,384))
        ref = rng.normal(size=z.shape)
        h = np.tile([-.33,0.],(3,1))
        a = np.tile([[[-.2,.011],[-.14,.001]]],(3,1,1))
        for kind in ("shared","wide"):
            model = PositionHead(kind).eval()
            model.unit.fill_(1)
            model.scale.fill_(1)
            pred,aim = recommend([model],z,ref,h,a)
            solo,choice = recommend([model],z[:1],ref[:1],h[:1],a[:1])
            np.testing.assert_allclose(solo,pred[:1],atol=1e-5)
            np.testing.assert_array_equal(choice,aim[:1])
        with self.assertRaises(ValueError):
            imagined_prefix(model,z,h,a)

    @unittest.skipUnless((OUT/"summary.json").exists(),"requires scored run")
    def test_holdout_scores(self):
        result = json.loads((OUT/"summary.json").read_text())
        spec = json.loads((OUT/"heads/locked.json").read_text())
        self.assertEqual(spec["checkpoint"],digest(BACKBONE))
        self.assertEqual(result["locked"],digest(OUT/"heads/locked.json"))
        self.assertEqual(len(spec["weights"]),2*len(SEEDS)*len(SOURCES))
        for name,sha in spec["weights"].items():
            self.assertEqual(digest(OUT/"heads"/name),sha)
        s = result["holdout"]
        base = OUT/"holdout/val"
        self.assertEqual(digest(base/"planning_check.npz"),s["replay"])
        with np.load(base/"planning_check.npz") as f:
            outcomes = f["truth"][...,1][...,TRIPLETS]
        for row in s["methods"].values():
            idx = np.searchsorted(AIM,row["aim_mm"])
            exits = outcomes[np.arange(64)[:,None],np.arange(4),idx]
            self.assertEqual(int(exits.sum()),row["exits"])
        m = s["methods"]
        err = lambda k: abs(np.array(m[k]["predicted_y"])-np.array(s["true_xy"])[...,1])
        self.assertEqual(bootstrap(err("delta")-err("small")),s["paired"]["small"]["y_ci"])
        with np.load(OUT/"predictions.npz") as f:
            x = torch.tensor(f["delta"].reshape(-1,9,384))
            a = torch.tensor(f["command"].reshape(-1,3))
            heads = load_heads(OUT/"heads","delta",spec["selected"])
            xy = predict(heads,x,a).reshape(-1,4,2)
            np.testing.assert_allclose(xy[...,1],m["delta"]["predicted_y"],atol=1e-4)
            np.testing.assert_array_equal(AIM[aim_indices(xy[...,1])],m["delta"]["aim_mm"])
            np.testing.assert_array_equal(f["prefix_aim"],m["standalone"]["aim_mm"])
