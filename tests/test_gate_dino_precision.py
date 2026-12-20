"""Frozen feature precision, one-image inference and matched evaluation checks."""
import json
import unittest

import numpy as np
import torch

from afterimage_wm.dino_patch_position import position
from afterimage_wm.encode_dino_precision import (OUT, anchors, translate, inputs, project,
                                                 unproject, Encoder, digest)
from afterimage_wm.score_gate_b15 import AIM, TRIPLETS


class PositionTests(unittest.TestCase):
    def test_camera(self):
        xy = np.array([[-.18,-.04],[-.20,.04]])
        back = unproject(project(xy))
        back[:,0] *= .992**2 + .126**2
        np.testing.assert_allclose(back,xy,atol=1e-8)

    def test_training_shift(self):
        images = np.zeros((2,196,196,3),np.uint8)
        images[:,20,21,0] = 255
        moved = translate(images,-5,5)
        self.assertTrue((moved[:,25,16,0]==255).all())
        home = np.array([[-.33,.01]])
        centers,ids = anchors(home,(0,0))
        other,indices = anchors(home,(14,0))
        np.testing.assert_allclose(other-centers,[[14,0]])
        np.testing.assert_array_equal(ids+1,indices)

    def test_only_local_tokens(self):
        x = np.ones((2,196,384))
        home = np.tile([-.33,.01],(2,1))
        _,ids = anchors(home,(0,0))
        x[1] *= 3
        x[1,ids[1]] = 1
        y = position(x,home,dict(weight=np.full((1536,2),.001),bias=np.zeros(2)))
        np.testing.assert_allclose(y[0],y[1])

    @unittest.skipUnless((OUT/"results.json").exists(),"requires completed readouts")
    def test_lock_and_truth(self):
        report = json.loads((OUT/"results.json").read_text())
        spec = json.loads((OUT/"readouts/lock.json").read_text())
        self.assertEqual(report["readout"],digest(OUT/"readouts/lock.json"))
        self.assertEqual(report["best_layer"],spec["best_layer"])
        data = report["new"]
        exits = []
        for i in range(64):
            with np.load(OUT/"holdout"/f"labels_{i:03d}.npz") as label:
                exits.append(label["exits"][:,TRIPLETS])
                np.testing.assert_allclose(label["start"],data["truth"][i])
        exits = np.stack(exits)
        for row in data["methods"].values():
            idx = np.searchsorted(AIM,row["aim_mm"])
            self.assertEqual(row["exits"],exits[np.arange(64)[:,None],np.arange(4),idx].sum())
            if "initial" in row:
                d = abs(np.array(row["initial"]["predicted"])-data["truth"])
                self.assertAlmostEqual(d[...,1].mean(),row["initial"]["y"])

    @unittest.skipUnless((OUT/"patch_linear.npz").exists() and torch.cuda.is_available(),
                         "requires compact readout and GPU")
    @torch.inference_mode()
    def test_compact_readout(self):
        report = json.loads((OUT/"results.json").read_text())
        rgb,home,_ = inputs(OUT/"holdout",True)
        enc = Encoder({})
        enc.net.requires_grad_(False)
        results = []
        with np.load(OUT/"patch_linear.npz") as model:
            for i in range(0,len(rgb),32):
                image = torch.from_numpy(rgb[i:i+32]).cuda().float()/255.
                x = ((image-enc.mean)/enc.std).permute(0,3,1,2)
                with torch.autocast("cuda",dtype=torch.float16):
                    tokens = enc.net.patch_embed(x)
                results.append(position(tokens.cpu().numpy(),home[i:i+32],model))
        expected = report["new"]["methods"]["patch_aug"]["initial"]["predicted"]
        np.testing.assert_allclose(np.concatenate(results).reshape(64,2,2),expected,atol=1e-6)
