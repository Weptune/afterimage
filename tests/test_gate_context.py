"""Small CPU checks for source isolation, controls and recurrent conditioning."""
import unittest

import numpy as np
import torch

from afterimage_wm.context_data import row
from afterimage_wm.context_models import ContextNet, inputs, predict_xy, select
from afterimage_wm.demo_memory import replay_only
from afterimage_wm.suite_worlds import HELD, SOURCE
from afterimage_wm.transfer_models import KINDS, TransferNet


class ContextTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(123)
        rows = [row(rng, w) for w in SOURCE]
        cls.d = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
        cls.data = inputs(cls.d, cls.d["observed"], "cpu")
        cls.start = cls.d["bodies"][:, 0, :2]

    def test_source_only(self):
        for w in HELD:
            with self.assertRaises(ValueError):
                row(np.random.default_rng(), w)
        self.assertTrue((np.linalg.norm(self.d["demo_bodies"][:,0,:2]-self.start, axis=-1)>.04).all())
        scene = self.d["scene"].copy()
        scene[:, 8] = 1
        with self.assertRaises(ValueError):
            inputs(dict(self.d, scene=scene), self.d["observed"], "cpu")

    def test_parent_equivalence_before_training(self):
        idx = torch.arange(len(SOURCE))
        x = select(self.data, idx, idx)
        for kind in KINDS:
            torch.manual_seed(21)
            model = ContextNet(kind, "context")
            torch.manual_seed(21)
            parent = TransferNet(kind)
            torch.testing.assert_close(model(*x), parent(*x[:5]))

    def test_hybrid_alignment(self):
        d = self.d
        prior = replay_only(self.start, d["actions"], d["demo_bodies"][:,0,:2],
                            d["demo_actions"], d["observed"])
        for kind in KINDS:
            model = ContextNet(kind, "hybrid")
            for p in model.parameters():
                p.requires_grad_(False).zero_()
            pred = predict_xy(model, self.data, self.start)
            for i, delay in enumerate(d["scene"][:,3].astype(int)):
                np.testing.assert_allclose(pred[i,:,delay:], prior[i,:,delay:], atol=1e-6)
                np.testing.assert_allclose(pred[i,:,:delay]-self.start[i], 0, atol=1e-6)

    def test_order_and_wrong_evidence(self):
        d = self.d
        order = [2,0,1]
        shuffled = inputs(dict(d, demo_actions=d["demo_actions"][:,order]),
                          d["observed"][:,order], "cpu")
        idx = torch.arange(len(SOURCE))
        x = select(self.data, idx, idx)
        for kind in KINDS:
            for variant in ("context", "hybrid"):
                model = ContextNet(kind, variant)
                torch.nn.init.normal_(model.physics.fuse[-1].weight, std=.15)
                out = model(*x)
                torch.testing.assert_close(out, model(*select(shuffled, idx, idx)))
                self.assertFalse(torch.allclose(out, model(*x, wrong_code=-x[6])))
                self.assertFalse(torch.allclose(out, model(*x, blank=True)))
                out.square().mean().backward()
                self.assertGreater(model.physics.trial[0].weight.grad.abs().sum().item(), 0)


if __name__ == "__main__":
    unittest.main()
