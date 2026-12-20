"""Matched predictors, temporal isolation and transfer-test data boundaries."""
import unittest

import numpy as np
import torch

from afterimage_wm.suite_worlds import STEPS, WORLDS, sample
from afterimage_wm.transfer_models import KINDS, TransferNet, encode


class TransferTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        rng = np.random.default_rng(87)
        cls.b, cls.s, cls.a, _ = map(np.stack, zip(*(sample(rng, w) for w in WORLDS)))
        cls.inputs = [torch.as_tensor(x) for x in encode(cls.b, cls.s, cls.a)]

    def test_matched_initialization_and_feedback(self):
        torch.manual_seed(32)
        direct = TransferNet("direct")
        torch.manual_seed(32)
        recurrent = TransferNet("rollout")
        for p, q in zip(direct.parameters(), recurrent.parameters(), strict=True):
            torch.testing.assert_close(p, q)
        pred = direct.menus(*self.inputs)
        torch.testing.assert_close(pred, recurrent.menus(*self.inputs, feedback=False))
        self.assertGreater(float((pred-recurrent.menus(*self.inputs)).abs().max().detach()), .0001)

    def test_prefix_sibling_and_static_isolation(self):
        for k in KINDS:
            net = TransferNet(k)
            out = net.menus(*self.inputs)
            self.assertEqual(out.shape, (10, 25, STEPS, 8, 6))
            alone = net(*self.inputs[:-1], self.inputs[-1][:, 14])
            torch.testing.assert_close(alone, out[:, 14])
            for i, delay in enumerate(self.inputs[3]):
                if delay:
                    torch.testing.assert_close(out[i, :, :delay], out[i, :1, :delay].expand(25,-1,-1,-1))
                self.assertFalse(out[i, :, :, self.inputs[2][i] == 0].any())

    def test_translation_padding_and_permutation(self):
        for k in KINDS:
            model = TransferNet(k)
            base = model.menus(*self.inputs)
            small = encode(self.b[:6, :4], self.s[:6], self.a[:6])
            trimmed = model.menus(*map(torch.as_tensor, small))
            torch.testing.assert_close(trimmed, base[:6, :, :, :4], atol=2e-6, rtol=1e-5)
            perm = np.array([6, 3, 0, 2, 5, 1, 7, 4])
            shifted, s = self.b[:, perm].copy(), self.s.copy()
            shifted[:, :, :2] += [.23, -.44]
            s[:, 2] = np.argsort(perm)[s[:, 2].astype(int)]
            other = model.menus(*map(torch.as_tensor, encode(shifted, s, self.a)))
            torch.testing.assert_close(other, base[:, :, :, perm], atol=2e-6, rtol=1e-5)

    def test_only_feedback_can_affect_later_block_via_prefix(self):
        for k in KINDS:
            model = TransferNet(k)
            edges, mask, dynamic, delay, actions = self.inputs
            code, pre = model.scene_code(edges, mask, dynamic)
            original = model.decode(code, pre, dynamic, delay, actions[:, 0])
            altered = model.decode(code, pre+.2, dynamic, delay, actions[:, 0])
            i = WORLDS.index("redirect")
            diff = (original[i, delay[i]:]-altered[i, delay[i]:]).abs().max().item()
            self.assertEqual(diff > 1e-5, k == "rollout")
