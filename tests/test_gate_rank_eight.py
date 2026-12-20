"""Matched exit supervision. Gradients, command equality and control exposure."""
import json
import math
import unittest
from unittest.mock import patch

import numpy as np
import torch

from afterimage_wm import rank_eight as r
from afterimage_wm.compare_rank_eight import contrast


class RankingTests(unittest.TestCase):
    def test_across_worlds_vs_within_menu(self):
        # Correct same-command comparisons can coexist with poor decisions.
        y = np.array([[[1,0], [1,0], [0,1], [0,1]]], dtype=bool)
        p = np.array([[[.9,.1], [.9,.1], [.8,.2], [.8,.2]]])
        result = contrast(y, np.array([[-1.,1.]]), p, y.astype(float))
        self.assertEqual(result["geometry_ordering"], [1.,1.])
        self.assertEqual(result["within_menu_auc"], [.5,1.])
        self.assertEqual(result["both_optimal"], [0,2])
        self.assertEqual(result["success"]["delta"], .5)

    @unittest.skipUnless((r.ROOT/"train/manifest.json").exists(), "requires local training data")
    def test_command_alignment_on_real_batch(self):
        torch.set_num_threads(2)
        bank = r.b.read_training(r.ROOT/"train")
        data = [bank[k] for k in r.original.IDS[:2]]
        blocks = [(0, 1, np.array([1,5])), (1, 0, np.array([7,2]))]
        for imagined in (True, False):
            batch = r.b.collate(data, imagined, blocks, "cpu")
            a = batch["acts"].reshape(2, 2, 2, -1, 2)
            torch.testing.assert_close(a[:, 0], a[:, 1], atol=0, rtol=0)
            y = batch["y_exit"].reshape(2, 2, 2).numpy()
            for j, (k, p, shots) in enumerate(blocks):
                np.testing.assert_array_equal(y[j], data[k]["labels"][[p,p+2]][:, shots, 1])

    def test_sign_ties_and_normalization(self):
        # Layout 1 flips both shots in opposite directions. Layout 2 has no flips.
        x = torch.zeros(8, requires_grad=True)
        y = torch.tensor([1, 0, 0, 1, 0, 1, 0, 1])
        loss, n = r.exit_ranking(x, y)
        self.assertEqual(n.item(), 2)
        self.assertAlmostEqual(loss.item(), math.log(2))
        loss.backward()
        torch.testing.assert_close(x.grad, torch.tensor([-.25, .25, .25, -.25, 0., 0., 0., 0.]))
        loss2, _ = r.exit_ranking(x-x.grad, y)
        self.assertLess(loss2, loss)
        flat = torch.randn(4, requires_grad=True)
        zero, n = r.exit_ranking(flat, y[4:])
        self.assertEqual((zero.item(), n.item()), (0, 0))
        zero.backward()
        torch.testing.assert_close(flat.grad, torch.zeros_like(flat))

    def test_reordering_and_equal_offsets(self):
        x = torch.tensor([1., -1., 3., 4., -2., 1., 2., 7.]).reshape(2, 2, 2)
        y = torch.tensor([1., 0., 0., 1., 0., 1., 1., 1.]).reshape_as(x)
        loss, n = r.exit_ranking(x, y)
        self.assertEqual(n.item(), 3)
        self.assertAlmostEqual(loss.item(), np.logaddexp(0, [2, -5, -4]).mean(), places=6)
        for dim in range(3):
            permuted, _ = r.exit_ranking(x.flip(dim), y.flip(dim))
            torch.testing.assert_close(loss, permuted)
        shifted, _ = r.exit_ranking(x+torch.tensor([10., -13.]), y)
        torch.testing.assert_close(loss, shifted)
        with self.assertRaises(ValueError):
            r.exit_ranking(x.flatten()[:6], y.flatten()[:6])

    def test_single_forward_and_connected_loss(self):
        class Head(torch.nn.Module):
            def forward(self, x):
                return {"exit_logit": x*2}
        model = torch.nn.Module()
        model.outcome_head = Head()
        x = torch.zeros(4, requires_grad=True)
        def original(net, batch, mean_ref, dtype):
            out = net.outcome_head(x)
            return out["exit_logit"].sum()+3., {"loss": 3.}
        with patch.object(r.b, "compute_group_step", side_effect=original) as base:
            total, metrics, extra, n = r.ranked_step(model, {"y_exit": torch.tensor([1,0,0,0])},
                                                      False, torch.bfloat16)
            base.assert_called_once()
        self.assertAlmostEqual(total.item(), 3.+math.log(2), places=6)
        self.assertEqual((n.item(), metrics["loss"]), (1, 3.))
        self.assertFalse(extra.requires_grad)
        total.backward()
        torch.testing.assert_close(x.grad, torch.tensor([1., 2., 3., 2.]))
        self.assertFalse(model.outcome_head._forward_hooks)

    @unittest.skipUnless((r.original.OUT/"epoch_40.npz").exists(), "requires local control")
    def test_replay_coverage_and_supervised_pairs(self):
        data = []
        transitions = 0
        for k in r.original.IDS:
            with np.load(r.ROOT/f"train/frames_{k:03d}.npz") as frames:
                first, menu = frames["first"], frames["menu"]
                transitions += 4*len(menu)*(first.shape[1]+menu.shape[1])
                data.append(dict(delay=first.shape[1]-6))
            with np.load(r.ROOT/f"train/truth_{k:03d}.npz") as f:
                y = f["labels"][..., 1]
                data[-1]["flip"] = (y[:2] != y[2:])
        self.assertEqual(sum(d["flip"].sum() for d in data), 79)
        rng = np.random.default_rng(r.b.SEED)
        for _ in range(4):
            rng.choice(transitions, r.b.WARM_STEPS, replace=False)
        counts, queues = np.zeros((2, 8, 2, 11), int), {}
        saved = r.OUT/"train.json"
        records = json.loads(saved.read_text())["history"] if saved.exists() else []
        for epoch in range(1, 41):
            comparisons = 0
            for i, (imagined, blocks) in enumerate(r.original.batches(data, rng, epoch, queues)):
                for k, p, shots in blocks:
                    counts[int(not imagined), k, p, shots] += 1
                    comparisons += int(data[k]["flip"][p, shots].sum())
                if i%2 == 0:
                    rng.integers(8)
                    rng.integers(2)
            if epoch <= len(records):
                self.assertEqual(records[epoch-1]["comparisons"], comparisons)
            if epoch in r.original.CHECKS:
                with np.load(r.original.OUT/f"epoch_{epoch:02d}.npz") as f:
                    np.testing.assert_array_equal(counts, f["counts"])


if __name__ == "__main__":
    unittest.main()
