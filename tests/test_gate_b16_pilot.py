"""Check budget, reference isolation, and scoring against known controls."""
import json
import unittest

import numpy as np
import torch

from afterimage_wm.build_gate_b15 import DEFAULT_ROOT, digest
from afterimage_wm.data_gate_b16 import ROOT, read_family
from afterimage_wm.score_gate_b16 import summarize, truth
from afterimage_wm.train_gate_b16 import EPOCHS, SEED, collate, read_training, schedule


class PilotTests(unittest.TestCase):
    def test_budget_and_groups(self):
        data = [dict(delay=d, labels=np.zeros((4, 11, 5)))
                for d in (4, 6, 8, 10) for _ in range(16)]
        for d in data[::2]:
            d["labels"][2, 5, 1] = 1
        rng = np.random.default_rng(SEED)
        for epoch in range(1, EPOCHS+1):
            batches = schedule(data, rng, epoch)
            self.assertEqual(len(batches), 29)
            for mode, size in ((True, 192), (False, 112)):
                groups = {}
                for imagined, blocks in batches:
                    if mode != imagined:
                        continue
                    self.assertLessEqual(len(blocks), 3)
                    self.assertEqual(len({data[k]["delay"] for k, _, _ in blocks}), 1)
                    for k, push, shots in blocks:
                        self.assertEqual(len(set(shots)), 2)
                        self.assertNotIn((k, push), groups)
                        groups[k, push] = shots
                self.assertEqual(len(groups)*4, size)
                for (k, p), shots in groups.items():
                    np.testing.assert_array_equal(groups[k, 1-p], shots)

    @unittest.skipUnless((ROOT/"train/features/index.json").exists(), "requires B1.6 cache")
    def test_batch_alignment(self):
        torch.set_num_threads(2)
        data = read_training(ROOT/"train")
        shots = np.array([4, 1])
        for mode, t in (("imagined", 0), ("observed", 6)):
            ctx, targets = read_family(ROOT/"train", 0, mode, shots)
            batch = collate(data, mode=="imagined", [(0, 0, shots), (0, 1, shots)], "cpu")
            # Pair axes are push-major in the batch and geometry-major on disk.
            order = [0, 2, 1, 3]
            z = batch["z"].unflatten(0, (4, 2))[order]
            a = batch["acts"].unflatten(0, (4, 2))[order]
            torch.testing.assert_close(z[:, :, :t+1], ctx.z_observed[:, None].expand_as(z[:, :, :t+1]))
            torch.testing.assert_close(a[:, :, t:], ctx.commands)
            torch.testing.assert_close(a[:, 0, :t], ctx.observed_commands[:, 1:])
            torch.testing.assert_close(z[:, :, t+1:], targets.z_future.float())
            for key, y in (("y_col", targets.contact), ("y_exit", targets.exit), ("y_xy", targets.final_xy)):
                torch.testing.assert_close(batch[key].unflatten(0, (4, 2))[order], y)

    @unittest.skipUnless((DEFAULT_ROOT/"summary.json").exists(), "requires B1.5 predictions")
    def test_reproduces_prior_and_oracle(self):
        rows, _, limited = truth("b15", digest(DEFAULT_ROOT/"dataset.json"))
        expected = json.loads((DEFAULT_ROOT/"summary.json").read_text())["methods"]
        with np.load(DEFAULT_ROOT/"predictions/persistent_mem.npz") as f:
            for mode in ("imagined", "observed"):
                p = f[mode]
                scores, _ = summarize(rows, limited, p, {})
                self.assertAlmostEqual(scores["success"], expected["persistent_mem/"+mode]["success"])
                p[..., :2] = rows[..., [1, 0]]
                oracle, _ = summarize(rows, limited, p, {})
                self.assertEqual(oracle["regret"], 0)
                self.assertEqual(oracle["geometry"]["exit"]["ordering"], 1.)
                self.assertEqual(oracle["geometry"]["both_optimal"], 32)
                p[:, 2:] = p[:, :2]
                same, _ = summarize(rows, limited, p, {})
                self.assertEqual(same["geometry"]["changed"], 0)
                self.assertEqual(same["geometry"]["exit"]["ordering"], .5)
                self.assertEqual(same["geometry"]["advantage"], 0)


if __name__ == "__main__":
    unittest.main()
