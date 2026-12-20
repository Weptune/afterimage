"""Isolation, coverage and controls for the B1.6 eight-layout fit test."""
import json
import unittest

import numpy as np

from afterimage_wm.overfit_gate_b16 import batches, IDS, OUT, ROOT
from afterimage_wm.score_eight import curve, exact_inputs, exact_metrics, choose_exact


class EightTest(unittest.TestCase):
    def test_coverage_and_budget(self):
        data = [{"delay": d} for d in (4, 6, 8, 10) for _ in range(2)]
        rng, queues = np.random.default_rng(1729), {}
        counts = np.zeros((2, 8, 2, 11), int)
        for epoch in range(1, 41):
            epoch_batches = batches(data, rng, epoch, queues)
            self.assertEqual(len(epoch_batches), 29)
            for imagined, blocks in epoch_batches:
                self.assertTrue(1 <= len(blocks) <= 3)
                self.assertEqual(len({data[k]["delay"] for k, _, _ in blocks}), 1)
                for k, push, shots in blocks:
                    self.assertNotEqual(*shots)
                    counts[int(not imagined), k, push, shots] += 1
            np.testing.assert_array_equal(2*counts.sum((1, 2, 3)), np.array([192, 112])*epoch)
            np.testing.assert_array_equal(counts[:, :, 0], counts[:, :, 1])
            if epoch >= 4:
                self.assertTrue((counts > 0).all())
            if epoch in (20, 40):
                for mode in counts:
                    self.assertLessEqual(int(np.ptp(mode)), 1)

    def test_unsorted_ties(self):
        aims = np.array([[40., -5., 5.], [-10., 30., -2.]])
        scores = np.ones((2, 4, 3))
        picks = choose_exact(scores, aims)
        np.testing.assert_array_equal(picks, [[1]*4, [2]*4])

    @unittest.skipUnless((ROOT/"train/manifest.json").exists(), "requires B1.6 data")
    def test_fixed_subset_and_oracle(self):
        families = json.loads((ROOT/"train/manifest.json").read_text())["families"]
        ids = []
        for d in (4, 6, 8, 10):
            cells = [i for i, f in enumerate(families) if f["delay"] == d]
            ordinary = [i for i in cells if not families[i]["limited"]]
            short = [i for i in cells if families[i]["limited"]]
            ids.extend([ordinary[0], short[0] if d in (4, 10) else ordinary[1]])
        self.assertEqual(ids, IDS)
        y, a = exact_inputs(ids)
        oracle = exact_metrics(y, a, y[..., ::-1].astype(float))
        self.assertEqual(oracle["solved"], 28)
        self.assertEqual(oracle["both_solved"], 13)
        self.assertEqual(oracle["both_exit_labels"], 79)
        self.assertEqual(oracle["exit_geometry"]["signed_gap"], 1.)
        shared = exact_metrics(y, a, np.zeros_like(y, float))
        self.assertEqual(shared["solved"], 11)
        self.assertEqual(shared["both_solved"], 0)
        self.assertEqual(shared["exit_geometry"]["ordering"], .5)
        self.assertEqual(shared["contact"]["balanced"], .5)

    @unittest.skipUnless((OUT/"epoch_05.npz").exists(), "requires saved checkpoints")
    def test_exact_history(self):
        log = json.loads((OUT/"train.json").read_text())
        scores = curve(OUT, log, *exact_inputs(log["ids"]))
        self.assertIn("145", scores)
        for row in scores.values():
            for v in row.values():
                self.assertLessEqual(v["solved"], v["solvable"])


if __name__ == "__main__":
    unittest.main()
