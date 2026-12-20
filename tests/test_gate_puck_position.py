"""Check the inference boundary, coordinate convention, scoring and archived predictions."""
import json
import unittest

import numpy as np
import torch

from afterimage_wm.fit_puck_position import observations, design, score
from afterimage_wm.puck_position import OUT, PuckPredictor, aim_indices, features, SEEDS
from afterimage_wm.score_gate_b15 import AIM, TRIPLETS, aim_from_rgb, digest


class PuckTests(unittest.TestCase):
    def test_center_tie_and_clipping(self):
        values = [-177, -15, -5, 5, 15, 154]
        np.testing.assert_array_equal(AIM[aim_indices(values)], [-120, -10, 0, 0, 10, 120])

    def test_camera_and_units(self):
        rgb = np.zeros((196, 196, 3), np.uint8)
        rgb[94:104, 47:57] = [220, 100, 20]
        home = np.array([-.32, -.01])
        push = np.array([[-.24, -.013], [-.16, .001]])
        x, y, *commands = features(rgb, home, push)
        np.testing.assert_allclose(commands, [-3, 160, 11])
        dy = np.clip(y-commands[0], -50, 50)
        self.assertAlmostEqual(y + dy*(330-x)/np.sqrt(51**2-dy**2), aim_from_rgb(rgb, home, push))
        with self.assertRaises(ValueError):
            features(rgb * 0, home, push)

    def test_input_boundary(self):
        x = np.arange(20).reshape(1, 4, 5)
        clean = {"x": x}
        for name, n in (("image", 2), ("command", 3), ("mlp", 5)):
            self.assertEqual(design(clean, name).shape, (1, 4, n))
        with self.assertRaises(KeyError):
            design(clean, "ideal_start")
        self.assertEqual(sum(p.numel() for p in PuckPredictor().parameters()), 1314)

    def test_scoring(self):
        y = np.tile(np.array([-90, 10, -30, 30]), (2, 1))
        xy = np.stack((np.zeros_like(y), y), axis=-1)
        u = np.eye(len(AIM))[aim_indices(y)]
        data = dict(y=xy, rgb=y, utility=u, limited=np.array([False, True]))
        good = score(y, data, xy)
        self.assertEqual(good["exits"], 24)
        self.assertEqual(good["geometry"]["solved"], 4)
        self.assertEqual(good["push"]["solved"], 4)
        self.assertEqual(good["distance"], 0)
        self.assertEqual(score(-y, data)["exits"], 0)

    @unittest.skipUnless((OUT/"fit/summary.json").exists(), "requires completed experiment")
    def test_fresh_scores_and_reloaded_predictions(self):
        base = OUT/"fresh/val"
        spec = json.loads((OUT/"fit/setup.json").read_text())
        report = json.loads((OUT/"fit/summary.json").read_text())["fresh"]
        self.assertEqual(report["manifest"], digest(base/"manifest.json"))
        self.assertEqual(report["replay"], digest(base/"planning_check.npz"))
        with np.load(base/"planning_check.npz") as f:
            u = f["truth"][..., 1][..., TRIPLETS]
        self.assertEqual(u.shape, (64, 4, 25, 3))
        for row in report["methods"].values():
            idx = np.searchsorted(AIM, row["aim_mm"])
            chosen = u[np.arange(64)[:, None], np.arange(4), idx]
            self.assertEqual(int(chosen.sum()), row["exits"])
        x = torch.tensor(np.stack([observations(base/f"frames_{i:03d}.npz")[0]
                                   for i in range(64)]), dtype=torch.float32)
        predictions = []
        for seed in SEEDS:
            path = OUT / f"fit/puck_{seed}.pt"
            self.assertEqual(spec["weights"][path.name], digest(path))
            model = PuckPredictor.load(path)
            with torch.inference_mode():
                predictions.append(model(x).numpy())
        xy = np.mean(predictions, axis=0)
        mlp = report["methods"]["mlp"]
        np.testing.assert_allclose(xy, np.stack([mlp["predicted_x"], mlp["predicted_y"]], -1),
                                   atol=1e-4)
        np.testing.assert_array_equal(AIM[aim_indices(xy[..., 1])], mlp["aim_mm"])
        with np.load(base / "frames_000.npz") as f:
            initial = f["rgb"][f["frame_ids"][0, 0, 0]]
            pred, aim = model.recommend(initial, f["home"], f["first"][0])
        np.testing.assert_allclose(pred, predictions[-1][0, 0], atol=1e-4)
        self.assertEqual(aim, report["methods"][f"seed_{SEEDS[-1]}"]["aim_mm"][0][0])
