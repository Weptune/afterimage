import json
import unittest
import numpy as np
import torch
from scripts.active_calibration import OUT, hypotheses, responses, design, Policy, encode, zero_masks
from scripts.wiring_sensor import sensor, examples, compress, network
from scripts.wiring_count import CounterNet, predict
from scripts.wiring_patches import geometry, patches, read
from scripts.check_calibration import run
from afterimage import fourdoor as fd
from afterimage.splits import allocate


class CalibrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.banks = hypotheses()
        cls.all_y = responses(cls.banks)
        cls.schedule, cls.report = design(cls.all_y)
        cls.y = cls.all_y[:, cls.schedule]
        cls.policy = Policy(cls.y)

    def test_selection_and_random_reference(self):
        self.assertEqual(sum(self.report["random_six"].values()), 593775)
        self.assertEqual(self.report["random_six"][1], 135488)
        self.assertEqual(len(set(self.schedule)), 9)
        self.assertTrue(all(max(c["singles"] for c in r["choices"]) == 3
                            for r in self.report["followups"]))
        self.assertEqual(tuple(json.loads((OUT/"design.json").read_text())["indices"]), self.schedule)

    def test_no_lookahead_and_all_early_faults(self):
        ids = np.arange(len(self.y))
        pred, cost = self.policy.read(self.y[:, :7], "stop")
        self.assertTrue(np.array_equal(pred, ids))
        self.assertTrue(np.all(cost == 7))
        totals = []
        for position in range(7):
            for value in (1, 2, 3):
                x = self.y.copy()
                x[:, position] ^= value
                pred, cost = self.policy.read(x, "stop")
                self.assertTrue(np.array_equal(pred, ids))
                totals.extend(cost)
        self.assertEqual(totals.count(8), 4096*9)
        self.assertEqual(totals.count(9), 4096*12)

    def test_repeated_six_control(self):
        for pos in range(12):
            reports = np.repeat(self.y[:, :6], 2, axis=1)
            reports[:, pos] ^= 1
            left, right = reports[:, ::2], reports[:, 1::2]
            self.assertTrue(((left != right).sum(1) == 1).all())
            # Re-read the one disagreement. With one lie it must now be correct.
            voted = np.where(left == right, left, self.y[:, :6])
            pred, _ = self.policy.read(voted, "six")
            self.assertTrue(np.array_equal(pred, np.arange(4096)))

    def test_reject_bad_inputs(self):
        damaged = self.all_y.copy()
        damaged[0, 0] ^= 1
        with self.assertRaises(ValueError):
            zero_masks(damaged)
        for x in (np.array([[4]]), np.array([[-1]]), np.array([[0.5]])):
            with self.assertRaises(ValueError):
                encode(x)
        with self.assertRaises(ValueError):
            self.policy.read(self.y[:, :6], "stop")

    def test_image_sensor_does_not_expose_other_bays(self):
        train, dev, tr, te = examples()
        self.assertFalse(set(tr) & set(te))
        with np.load(OUT/"frames.npz") as data:
            self.assertTrue(np.array_equal(train, data["train"]))
            self.assertTrue(np.array_equal(dev, data["dev"]))
        layout = fd.Layout.from_seed(allocate("active/dev", 20000))
        frames = np.stack([sensor(layout, 0, row[0]) for row in self.banks[:, 0][::256]])
        self.assertTrue(np.array_equal(geometry(frames), self.banks[:, 0, 0][::256]))
        self.assertTrue(np.all(frames[:, :, 17:] == frames[0, :, 17:]))

    def test_readers_and_fresh_split(self):
        torch.set_num_threads(1)
        data = json.loads((OUT/"patches.json").read_text())
        self.assertEqual(data["layouts"], [allocate("active/dev", 22000+i) for i in range(128)])
        with np.load(OUT/"fresh.npz") as f:
            x = f["dev"]
        self.assertTrue(np.array_equal(geometry(x), np.arange(512)%4))
        for seed in range(1, 6):
            for name, net in (("local", CounterNet()), ("reader", network(4))):
                net.load_state_dict(torch.load(OUT/f"{name}-{seed}.pt", weights_only=True,
                                               map_location="cpu"))
                labels = (net(compress(torch.from_numpy(x))).argmax(1).numpy() if name == "reader"
                          else predict(net, x))
                expected, = [r for r in data["rows"]
                             if r["block"] == "fresh" and r["reader"] == f"{name}-{seed}"]
                self.assertTrue(np.array_equal(labels.reshape(-1, 4), expected["labels"]))
            observed = read(patches(x), np.array(data["weights"][str(seed)]))
            self.assertTrue(np.array_equal(observed, np.arange(512)%4))

    def test_independent_reconstruction(self):
        run()
