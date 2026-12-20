"""Gate B1.5 protocol checks, with an optional frozen checkpoint smoke test."""
from pathlib import Path
import unittest

import numpy as np
import torch

from afterimage_wm.build_gate_b15 import DEFAULT_ROOT, GRID_MM, TRIPLETS
from afterimage_wm.score_gate_b15 import AIM, choose, compare_pairs, gather


class BenchmarkTest(unittest.TestCase):
    def test_shared_execution_points(self):
        np.testing.assert_array_equal(GRID_MM[TRIPLETS], AIM[:, None] + [-5, 0, 5])
        self.assertEqual(len(np.unique(GRID_MM[TRIPLETS])), 51)

    def test_ties_and_impossible_scene(self):
        u = np.zeros((1, 4, 25))
        u[0, 0, [7, 17]] = 1.
        u[0, 2, 20] = 1.
        u[0, 3, 22] = 1.
        idx = choose(u)
        np.testing.assert_array_equal(idx, [[7, 12, 20, 22]])
        np.testing.assert_array_equal(gather(u, idx), [[1, 0, 1, 1]])
        pairs = compare_pairs(u, u > 0, u > 0)
        self.assertEqual(pairs["geometry"]["both_solvable"], 1)
        self.assertEqual(pairs["geometry"]["disjoint_pair_indices"], [[0, 0]])
        self.assertEqual(pairs["push"]["disjoint_pair_indices"], [[0, 1]])

    @unittest.skipUnless(torch.cuda.is_available() and (DEFAULT_ROOT/"family_001.npz").exists()
                         and Path("runs/gate-b1/ckpts/persistent_mem_s1729.pt").exists(),
                         "requires local B1 checkpoints, B1.5 development data and CUDA")
    @torch.inference_mode()
    def test_no_future_observations_or_cross_history_dependence(self):
        from afterimage_wm.eval_gate_b15 import (ALL_MODEL_SPECS, MODES, AfterimageWorldModel,
            FrozenDINOVisualProbe, encode, evaluate_family, load_frozen, read_inputs)
        device = torch.device("cuda")
        f = read_inputs(DEFAULT_ROOT)[1]
        z = encode([f], device, {})[0]
        model = load_frozen(AfterimageWorldModel(ALL_MODEL_SPECS["persistent_mem"]),
                            "persistent_mem_s1729.pt", device, {})
        probe = load_frozen(FrozenDINOVisualProbe(), "frozen_visual_probe.pt", device, {})
        for mode in MODES:
            expected = evaluate_family(model, probe, f, z, mode, device)
            reverse = dict(f, menu=f["menu"][::-1].copy())
            np.testing.assert_allclose(expected, evaluate_family(
                model, probe, reverse, z, mode, device)[:, ::-1], atol=1e-6)
            order = [2, 3, 0, 1]
            np.testing.assert_allclose(expected, evaluate_family(
                model, probe, f, z[order], mode, device)[order], atol=1e-6)
            if mode == "imagined":
                masked = z.clone()
                masked[:, 1:] = float("nan")
                np.testing.assert_array_equal(expected, evaluate_family(
                    model, probe, f, masked, mode, device))


if __name__ == "__main__":
    unittest.main()
