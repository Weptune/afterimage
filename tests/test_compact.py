"""The one-number memory equals the six-arrangement filter after a uniform rotation."""
import unittest

import torch

from afterimage.compact import ORDER, solve3_scalar
from afterimage.hypothesis_model import PERMS, ROT, solve


class Compact(unittest.TestCase):
    def test_rotation_mixing_has_rank_two(self):
        M = ROT.double().sum(1) / 3                                       # (6, 6) uniform rotation transition
        self.assertEqual(int(torch.linalg.matrix_rank(M)), 2)
        for a in range(6):
            for c in range(6):
                self.assertAlmostEqual(float(M[a, c]), (1 / 3) * float(ORDER[a] == ORDER[c]))
        prior = torch.rand(100, 6, dtype=torch.float64)
        prior = prior / prior.sum(1, keepdim=True)
        marg = torch.einsum("bc,cn->bn", prior @ M.double(), torch.nn.functional.one_hot(PERMS, 3).double().flatten(1))
        self.assertLess(float((marg - 1 / 3).abs().max()), 1e-12)           # every bay marginal uniform

    def test_scalar_equals_full_on_random_soft_evidence(self):
        torch.manual_seed(0)
        for dtype, tol in ((torch.float64, 1e-12), (torch.float32, 1e-5)):
            p = dict(view=torch.randn(256, 3, 3, dtype=dtype) * 4, now=torch.randn(256, 3, 3, dtype=dtype) * 4,
                     photo=torch.randn(256, 3, dtype=dtype) * 2, flash=torch.randn(256, 3, dtype=dtype),
                     mark=torch.randn(256, 3, dtype=dtype))
            import afterimage.hypothesis_model as hm
            saved = hm.ROT
            hm.ROT = saved.to(dtype)
            try:
                a, ja = solve(p, "joint")
            finally:
                hm.ROT = saved
            b, jb = solve3_scalar(p)
            self.assertLess(float((a.exp() - b.exp()).abs().max()), tol)
            self.assertLess(float((ja.exp() - jb.exp()).abs().max()), tol)


if __name__ == "__main__":
    unittest.main()
