"""The four-door filter's exact properties, checked with oracle and random likelihoods."""
import unittest
from itertools import permutations

import torch
from torch.nn import functional as F

from afterimage import fourdoor as fd
from afterimage.fourdoor_models import PARITY, PERMS, law_matrix, solve
from afterimage.fourdoor_tasks import parity_pair


def oracle(case, sharp=30.0):
    oh = lambda x: F.one_hot(torch.tensor(x), 4).float() * sharp
    return dict(view=oh(list(case.early))[None], now=oh(list(case.now))[None], flash=oh(case.fault)[None],
                photos=[oh(k)[None] for _, k in case.photos], marks=[oh(b)[None] for b, _ in case.photos])


class FilterExact(unittest.TestCase):
    def test_oracle_perception_solves_every_pair_and_pairs_memory_solves_none(self):
        T = law_matrix("even")
        rng = torch.Generator().manual_seed(0)
        allp = list(permutations(range(4)))
        for f in range(4):
            for j, l in permutations([b for b in range(4) if b != f], 2):
                ea = allp[int(torch.randint(24, (1,), generator=rng))]
                eb = next(x for x in allp if fd.parity(x) != fd.parity(ea))
                photos = ((j, 0 if 0 not in (f,) else 1), (l, 2))
                photos = ((j, ea[j]), (l, ea[l]))
                g = parity_pair(ea, eb, f, photos, (3, 2, 1, 0))
                got = {}
                for mem in ("joint", "parity", "pairs", "marginal"):
                    got[mem] = [int(solve(oracle(c), mem, T)[0].argmax()) for c in g.cases]
                want = [c.repair_bay for c in g.cases]
                self.assertEqual(got["joint"], want)
                self.assertEqual(got["parity"], want)
                self.assertNotEqual(got["pairs"][0] == want[0] and got["pairs"][1] == want[1], True)

    def test_parity_scalar_equals_full_filter_on_random_soft_evidence(self):
        T = law_matrix("even", torch.float64)
        torch.manual_seed(1)
        for dtype, tol in ((torch.float64, 1e-12), (torch.float32, 1e-5)):
            p = dict(view=torch.randn(64, 4, 4, dtype=dtype) * 3, now=torch.randn(64, 4, 4, dtype=dtype) * 3,
                     flash=torch.randn(64, 4, dtype=dtype), photos=[torch.randn(64, 4, dtype=dtype) for _ in range(2)],
                     marks=[torch.randn(64, 4, dtype=dtype) for _ in range(2)])
            a, ja = solve(p, "joint", T.to(dtype))
            b, jb = solve(p, "parity", T.to(dtype))
            self.assertLess(float((a.exp() - b.exp()).abs().max()), tol)
            self.assertLess(float((ja - jb).abs().max()), tol)

    def test_pairs_projection_of_a_parity_class_is_uniform(self):
        even = (PARITY == 0).float()[None] / 12
        from afterimage.fourdoor_models import ipf
        q = ipf(even, 2)
        self.assertLess(float((q - 1 / 24).abs().max()), 1e-6)


if __name__ == "__main__":
    unittest.main()
