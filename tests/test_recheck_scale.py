import unittest

import numpy as np
import torch

from scripts import check_recheck_scale as scorer
from scripts import recheck_scale as scale


class TestWidthComparison(unittest.TestCase):
    def test_all_direct_budgets_by_enumeration(self):
        exact = scorer.enumerate_oracle()
        self.assertEqual(exact[0], (7/8)**6)
        self.assertEqual(exact[1], 1.5*(7/8)**6-.5*(5/8)**6)
        self.assertEqual(exact[6], 1)
        np.testing.assert_allclose(exact, [scorer.ceiling(k) for k in range(7)])

    def test_parameters_and_common_batches(self):
        self.assertEqual([sum(p.numel() for p in scale.network(w).parameters())
                          for w in scale.WIDTHS], [705, 34305, 530433])
        seed = 3
        batches = scale.batches(seed, 65536)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            scale.model()
            for batch in batches:
                self.assertTrue(torch.equal(batch, torch.randint(65536, (256,))))

    def test_smaller_network_preserves_initialization(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(42)
            net = scale.model()
            torch.random.default_generator.manual_seed(42)
            fresh = scale.network(32)
            for left, right in zip(net.parameters(), fresh.parameters(), strict=True):
                self.assertTrue(torch.equal(left, right))
