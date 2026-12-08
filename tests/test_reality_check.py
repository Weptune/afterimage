import unittest

import numpy as np
import torch

from afterimage import contamination as c
from afterimage import reality_check as rc
from afterimage.model import WorldModel

SHAPE = (32, 48)


def tiny():
    torch.manual_seed(0)
    return WorldModel(SHAPE, 8, 16, 8).eval()


def flat_probe(_):
    return 0.5


WEIGHTS = {"partial": 1.0, "dreamed": 0.0}


class RealityCheck(unittest.TestCase):
    def setUp(self):
        self.agent, self.world, self.step = rc.prepare(tiny(), 500_010, 5, blind=6, shape=SHAPE)

    def test_budget_equals_real_observations_used(self):
        for budget in (1, 2):
            *_, n_real = rc.run_policy(self.agent, self.world, self.step, "random", budget, flat_probe, 0.4,
                                       WEIGHTS, np.random.default_rng(0))
            self.assertEqual(n_real, budget)

    def test_non_oracle_policies_run_without_truth_and_truth_probe_does_not_mutate_world(self):
        pose = self.world.pose
        bel = rc.beliefs(self.agent, flat_probe, 0.4, WEIGHTS)
        for pol in ("random", "fixed", "uncertainty", "raw_uncertainty"):
            self.assertIn(rc.choose(pol, bel, list(rc.FACTS), np.random.default_rng(0), truth=None,
                                    raw_probs={o: 0.4 + 0.05 * i for i, o in enumerate(rc.FACTS)}), rc.FACTS)
        rc.truth_at(self.world, 4)
        self.assertEqual(self.world.pose, pose)

    def test_dreamed_beliefs_before_look_and_observed_after(self):
        pre = rc.beliefs(self.agent, flat_probe, 0.4, WEIGHTS)
        self.assertTrue(all(b.status == "dreamed" for b in pre.values()))
        agent = self.agent
        import copy
        a = copy.deepcopy(agent)
        cur = rc.look(a, self.world, 0, 2, self.step + 1)
        post = rc.beliefs(a, flat_probe, 0.4, WEIGHTS, at=cur)
        self.assertEqual(post[2].status.value, "observation")
        self.assertTrue(all(post[o].status == "dreamed" for o in rc.FACTS if o != 2))

    def test_input_agent_is_not_mutated_by_policy_runs(self):
        n = len(self.agent.ledger.records)
        rc.run_policy(self.agent, self.world, self.step, "fixed", 1, flat_probe, 0.4, WEIGHTS,
                      np.random.default_rng(0))
        self.assertEqual(len(self.agent.ledger.records), n)


if __name__ == "__main__":
    unittest.main()
