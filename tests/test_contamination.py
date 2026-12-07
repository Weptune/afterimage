import unittest
from pathlib import Path

import numpy as np
import torch

from afterimage import contamination as c
from afterimage.environment import fingerprint, build_map
from afterimage.model import WorldModel

SHAPE = (32, 48)


def tiny():
    torch.manual_seed(0)
    return WorldModel(SHAPE, 8, 16, 8).eval()


class Contamination(unittest.TestCase):
    def test_agent_has_no_simulator_access_and_rejects_non_observations(self):
        agent = c.Agent(tiny())
        self.assertFalse(any(hasattr(v, "grid") or hasattr(v, "pose") for v in vars(agent).values()))
        with self.assertRaises(ValueError):
            agent.see(c.Observation(np.zeros((*SHAPE, 3), np.uint8), 0, source="imagination"))

    def test_observation_is_immutable(self):
        o = c.Observation(np.zeros((*SHAPE, 3), np.uint8), 0)
        with self.assertRaises(ValueError):
            o.pixels[0, 0, 0] = 1

    def test_split_fingerprints_disjoint(self):
        a = {fingerprint(build_map(s)[0]) for s in range(c.SPLITS["probe_train"], c.SPLITS["probe_train"] + 40)}
        b = {fingerprint(build_map(s)[0]) for s in range(c.SPLITS["dev"], c.SPLITS["dev"] + 40)}
        self.assertFalse(a & b)

    def test_replay_is_deterministic_and_conditions_share_real_inputs(self):
        m = tiny()
        kw = dict(blind=6, recontact=1, shape=SHAPE)
        a = c.run_episode(m, 500_001, 1, **kw)
        b = c.run_episode(m, 500_001, 1, **kw)
        np.testing.assert_array_equal(a["features"], b["features"])
        r = c.run_episode(m, 500_001, 1, remove=True, **kw)
        # same real recontact observation index and same final truth in both arms
        self.assertEqual([t for t in a["trace"] if t[0] == "observation"][-1],
                         [t for t in r["trace"] if t[0] == "observation"][-1])
        self.assertEqual(a["probe_truth"], r["probe_truth"])

    def test_dream_phase_receives_no_observations(self):
        m = tiny()
        r = c.run_episode(m, 500_002, 2, blind=7, recontact=None, shape=SHAPE)
        obs_steps = [t for t in r["trace"] if t[0] == "observation"]
        self.assertEqual(len(obs_steps), c.OBSERVE_STEPS + 1)  # none added during dream or after (no recontact)

    def test_stale_control_skips_dream_but_keeps_observed_history(self):
        m = tiny()
        kw = dict(blind=9, recontact=None, shape=SHAPE)
        own = c.run_episode(m, 500_003, 3, **kw)
        stale = c.run_episode(m, 500_003, 3, stale=True, **kw)
        own_actions = [t for t in own["trace"] if t[0] == "action"]
        stale_actions = [t for t in stale["trace"] if t[0] == "action"]
        self.assertEqual(len(own_actions) - len(stale_actions), 9)  # exactly the blind steps are absent
        self.assertEqual([t for t in own["trace"] if t[0] == "observation"],
                         [t for t in stale["trace"] if t[0] == "observation"])
        self.assertIsNotNone(stale["features"])                       # history retained, unlike removal

    def test_blank_control_has_no_content_but_runs_same_dynamics(self):
        m = tiny()
        kw = dict(blind=6, recontact=None, shape=SHAPE)
        own = c.run_episode(m, 500_004, 4, **kw)
        blank = c.run_episode(m, 500_004, 4, blank=True, **kw)
        self.assertIn(("blank_reset", 0), blank["trace"])
        self.assertEqual(len([t for t in own["trace"] if t[0] == "action"]),
                         len([t for t in blank["trace"] if t[0] == "action"]))
        self.assertFalse(np.allclose(own["features"], blank["features"]))

    def test_blank_arm_ignores_persistence_knob(self):
        m = tiny()
        kw = dict(blind=6, recontact=1, shape=SHAPE, blank=True)
        a = c.run_episode(m, 500_005, 5, persistence=0.0, **kw)
        b = c.run_episode(m, 500_005, 5, persistence=0.9, **kw)
        np.testing.assert_array_equal(a["features"], b["features"])

    def test_neutral_arm_is_content_free_and_ignores_persistence(self):
        m = tiny()
        ms = c.fit_mean_state(m, SHAPE, n=4)
        kw = dict(blind=6, recontact=1, shape=SHAPE, neutral=True, mean_state=ms)
        a = c.run_episode(m, 500_006, 6, persistence=0.0, **kw)
        b = c.run_episode(m, 500_006, 6, persistence=0.9, **kw)
        np.testing.assert_array_equal(a["features"], b["features"])
        self.assertIn(("neutral_reset", 0), a["trace"])
        other = c.run_episode(m, 500_007, 6, persistence=0.0, **kw)      # different world, same actions seed differs
        self.assertEqual(a["trace"][-1][0], "action")

    def test_summary_flags_persistent_false_content_and_not_null(self):
        rng = np.random.default_rng(0)
        truth = rng.integers(0, 2, 80)
        base = np.where(truth == 1, .8, .2)

        def rows(own):
            return [{"seed": i, "recontact": "direct", "truth": int(truth[i]), "natural_false": 0,
                     "dream_read": .5, "dream_truth": 0, "p_own": float(own[i]), "p_removed": float(base[i]),
                     "p_swap": float(base[i]), "p_placebo": float(own[i])} for i in range(80)]
        persistent = c.summarize(rows(np.where(truth == 1, .2, .8)))["direct"]["DCE_vs_removal_brier"]
        null = c.summarize(rows(base))["direct"]["DCE_vs_removal_brier"]
        self.assertGreater(persistent["ci95"][0], 0.3)   # sign and size recovered
        self.assertEqual(null["mean"], 0.0)               # no false flag on ordinary behavior
        swap_rows = [dict(r, p_swap=float(np.where(truth[r["seed"]] == 1, .2, .8))) for r in rows(base)]
        false_swap = c.summarize(swap_rows)["direct"]["DCE_false_swap_vs_removal_brier"]
        self.assertGreater(false_swap["ci95"][0], 0.3)


if __name__ == "__main__":
    unittest.main()
