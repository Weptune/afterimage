"""Unit tests for the executed-action closed-loop simulator navigation assay."""

import unittest

from afterimage import contamination as c
from afterimage.environment import Action, World
from scripts.executed_navigation_assay import execute_step, run_degenerate_controls, summarize_trace


class ExecutedNavigationTests(unittest.TestCase):
    def test_forward_into_wall_registers_physical_blocked_motion_collision(self):
        # Advance straight forward from spawn until hitting outer/inner wall in a deterministic maze
        w = World(seed=1_992_000, shape=(48, 64))
        pose0 = tuple(w.pose)
        trace = [execute_step(w, Action.FORWARD) for _ in range(80)]
        self.assertTrue(any(step["blocked"] for step in trace), "Expected physical wall contact within 80 forward steps")
        blocked_steps = [s for s in trace if s["blocked"]]
        for s in blocked_steps:
            self.assertLess(s["step_dist"], 0.15 - 1e-6)
        summ = summarize_trace(trace, pose0=pose0, truth_0=int(c.wall_ahead(World(seed=1_992_000, shape=(48, 64)))))
        self.assertTrue(summ["collision_any"])
        self.assertGreater(summ["collision_steps"], 0)

    def test_degenerate_controls_cannot_game_composite_metric(self):
        pairs = [(1_992_000 + 2 * i, 1_992_000 + 2 * i + 1) for i in range(16)]
        ctrls = run_degenerate_controls(pairs)
        # always_turn avoids all collisions but achieves 0% open-corridor passage
        self.assertEqual(ctrls["always_turn"]["collision_rate_all"], 0.0)
        self.assertEqual(ctrls["always_turn"]["open_passage_rate"], 0.0)
        self.assertGreater(ctrls["always_turn"]["unnecessary_turns_mean"], 0.0)
        # always_forward passes open corridors but collides on wall-ahead starts
        self.assertGreater(ctrls["always_forward"]["collision_rate_wall"], 0.5)
        self.assertGreater(ctrls["always_forward"]["open_passage_rate"], 0.8)


if __name__ == "__main__":
    unittest.main()
