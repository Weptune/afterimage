import itertools
import unittest

import numpy as np

from afterimage.painted_route import drive, glyph_sets
from scripts.painted_route_study import observations, summarize


class PaintedRouteTests(unittest.TestCase):
    def test_new_patterns_are_unseen_and_visible(self):
        old, new = glyph_sets()
        self.assertEqual(len({tuple(x) for x in np.concatenate([old, new])}), 126)
        trials = list(observations(4030000, new))
        for arm in range(3):
            first, second = trials[2*arm:2*arm+2]
            self.assertTrue(np.array_equal(first[2], second[2]))
            self.assertFalse(np.array_equal(first[3], second[3]))

    def test_each_turn_and_arrival_view_matter(self):
        for a, b, cue in itertools.product(range(2), repeat=3):
            truth = (a, b)
            passed, hits, path, view = drive(truth, truth, cue)
            self.assertTrue(passed)
            self.assertEqual(hits, 0)
            self.assertEqual(len(path), 53)
            self.assertIsNotNone(view)
            self.assertEqual(drive(truth, truth, cue, True)[0], cue == 0)
            for wrong in ((1-a, b), (a, 1-b)):
                passed, hits, _, frame = drive(truth, wrong, cue)
                self.assertFalse(passed)
                self.assertEqual(hits, 1)
                self.assertEqual(frame is None, wrong[0] != a)

    def test_counterbalanced_scoring(self):
        fixed = summarize(np.zeros(6, dtype=int))
        np.testing.assert_allclose(fixed[0, 0], [0.5, 0.625, 0.625, 0.375, 0.375, 0.25])
