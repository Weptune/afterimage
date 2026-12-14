import collections
import unittest

from afterimage.carousel_doors import cyclic_rule, jammed_posterior, layout_range, libraries
from afterimage.carousel_folds import ELEMENTARY, displacement, held_out, split
from afterimage.carousel_pairs import opposite_pairs
from afterimage.splits import allocate


class FoldTests(unittest.TestCase):
    def test_counts(self):
        decisive_tested = collections.Counter()
        for fold in range(3):
            train, test = split(fold)
            self.assertEqual(len(test), 12)
            self.assertEqual(len(train), 42)
            self.assertTrue(all(f != j for _, f, j, _ in test))
            self.assertEqual(sum(f == j for _, f, j, _ in train), 18)    # every easy case trains
            for c in test:
                decisive_tested[c] += 1
        self.assertEqual(len(decisive_tested), 36)
        self.assertEqual(set(decisive_tested.values()), {1})

    def test_balance_and_support(self):
        for fold in range(3):
            train, test = split(fold)
            self.assertEqual(collections.Counter(s for s, *_ in test), {1: 6, -1: 6})
            self.assertEqual(collections.Counter(k for *_, k in test), {0: 4, 1: 4, 2: 4})
            answers = collections.Counter(cyclic_rule(s, f, (j, k)) for s, f, j, k in test)
            self.assertEqual(answers, {0: 4, 1: 4, 2: 4})
            train_sd = {(s, displacement(f, j)) for s, f, j, _ in train if f != j}
            for s, f, j, k in test:
                self.assertIn((s, displacement(f, j)), train_sd)          # the operation was trained
                self.assertTrue(any(kk == k for *_, kk in train))
                # no held-out case leaks through the opposite orientation of the same bays
                self.assertTrue(held_out(fold, -s, f, j))

    def test_pairs_held_out_together_and_episode_counts(self):
        _, dev = libraries()
        layouts = [allocate("carousel/dev", i) for i in range(24)]
        for fold in range(3):
            episodes = pairs = 0
            for seed in layouts:
                for p in opposite_pairs(seed):
                    ha = held_out(fold, p.a.order, p.a.fault_bay, p.a.clue_bay)
                    hb = held_out(fold, p.b.order, p.b.fault_bay, p.b.clue_bay)
                    self.assertEqual(ha, hb)
                    if ha:
                        pairs += 1
                        episodes += 2
            self.assertEqual((pairs, episodes), (144, 288))

    def test_exact_reference_agrees_on_every_case(self):
        for s, f, j, k in ELEMENTARY:
            post = jammed_posterior(s, f, (j, k))
            self.assertEqual(int(post.argmax()), cyclic_rule(s, f, (j, k)))
            self.assertEqual(post.max(), 1.0)


if __name__ == "__main__":
    unittest.main()
