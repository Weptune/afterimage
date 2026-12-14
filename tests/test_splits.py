import unittest

from afterimage import splits
from afterimage.splits import AllocationError, NAMESPACES, STREAM_SIZE, allocate, allocate_range, check, legacy_seed


class SplitTests(unittest.TestCase):
    def test_new_namespaces_do_not_overlap_anything(self):
        spaces = sorted(NAMESPACES.values(), key=lambda n: n.start)
        for a, b in zip(spaces, spaces[1:]):
            self.assertLessEqual(a.stop, b.start, f"{a.name} overlaps {b.name}")

    def test_boundaries(self):
        ns = NAMESPACES["carousel/dev"]
        self.assertEqual(allocate("carousel/dev", 0), ns.start)
        self.assertEqual(allocate("carousel/dev", ns.stop - ns.start - 1), ns.stop - 1)
        with self.assertRaises(AllocationError):
            allocate("carousel/dev", ns.stop - ns.start)
        with self.assertRaises(AllocationError):
            allocate("carousel/dev", -1)

    def test_streams_are_disjoint_and_bounded(self):
        a = set(allocate_range("carousel/train", 1000, stream=0))
        b = set(allocate_range("carousel/train", 1000, stream=1))
        self.assertFalse(a & b)
        self.assertEqual(allocate("carousel/train", STREAM_SIZE - 1, stream=9), 29_999_999)
        with self.assertRaises(AllocationError):
            allocate("carousel/train", STREAM_SIZE, stream=0)      # would spill into stream 1
        with self.assertRaises(AllocationError):
            allocate("carousel/train", 0, stream=10)

    def test_oversized_budget_fails_before_generating(self):
        # 6,000 updates x 16 episodes fits one stream; 70,000 x 16 does not.
        self.assertEqual(len(allocate_range("carousel/train", 6000 * 16)), 96_000)
        with self.assertRaises(AllocationError):
            allocate_range("carousel/train", 70_000 * 16)

    def test_resuming_reproduces_the_same_seeds(self):
        first = allocate_range("carousel/train", 50, stream=3, offset=0)
        resumed = allocate_range("carousel/train", 25, stream=3, offset=25)
        self.assertEqual(first[25:], resumed)

    def test_reserved_and_historical_refused(self):
        for name in ("reserved/latch_confirmatory", "reserved/carousel_confirmatory", "reserved/historical_C"):
            with self.assertRaises(AllocationError):
                allocate(name, 0)
        with self.assertRaises(AllocationError):
            allocate("latch/dev", 0)
        for seed in (7_900_000, 7_999_999, 90_000_000, 4_000_123):
            with self.assertRaises(AllocationError):
                check(seed)
        self.assertEqual(check(7_899_999), 7_899_999)

    def test_legacy_reproducer_matches_history_and_flags_collisions(self):
        self.assertEqual(legacy_seed("latch_curriculum", seed=1729, step=1), (7_000_001, "latch/train_stream"))
        self.assertEqual(legacy_seed("latch_curriculum", seed=1730, step=1)[1], "latch/dev")
        self.assertEqual(legacy_seed("latch_curriculum", seed=1731, step=1)[1], "latch/tuning")
        with self.assertRaises(AllocationError):
            legacy_seed("latch_curriculum", seed=1738, step=1)        # would land in the reserved range
        self.assertEqual(legacy_seed("carousel_train", seed=1729, step=5999, batch=16, item=15),
                         (7_495_999, "carousel/train_v1"))
        self.assertEqual(legacy_seed("carousel_train", seed=1729, step=6250, batch=16)[1], "latch/readers")

    def test_historical_runs_stayed_in_their_namespaces(self):
        # The archived seed-1729 runs: curriculum steps 1..6000, carousel steps 1..6000 at batch 16.
        for step in (1, 6000):
            self.assertEqual(legacy_seed("latch_curriculum", seed=1729, step=step)[1], "latch/train_stream")
            for item in (0, 15):
                self.assertEqual(legacy_seed("carousel_train", seed=1729, step=step, batch=16, item=item)[1],
                                 "carousel/train_v1")


if __name__ == "__main__":
    unittest.main()


class NewNamespaces(unittest.TestCase):
    def test_fourdoor_namespaces_are_disjoint_and_reserved_is_sealed(self):
        from afterimage.splits import NAMESPACES, AllocationError, allocate
        spans = sorted((ns.start, ns.stop, ns.name) for ns in NAMESPACES.values())
        for (a0, a1, an), (b0, b1, bn) in zip(spans, spans[1:]):
            self.assertLessEqual(a1, b0, (an, bn))
        with self.assertRaises(AllocationError):
            allocate("reserved/fourdoor_confirmatory", 0)
        self.assertEqual(allocate("fourdoor/train", 5, stream=2), 102_000_005)
        self.assertEqual(allocate("active/dev", 0), 130_000_000)
