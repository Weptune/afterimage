"""Exact checks of the four-door problems and the simulator that renders them."""
import unittest
from collections import Counter
from fractions import Fraction as F
from itertools import combinations, permutations, product

import numpy as np

from afterimage.fourdoor import (ALL, EVEN, HIDDEN, N, ROTATIONS, Case, Layout, apply_move, build, compose,
                                 moves_for, parity)
from afterimage.fourdoor_tasks import (ORDERS, PARITY_FOLDS, audit_group, completions, cyclic_arrangement,
                                       flagship_example, optimal_success, passive_held, passive_sextet,
                                       passive_target, passive_universe, posterior, tables)


class Moves(unittest.TestCase):
    def test_every_law_element_is_realised_by_simulator_operations(self):
        for kind, law in (("swap", ALL), ("rot", ROTATIONS)):
            for g in law:
                ops = moves_for(g, kind, HIDDEN)
                self.assertEqual(len(ops), HIDDEN)
                for e in ALL:
                    d = e
                    for m in ops:
                        d = apply_move(d, m)
                    self.assertEqual(d, compose(e, g))

    def test_even_permutations_use_an_even_number_of_exchanges(self):
        self.assertEqual(len(EVEN), 12)
        for g in EVEN:
            swaps = sum(m[0] == "swap" for m in moves_for(g, "swap", HIDDEN))
            self.assertEqual(swaps % 2, 0)
        kinds = Counter(sum(g[i] != i for i in range(N)) for g in EVEN)
        self.assertEqual(kinds, Counter({0: 1, 3: 8, 4: 3}))       # identity, 3-cycles, double swaps


class Passive(unittest.TestCase):
    def test_counts(self):
        u = passive_universe()
        self.assertEqual(len(u), 384)
        self.assertEqual(sum(f == j for _, f, j, _ in u), 96)
        self.assertEqual(sum(f != j for _, f, j, _ in u), 288)

    def test_sextets_three_answers_each_twice(self):
        change = keep = 0
        for f, j, k in product(range(N), repeat=3):
            targets = [passive_target(o, f, j, k) for o in ORDERS]
            if f == j:
                self.assertEqual(targets, [k] * 6)
                continue
            self.assertEqual(Counter(targets), Counter({i: 2 for i in range(N) if i != k}))
            for a, b in combinations(targets, 2):
                change += a != b
                keep += a == b
        self.assertEqual((change, keep), (48 * 12, 48 * 3))

    def test_per_bay_odds_are_a_quarter(self):
        for o in ORDERS:
            rows = [compose(cyclic_arrangement(o, 0), g) for g in ROTATIONS]
            for b in range(N):
                self.assertEqual(Counter(r[b] for r in rows), Counter({i: 1 for i in range(N)}))

    def test_folds(self):
        for fold in range(6):
            held = [(o, f, j, k) for o, f, j, k in passive_universe() if passive_held(fold, f, j)]
            self.assertEqual(len(held), 48)
            self.assertEqual({(f, j) for _, f, j, _ in held}.__len__(), 2)      # both directions
            seen = [(o, f, j, k) for o, f, j, k in passive_universe() if not passive_held(fold, f, j)]
            self.assertEqual(len(seen), 336)
            self.assertEqual({(j - f) % N for _, f, j, _ in seen if f != j}, {1, 2, 3})

    def test_sextet_uses_physical_offsets_and_shares_late_evidence(self):
        g = passive_sextet(0, 2, 1, 0, (3, 1, 0, 2))
        self.assertEqual(len(g.cases), 6)
        for c in g.cases:
            self.assertEqual(c.photos, ((2, 1),))
            self.assertEqual(c.jammed, passive_target(c.early, 0, 2, 1))
        a = audit_group(Layout.from_seed(5), g)
        self.assertTrue(all(t < 7 for t in a["frames_differ"]))

    def test_compact_order_oracle_equals_24_state_oracle(self):
        for o, f, j, k in passive_universe():
            p = posterior([cyclic_arrangement(o, 0)], "rotation", f, [(j, k)])
            self.assertEqual(p, {passive_target(o, f, j, k): 1})


class Parity(unittest.TestCase):
    even = [a for a in ALL if parity(a) == 0]
    odd = [a for a in ALL if parity(a) == 1]

    def test_singleton_and_pair_tables_agree(self):
        for order in (1, 2):
            self.assertEqual(tables(self.even, order), tables(self.odd, order))
        self.assertNotEqual(tables(self.even, 3), tables(self.odd, 3))

    def test_optimal_success_with_and_without_the_relation(self):
        hist = [(0, 1, 2, 3), (0, 1, 3, 2)]
        for f, j, l in permutations(range(N), 3):
            for photos, full, pairs in (((), F(1, 4), F(1, 4)), ((j,), F(1, 3), F(1, 3)), ((j, l), F(1), F(1, 2))):
                self.assertEqual(optimal_success(hist, lambda e: e, "even", f, photos), full)
                self.assertEqual(optimal_success(hist, lambda e: parity(e), "even", f, photos), full)
                self.assertEqual(optimal_success(hist, lambda e: "pair tables", "even", f, photos), pairs)
                self.assertEqual(optimal_success(hist, lambda e: e, "all", f, photos), pairs)

    def test_each_parity_completes_exactly_one_way(self):
        for f, j, l in permutations(range(N), 3):
            for k, m in permutations(range(N), 2):
                comp = completions(f, ((j, k), (l, m)))
                self.assertEqual(sorted(parity(a) for a in comp), [0, 1])
                self.assertNotEqual(comp[0][f], comp[1][f])

    def test_flagship_example(self):
        g = flagship_example()
        a, b = g.cases
        self.assertEqual(a.at_fault, (0, 1, 2, 3))                         # ABCD, no identity move
        self.assertEqual(b.at_fault, (3, 1, 2, 0))                         # DBCA
        self.assertEqual((parity(a.early), parity(b.early)), (0, 1))
        self.assertEqual((a.jammed, b.jammed), (0, 3))                     # A or D
        self.assertEqual((a.repair_bay, b.repair_bay), (1, 2))             # reveal BADC
        audit = audit_group(Layout.from_seed(11), g)
        self.assertTrue(audit["frames_differ"] and max(audit["frames_differ"]) < 7)

    def test_folds_keep_components_seen(self):
        combos = {(f, frozenset(p)) for f in range(N) for p in combinations([b for b in range(N) if b != f], 2)}
        self.assertEqual(set().union(*PARITY_FOLDS), combos)
        for fold in PARITY_FOLDS:
            seen = combos - fold
            self.assertEqual({f for f, _ in seen}, set(range(N)))
            self.assertEqual({p for _, p in seen}, {frozenset(p) for p in combinations(range(N), 2)})


class NDoor(unittest.TestCase):
    def test_alternating_classes_share_all_tables_below_n_minus_one(self):
        for n in range(3, 7):
            perms = list(permutations(range(n)))
            even = [p for p in perms if parity(p) == 0]
            odd = [p for p in perms if parity(p) == 1]
            for order in range(1, n - 1):
                ce, co = Counter(), Counter()
                for p in even:
                    for pos in permutations(range(n), order):
                        ce[(pos, tuple(p[i] for i in pos))] += 1
                for p in odd:
                    for pos in permutations(range(n), order):
                        co[(pos, tuple(p[i] for i in pos))] += 1
                self.assertEqual(ce, co, (n, order))


class Companion(unittest.TestCase):
    def test_companion_script_agrees(self):
        import io, contextlib
        from tests.reference import check_puzzles_companion as c
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            c.passive(); c.two_photos(); c.active(); c.noisy()
        self.assertIn("1/4, 1/3, 1.", out.getvalue())


class Rendering(unittest.TestCase):
    def test_timing_does_not_change_appearance(self):
        a, b = Layout.from_seed(9, timing=(0, 1)), Layout.from_seed(9, timing=(1, 2))
        self.assertEqual((a.hues, a.patterns, a.palette), (b.hues, b.patterns, b.palette))

    def test_signs_are_distinct_and_the_repair_outcome_is_visible(self):
        g = flagship_example()
        lay = Layout.from_seed(3)
        c = g.cases[0]
        good, bad = build(lay, c, c.repair_bay), build(lay, c, (c.repair_bay + 1) % N)
        self.assertTrue(good.success and not bad.success)
        t = good.timeline.decision + 1
        self.assertTrue(np.any(good.targets[t] != bad.targets[t]))
        tl = good.timeline
        early = good.targets[tl.view + 1]
        self.assertEqual(len({tuple(lay.sign(i)[64]) for i in range(N)}), N)
        self.assertGreater(len(np.unique(early.reshape(-1, 3), axis=0)), 8)


if __name__ == "__main__":
    unittest.main()


class CosetPrinciple(unittest.TestCase):
    """After uniform hidden motion by a group G, the belief depends on the early belief only through
    its mass on each coset eG; the number of cosets is 24/|G|."""

    def test_belief_after_motion_is_coset_mass(self):
        import random
        from afterimage.fourdoor_active import ROUTES, WHEELS, arrangement
        rot = list(ROTATIONS)
        groups = {"C4": rot, "A4": list(EVEN), "S4": list(ALL)}
        rng = random.Random(0)
        for name, G in groups.items():
            cosets = {frozenset(compose(e, g) for g in G) for e in ALL}
            self.assertEqual(len(cosets), 24 // len(G))
            for _ in range(20):
                w = [rng.random() for _ in ALL]
                prior = {e: x / sum(w) for e, x in zip(ALL, w)}
                after = Counter()
                for e, p in prior.items():
                    for g in G:
                        after[compose(e, g)] += p / len(G)
                for a in ALL:
                    coset = next(c for c in cosets if a in c)
                    self.assertAlmostEqual(after[a], sum(prior[e] for e in coset) / len(G))
        # Active task: the arrangements reachable from a route form a coset of the wheel group,
        # and there are exactly three such sets, one per opposite-bay pairing.
        sets = {frozenset(arrangement(r, w) for w in WHEELS) for r in ROUTES}
        self.assertEqual(len(sets), 3)
