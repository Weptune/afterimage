from itertools import product
import unittest

import numpy as np

from afterimage.carousel_doors import (ORDERS, PERMUTATIONS, Case, arrangement, build, compatible_worlds, cyclic_rule,
                                       jammed_posterior, layout_range, libraries, marginal_updater, repair_outcome)


class CarouselLogicTests(unittest.TestCase):
    def test_brief_table(self):
        # Flash at bay 2, photograph: bay 1 held A.
        self.assertEqual(int(np.argmax(jammed_posterior(+1, 2, (1, 0)))), 1)   # B
        self.assertEqual(int(np.argmax(jammed_posterior(-1, 2, (1, 0)))), 2)   # C
        for s in ORDERS:
            self.assertTrue(np.allclose(jammed_posterior(s, 2), 1 / 3))

    def test_formula_matches_enumeration_on_all_54_cases(self):
        for s, f, j, k in product(ORDERS, range(3), range(3), range(3)):
            post = jammed_posterior(s, f, (j, k))
            self.assertEqual(post.max(), 1.0)
            self.assertEqual(int(np.argmax(post)), cyclic_rule(s, f, (j, k)))

    def test_reference_responds_to_a_wrong_clue(self):
        # Forcing a different photographed identity must change the answer on decisive cases.
        for s, f, j in product(ORDERS, range(3), range(3)):
            answers = {cyclic_rule(s, f, (j, k)) for k in range(3)}
            self.assertEqual(len(answers), 3)

    def test_marginal_updater_cannot_tell_the_orders_apart(self):
        for f, j, k in product(range(3), range(3), range(3)):
            m = marginal_updater(f, (j, k))
            if f == j:
                self.assertAlmostEqual(m[k], 1.0)
            else:
                self.assertAlmostEqual(m[k], 0.0)
                self.assertTrue(np.allclose(np.delete(m, k), 0.5))

    def test_single_evidence_never_identifies(self):
        for s in ORDERS:
            self.assertEqual(len(compatible_worlds(order=s)), 3)
        for j, k in product(range(3), range(3)):
            self.assertEqual(len(compatible_worlds(clue=(j, k))), 2)       # one world per order


class CarouselRenderTests(unittest.TestCase):
    def test_opposite_orders_same_photo_pair(self):
        _, library = libraries()
        layout = layout_range(7_300_000, 1, library)[0]
        now = (2, 0, 1)
        cases = []
        for s in ORDERS:
            r = (0 - s * 1) % 3
            turn = [d for d in range(3) if arrangement(0, s)[d] == arrangement(r, s)[0]][0]
            c0 = Case(s, 0, turn, 2, 1, (0, 1, 2))
            cases.append(Case(s, 0, turn, 2, 1, tuple(c0.at_fault.index(now[i]) for i in range(3))))
        a, b = (build(layout, c, "repair_0") for c in cases)
        diff = np.where(np.any(a.inputs != b.inputs, axis=(1, 2, 3)))[0]
        self.assertTrue(len(diff) > 0 and diff.max() < layout.shutter)
        self.assertEqual(cases[0].clue, cases[1].clue)
        self.assertNotEqual(cases[0].jammed, cases[1].jammed)
        self.assertNotEqual(cases[0].repair_bay, cases[1].repair_bay)
        for c in cases:
            self.assertTrue(repair_outcome(layout, c, c.repair_bay)["repaired"])
            for bay in range(3):
                e = build(layout, c, f"repair_{bay}")
                repaired = np.any(np.all(e.targets[layout.outcome] == (40, 220, 90), axis=-1))
                self.assertEqual(bool(repaired), bay == c.repair_bay)

    def test_actions_do_not_depend_on_the_case(self):
        _, library = libraries()
        layout = layout_range(7_300_000, 1, library)[0]
        seen = set()
        for s, f, j in product(ORDERS, range(3), range(3)):
            e = build(layout, Case(s, 0, 1, f, j, PERMUTATIONS[f]), "repair_1")
            seen.add(e.actions.tobytes() + e.visible.tobytes())
        self.assertEqual(len(seen), 1)


if __name__ == "__main__":
    unittest.main()
