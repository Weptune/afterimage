import collections
import unittest

from afterimage.carousel_doors import layout_range, libraries
from afterimage.carousel_pairs import audit, nuisance_pairs, opposite_pairs, photo_pairs
from afterimage.splits import allocate


class CarouselPairTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, dev = libraries()
        cls.layouts = [layout_range(allocate("carousel/dev", i), 1, dev, "fixed")[0] for i in range(2)]

    def test_opposite_pairs_cover_every_elementary_case_once(self):
        for layout in self.layouts:
            pairs = opposite_pairs(layout.seed)
            self.assertEqual(sum(p.decisive for p in pairs), 18)
            self.assertEqual(sum(not p.decisive for p in pairs), 9)
            cases = collections.Counter()
            for p in pairs:
                for c in (p.a, p.b):
                    cases[(c.order, c.fault_bay, c.clue_bay, c.clue[1])] += 1
            self.assertEqual(len(cases), 54)
            self.assertEqual(set(cases.values()), {1})
            dec = [p for p in pairs if p.decisive]
            self.assertEqual(set(collections.Counter(p.now for p in dec).values()), {3})
            self.assertEqual(set(collections.Counter(p.start for p in dec).values()), {6})
            self.assertEqual(len({p.branch_id(w) for p in pairs for w in "ab"}), 54)

    def test_opposite_pairs_change_answer_only_on_decisive_cases(self):
        for p in opposite_pairs(self.layouts[0].seed):
            self.assertEqual(p.a.now, p.b.now)
            self.assertEqual(p.a.clue, p.b.clue)
            self.assertEqual(p.a.start, p.b.start)
            self.assertEqual(p.a.jammed != p.b.jammed, p.decisive)
            self.assertEqual(p.a.repair_bay != p.b.repair_bay, p.decisive)

    def test_pair_ids_unique_in_every_family(self):
        for fam in (opposite_pairs, photo_pairs, nuisance_pairs):
            for layout in self.layouts:
                pairs = fam(layout.seed)
                self.assertEqual(len({p.id for p in pairs}), len(pairs))

    def test_pixel_audit_all_families(self):
        layout = self.layouts[1]
        for fam in (opposite_pairs, photo_pairs, nuisance_pairs):
            for p in fam(layout.seed)[:6]:
                facts, _ = audit(layout, p)
                if p.family in ("opposite", "nuisance"):
                    self.assertEqual(facts["late_identical"], 1)


if __name__ == "__main__":
    unittest.main()
