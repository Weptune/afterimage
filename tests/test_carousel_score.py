import csv
import json
import random
import tempfile
import unittest
from pathlib import Path

from afterimage.carousel_folds import displacement, held_out
from afterimage.carousel_pairs import nuisance_pairs, opposite_pairs, photo_pairs
from scripts.carousel_score import RowError, score


def synthetic_rows(layouts=(30_000_000, 30_000_001), correct=lambda c: True):
    rows = []
    for lay in layouts:
        for fam in (opposite_pairs, photo_pairs, nuisance_pairs):
            for pair in fam(lay):
                for which, c in (("a", pair.a), ("b", pair.b)):
                    rep = c.repair_bay if correct(c) else (c.repair_bay + 1) % 3
                    jam = c.jammed if correct(c) else (c.jammed + 1) % 3
                    pr = [0.1, 0.1, 0.1]
                    pr[rep] = 0.8
                    pj = [0.1, 0.1, 0.1]
                    pj[jam] = 0.8
                    rows.append(dict(checkpoint="m", branch=pair.branch_id(which), pair=pair.id, family=pair.family,
                                     which=which, layout=lay, order=c.order, start=c.start, turn=c.turn,
                                     fault_bay=c.fault_bay, clue_bay=c.clue_bay, clue_id=c.clue[1],
                                     displacement=displacement(c.fault_bay, c.clue_bay), now="".join(map(str, c.now)),
                                     decisive=int(c.fault_bay != c.clue_bay), jammed=c.jammed, repair_bay=c.repair_bay,
                                     held_legacy=int(held_out("legacy", c.order, c.fault_bay, c.clue_bay)),
                                     **{f"held_fold{k}": int(held_out(k, c.order, c.fault_bay, c.clue_bay)) for k in range(3)},
                                     p_repair=json.dumps(pr), p_jammed=json.dumps(pj), repair_choice=rep, jammed_choice=jam,
                                     repair_correct=int(rep == c.repair_bay), identity_correct=int(jam == c.jammed)))
    return rows


def write(rows, path):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


class ScorerTests(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.rows = synthetic_rows()

    def scored(self, rows):
        path = self.dir / f"{random.random()}.csv"
        write(rows, path)
        return score(path)

    def test_perfect_predictor_and_shuffle_invariance(self):
        s = self.scored(self.rows)["m"]["all"]
        self.assertEqual(s["opposite_decisive_both_repair"]["mean"], 1.0)
        self.assertEqual(s["opposite_decisive_both_repair"]["n"], 36)
        self.assertEqual(s["photos_both_repair"]["n"], 24)
        self.assertEqual(s["nuisance_consistent"]["n"], 36)
        shuffled = list(self.rows)
        random.Random(3).shuffle(shuffled)
        self.assertEqual(self.scored(shuffled), self.scored(self.rows))

    def test_order_ignoring_predictor_gets_no_decisive_pair(self):
        # Answer as if the order were always +1: right on exactly one member of every decisive pair.
        rows = synthetic_rows(correct=lambda c: c.order == 1 or c.fault_bay == c.clue_bay)
        s = self.scored(rows)["m"]["all"]
        self.assertEqual(s["opposite_decisive_both_repair"]["mean"], 0.0)
        self.assertEqual(s["repair_opposite_decisive"]["mean"], 0.5)

    def test_tampering_is_rejected(self):
        def tampered(fn):
            rows = [dict(r) for r in self.rows]
            fn(rows)
            with self.assertRaises(RowError):
                self.scored(rows)
        tampered(lambda rows: rows.append(dict(rows[0])))                                     # duplicate
        tampered(lambda rows: rows.pop(0))                                                     # incomplete pair
        tampered(lambda rows: rows[0].update(jammed=(int(rows[0]["jammed"]) + 1) % 3))         # altered label
        tampered(lambda rows: rows[0].update(held_fold0=1 - int(rows[0]["held_fold0"])))        # wrong fold flag
        tampered(lambda rows: rows[0].update(p_repair=json.dumps([0.7, 0.7, -0.4])))           # invalid probability
        tampered(lambda rows: rows[0].update(repair_correct=1 - int(rows[0]["repair_correct"])))
        tampered(lambda rows: rows[1].update(now="210" if rows[1]["now"] != "210" else "012"))  # late evidence differs


if __name__ == "__main__":
    unittest.main()
