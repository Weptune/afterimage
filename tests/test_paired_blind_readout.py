import unittest

from scripts.paired_blind_readout import summarize_pairs


def pair(pa, pb, ya, yb):
    return {"a": {"p": pa, "truth": ya}, "b": {"p": pb, "truth": yb}}


class MatchedActionScores(unittest.TestCase):
    def test_reversal_ties_and_concordant_pairs(self):
        rows = [pair(.8, .3, 1, 0), pair(.9, .2, 0, 1),
                pair(.4, .4, 0, 1), pair(.5, .3, 1, 1)]
        result = summarize_pairs(rows)
        self.assertEqual(result["discordant"], 3)
        self.assertEqual(result["fraction_correct"]["mean"], .5)
        def loss(p, y):
            return (p - y) ** 2
        total = 0
        for row in rows:
            a, b = row["a"], row["b"]
            total += loss(a["p"], b["truth"]) + loss(b["p"], a["truth"])
            total -= loss(a["p"], a["truth"]) + loss(b["p"], b["truth"])
        self.assertAlmostEqual(result["paired_brier_gain"]["mean"], total / (2 * len(rows)))

    def test_no_discordant_labels(self):
        result = summarize_pairs([pair(.8, .2, 0, 0)])
        self.assertIsNone(result["fraction_correct"]["mean"])
        self.assertEqual(result["paired_brier_gain"]["ci95"], [0, 0])
