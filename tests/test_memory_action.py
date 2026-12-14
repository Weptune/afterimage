import unittest
from fractions import Fraction as F
from itertools import permutations
from collections import Counter

import numpy as np
from scripts import future_memory as m
from scripts import active_matched as a
from afterimage.fourdoor_active import WHEELS, apply_swaps, role, pairing, PAIRINGS


class Memory(unittest.TestCase):
    def test_limits(self):
        for regime, expected in (("fixed", [F(3,4), F(63,80), F(33,40), F(33,40)]),
                                 ("variable", [F(13,20), F(3,4), F(31,40), F(63,80)])):
            table = m.distribution(regime)
            for k, acc in enumerate(expected, start=1):
                bound, encoder, decoder = m.fit(table,k)
                self.assertEqual(bound, acc)
                self.assertEqual(m.evaluate(table,encoder,decoder)[0], acc)
                self.assertLessEqual(len(set(encoder)), k)
        self.assertEqual(len(list(m.codebook(4))),15)
        self.assertEqual(m.frontier(), [(F(13,20),F(7,10)),(F(63,80),F(3,5))])

    def test_paired_sampling(self):
        def early(regime):
            out = Counter()
            for (x,j,y), n in m.sample(2, regime).items():
                out[x,y] += n
            return out
        self.assertEqual(early("fixed"),early("variable"))

    def test_message_is_chosen_before_the_clue(self):
        for regime, required in (("fixed",3), ("variable",4)):
            t = m.distribution(regime)
            profiles = {tuple(t[x,j,1] > t[x,j,0] for j in range(2*len(m.REGIMES[regime])))
                        for x in range(4)}
            self.assertEqual(len(profiles),required)


class Inspection(unittest.TestCase):
    def test_complete_and_balanced(self):
        for d,n in enumerate([384,2304,11520]):
            cases = list(a.histories(d))
            self.assertEqual(len(set(cases)),n)
            counts = Counter()
            self.assertEqual(set(x[1] for x in cases),set(permutations(a.SWAPS,d)))
            for start, changes, f, offer in cases:
                route = apply_swaps(start,changes)
                self.assertIn(pairing(route),PAIRINGS)
                which = [role(route,f,b) for b in offer]
                self.assertCountEqual(which,["neighbour","opposite"])
                counts[changes,f,offer,which.index("opposite")] += 1
            self.assertEqual(set(counts.values()),{8})
            for l,r in zip(cases[::2],cases[1::2]):
                self.assertEqual(l[1:],r[1:])
                self.assertNotEqual(l[0],r[0])

    def test_values_and_corruption(self):
        _, fs, slots = a.features([0])
        p = np.zeros((len(fs),2,4,4))
        for w in WHEELS:
            w = np.array(w)
            p[np.arange(len(fs))[:,None],np.arange(2),w[slots],w[fs,None]] += .5
        self.assertAlmostEqual(a.score(p,fs,slots,.1)["net"],.9)
        self.assertEqual(a.score(p,fs,slots,.8)["commits"],len(fs))
        blind = (p[::2]+p[1::2]).repeat(2,0)/2
        v = a.score(blind,fs,slots,.1)
        self.assertEqual(v["both"],0)
        self.assertAlmostEqual(v["net"],.4)
        self.assertAlmostEqual(v["oracle_repair"],.65)
        with self.assertRaises(AssertionError):
            a.score(2*p,fs,slots,.1)
        with self.assertRaises(AssertionError):
            a.score(p,fs,slots[::-1]*0,.1)
