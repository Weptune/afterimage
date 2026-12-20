"""Algebra, intervention and experiment checks for the ranking audit."""
import json
import unittest

import numpy as np
import torch

from afterimage_wm.audit_rank_gradients import stats
from afterimage_wm.fit_one_pair import OUT, assess, reciprocal, digest


class AuditTest(unittest.TestCase):
    def test_reciprocal_and_margins(self):
        y = np.array([[False,True,False,True], [True,False,False,True]])
        shots = reciprocal(y, np.array([-1.,0.,2.,3.]))
        self.assertEqual(shots,[1,0])
        s = torch.tensor([[1.,4.,3.,0.],[7.,2.,0.,1.]])
        m = assess(s,y,shots)
        self.assertEqual(m["world_margin"],[2.,6.])
        self.assertEqual(m["aim_margin"],[3.,5.])
        self.assertEqual(m["other"]["success"],[False,True])
        with self.assertRaises(ValueError):
            reciprocal(y & False,np.arange(4))

    def test_sum_and_cancellation(self):
        a, b = torch.tensor([1.,0.]), torch.tensor([-1.,.01])
        d = stats(dict(winner=a,loser=b,rank=a+b,combined=-(a+b)))
        self.assertAlmostEqual(d["rank_retained"], .01/(1+np.sqrt(1.0001)))
        self.assertAlmostEqual(d["cosine"]["combined"],-1.)
        self.assertAlmostEqual(d["rank_retained"],d["separate_retained"])

    @unittest.skipUnless((OUT/"signal.json").exists(),"needs saved single-pair runs")
    def test_pair_replay(self):
        for name in ("pair","control"):
            info = json.loads((OUT/name/"pair.json").read_text())
            other = json.loads((OUT/"pair/pair.json").read_text())
            self.assertEqual(info["start"], other["start"])
            self.assertEqual(info["shots"], other["shots"])
            for mode, m in info["modes"].items():
                self.assertEqual(digest(OUT/name/f"pair_{mode}.pt"),m["sha256"])
                logs = m["history"]
                self.assertEqual(len(logs),101)
                np.testing.assert_allclose(logs[0]["logits"],other["modes"][mode]["history"][0]["logits"],
                                           atol=.0002,rtol=.0001)
                for row in logs:
                    a,b = np.asarray(row["logits"])
                    loss = np.logaddexp(0,[b[0]-a[0],a[1]-b[1]]).mean()
                    self.assertAlmostEqual(row["loss"],loss,places=5)
                    if "test" in row:
                        np.testing.assert_allclose(row["test"]["pair_logits"],row["logits"],atol=.002,rtol=.001)

    @unittest.skipUnless((OUT/"audit64/summary.json").exists(),"needs frozen audit")
    def test_graph_and_summary(self):
        summary = json.loads((OUT/"audit64/summary.json").read_text())
        rows = json.loads((OUT/"audit64/batches.json").read_text())
        self.assertEqual((len(rows),sum(r["count"] for r in rows)),(29,68))
        self.assertEqual(sum(bool(r["count"]) for r in rows),summary["active"])
        for r in rows:
            if r["count"]:
                self.assertIsNone(r["taps"]["router_scores"])
                self.assertEqual(r["groups"]["router"]["norms"]["rank"],0.)
                for g in r["groups"].values():
                    for c in g.get("cosine",{}).values():
                        self.assertLessEqual(abs(c),1+1e-9)
                    self.assertLessEqual(abs(g.get("side_cosine",0)),1+1e-9)


if __name__ == "__main__":
    unittest.main()
