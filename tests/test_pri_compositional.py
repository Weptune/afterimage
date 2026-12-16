import itertools
import unittest
import numpy as np
from verifiable_exec import pri_compositional as b
from verifiable_exec.pri_theory import compare, order_losses


class TestTwoCover(unittest.TestCase):
    def test_split_and_occlusion(self):
        splits=[b.kits(s) for s in ("train","val","test")]
        self.assertEqual([len(s) for s in splits],[200,48,72])
        self.assertEqual(len({k.id for ks in splits for k in ks}),320)
        self.assertTrue(all(k.covers in b.SEEN for k in splits[0]))
        for name in ("train","val","test"):
            self.assertEqual(b.occlusion_proofs(name),8*len(b.kits(name)))
        for ks in splits[1:]:
            for pair in b.OPPOSING:
                self.assertEqual(sum(k.covers==pair for k in ks),len(ks)//4)

    def test_oracle_reverses_with_evidence_alone(self):
        read=np.array([[1.,0,0],[0,1.,0]])
        blind=np.array([[0.,0,1],[0,0,1.]])
        c=b.REGIMES["default_cam_on"]
        # Even with a clear window, closed-bay repair costs more. Neutral need not close early.
        self.assertEqual([b.work_losses(x,c).argmin() for x in ([read,blind],[blind,read],[read,read])],[b.DEFER,b.EARLY,b.DEFER])
        zeros=b.REGIMES["cam_off_zerolog"]
        np.testing.assert_allclose(b.work_losses([read,blind],zeros),b.work_losses([blind,read],zeros))

    def test_timeline_and_cost_accounting(self):
        m=np.tile([[0,0,1.],[0,0,1.]],(2,2,1,1))
        for order in b.ORDERS:
            stats, actions=b.execute(order,b.REGIMES["cam_off_zerolog"],[1,1],[2,2],m)
            self.assertLess(actions.index(("seat",1)),actions.index(("seat",2)))
            self.assertEqual(stats["steps"],len(actions)-1)
            self.assertEqual(stats["locks"],order.count(b.LOCK))
            expected=8.8-stats["defects"]*18-stats["reopens"]*2.35-stats["repairs"]*1.4-stats["locks"]*2.15-stats["travel"]*.55
            self.assertAlmostEqual(stats["ret"],expected)

    def test_decision_bound_cut_probability_and_exact_model(self):
        rng=np.random.default_rng(711)
        for _ in range(100):
            a=rng.dirichlet([.5]*3,(2,2))
            f=rng.dirichlet([.5]*3,(2,2))
            for cfg in b.REGIMES.values():
                p=rng.random()
                hazard=rng.random()
                error,bound,regret,*_=compare(a,f,cfg,p,hazard)
                self.assertLessEqual(regret,bound+1e-9)
                self.assertAlmostEqual(compare(a,a,cfg,p,hazard)[2],0)
                self.assertAlmostEqual(compare(a,f,cfg,p,0)[2],0)
                l,_=order_losses(a,cfg,p,hazard)
                self.assertEqual(l.argmin()==2,cfg[2]<min(l[:2]))
