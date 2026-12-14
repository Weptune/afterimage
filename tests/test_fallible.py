"""Information boundaries and independent small-instance planning checks."""
from itertools import product
import unittest
import numpy as np
import torch

from scripts.fallible_learning import OUT,features,KS,net
from scripts.inspection_tree import tree,actions,prior
from scripts.trust_policy import TrainingModel,value,successor
from scripts.trust_evaluate import execute
from scripts.stuck_reference import Observer
from scripts.inspection_horizon import backup,points


class TestFallible(unittest.TestCase):
    def test_probabilities_after_training(self):
        n,h = np.indices((33,33))
        model = net()
        model.load_state_dict(torch.load(OUT/"agreement-1.pt",weights_only=True,map_location="cpu"))
        with np.load(OUT/"estimates.npz") as bank,torch.no_grad():
            for i,k in enumerate(KS):
                x = features(k,n,np.minimum(n,h))
                got = model(torch.from_numpy(x)).sigmoid().numpy().squeeze(-1)
                np.testing.assert_allclose(got,bank["1"][i],atol=1e-6)

    def test_schedule_exchange_uses_recipient_sensor(self):
        from scripts.trust_timing import replay
        truth = np.array([[0,1],[1,0]])
        honest = np.ones((2,2,4),dtype=bool)
        honest[1,:,0] = False
        # Check first, then only after a truthful no. Choice 1 always stops.
        ask = np.ones((15,12),dtype=bool)
        ask[2] = False
        choice = np.ones((15,13),dtype=int)
        schedule = np.array([[True,True],[True,False]])
        r = replay(2,3,ask,choice,schedule,truth,honest)["receipts"]
        np.testing.assert_array_equal(r[0,:,:,0],[[33,33],[34,0]])
        np.testing.assert_array_equal(r[1,:,:,0],[[33,0],[34,34]])
        np.testing.assert_array_equal(r[:2,:,:,0]>=33,r[2:,:,:,0]>=33)

    def test_independent_unsorted_tree_search(self):
        for k,p,fee in ((2,.9,.03),(3,.5,.03),(4,.1,.10),(3,.68,.03)):
            def brute(mass,d):
                best = max(mass)
                if d:
                    for j in range(k):
                        yes = mass*np.where(np.arange(k)==j,p,1-p)
                        best = max(best,brute(yes,d-1)+brute(mass-yes,d-1)-fee*mass.sum())
                return best
            exact = brute(np.full(k,1/k),3)
            self.assertAlmostEqual(tree(k,round(100*p),round(100*fee),3)[1],exact)
            self.assertAlmostEqual(value(k,round(100*fee),round(100*p),p,3),exact)

    def test_coupled_polarity_proof(self):
        for target in (0,1):
            for checks in product(range(2), repeat=4):
                for honest in product((False,True),repeat=4):
                    a = (np.array(checks)==target)==honest
                    b = (np.array(checks)==1-target)!=honest
                    np.testing.assert_array_equal(a,b)
        n = np.arange(16)
        np.testing.assert_allclose(prior(2,n,n//3),.5)
        self.assertGreater(prior(8,np.array(20),np.array(2)),.85)

    def test_only_paid_observations_enter_policy(self):
        log = []
        def take(rows,q,t):
            log.extend((int(r),int(j),t) for r,j in zip(rows,q))
            return np.zeros_like(q)
        d,r = actions(4,3,np.array([50,50,90]),np.array([False,True,False]),take)
        self.assertEqual((r[0]!=0).sum(),0)
        self.assertEqual((r[1]!=0).sum(),1)
        self.assertEqual(sorted(log),sorted((i,int((r[i,t]-1)//2),t) for i,t in zip(*np.nonzero(r))))
        self.assertTrue((d<4).all())

    def test_known_negative_uses_one_of_four_slots(self):
        log = []
        def take(rows,q,t):
            log.extend((i,t) for i in rows)
            return np.ones_like(q)
        r,_ = execute(4,3,np.array([0,1,2]),np.array([True,True,False]),take)
        self.assertEqual(r[0,0],33)
        self.assertEqual(r[1,0],33)
        self.assertEqual(len(log),int((r!=0).sum())-2)
        self.assertNotIn((0,0),log)
        self.assertTrue((r[:,1:]<=32).all())

    def test_finite_memory_and_exact_return(self):
        s = 1
        for reply in [1,1,1,0,0,1]:
            s = int(successor(s,reply))
        self.assertEqual(s,9)
        with np.load(OUT/"policy.npz") as f:
            q = torch.tensor(f["ask"],dtype=torch.float64)
            a = torch.tensor(np.eye(3)[f["choice"]],dtype=torch.float64)
            env = TrainingModel()
            np.testing.assert_allclose(env.returns(q,a).numpy(),f["train_return"])
            none = torch.zeros_like(a)
            none[:,:,:,1] = 1
            np.testing.assert_allclose(env.returns(0*q,none).numpy(),[.5,.25,.125,.0625]*2)

    def test_observer_uses_only_first_candidate_reply(self):
        obs = Observer(4,3,True)
        b = np.full((3,5),.2)
        r = np.array([[33,2,2,1],[33,2,1,2],[33,1,2,1]])
        updated = obs.update(b,r)
        np.testing.assert_allclose(updated.sum(1),1)
        np.testing.assert_array_equal(updated[0],updated[1])
        self.assertLess(updated[0,3],updated[2,3])
        frozen = Observer(4,3,False).update(b,r)
        np.testing.assert_array_equal(frozen[0],frozen[2])

    def test_two_step_backup(self):
        b = points()
        np.testing.assert_allclose(b.sum(1),1)
        self.assertGreaterEqual(b.min(),0)
        for k in (2,4,8,16):
            obs = Observer(k,3,True)
            first = backup(obs,b,np.zeros((1,5)))
            second = backup(obs,b,first)
            from scripts.stuck_reference import P
            test = obs.branch(b*P,1).max(1)+obs.branch(b*(1-P),1).max(1)-.03
            skip = obs.branch(b,0).max(1)
            np.testing.assert_allclose((second*b).sum(1),np.maximum(test,skip),atol=1e-10)

    def test_unannounced_changes_have_identical_prefixes(self):
        for k in (2,4,8,16):
            with np.load(OUT/f"observer-k{k}-c3.npz") as f:
                for key in ("receipts","actions","guesses"):
                    a = f[key]
                    for a1,a2 in ((0,5),(0,6),(3,7)):
                        np.testing.assert_array_equal(a[:,a1,:,:48],a[:,a2,:,:48])
