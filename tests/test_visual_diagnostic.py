"""Information boundaries, counterfactuals and independent policy checks."""
import unittest
import numpy as np
import torch
from scripts.visual_diagnostic import (OUT,Predictor,PairPredictor,SkipPredictor,
    sprites,frame,patches,sample)
from scripts.diagnostic_search import (boards,worlds,paint,predictions,visible_options,
    ALL,CODES,MAP,POW,solve,evaluate)
from scripts.check_visual_diagnostic import score,audit


class Diagnostic(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.data = boards(6)
        cls.d = dict(cls.data,**worlds(cls.data))

    def test_visually_disjoint(self):
        codes = [{tuple(tile[0,0,4,1:10,0]) for tile in sprites(dev)} for dev in (False,True)]
        self.assertEqual(list(map(len,codes)),[84,42])
        self.assertFalse(codes[0]&codes[1])
        audit(self.d)

    def test_target_hidden_during_sampling(self):
        bank = torch.tensor(sprites(False))
        rgb,y,reply,seen = sample(bank,torch.Generator().manual_seed(555),1024)
        self.assertTrue(torch.equal(frame(patches(rgb)),rgb))
        x = patches(rgb)
        glyph = x[:,:,4,1:10,0]
        match = (glyph[:,1:]==glyph[:,:1]).all(-1)
        self.assertTrue((match.sum(1)==2).all())
        self.assertTrue(match[torch.arange(len(y)),y].all())
        self.assertTrue((seen.sum(1)<=4).all())
        expected = torch.where(seen,torch.where(reply,91,249),46)
        self.assertTrue(torch.equal(x[:,1:,10,5,0],expected))

    def test_all_hypothetical_lamps_match_rendering(self):
        a = self.data
        opts = visible_options(a["raw"])[:,1:].reshape(len(a["raw"]),8,3,12,12,3)
        for i in range(3):
            np.testing.assert_array_equal(opts[:,:,i].numpy(),sprites(True)[a["ids"],a["trim"],i])

    def test_cached_search_matches_full_frames(self):
        # Includes an impossible history. The predictor must not use hidden truth.
        indices = [0,1,32,343,1120,len(CODES)-1]
        raw = self.data["raw"][:1]
        tiles = visible_options(raw)
        z = tiles[:,1:].reshape(8,3,12,12,3)
        board = z[torch.arange(8),torch.tensor(ALL[CODES[indices]])]
        image = frame(torch.cat([tiles[:,:1].expand(len(indices),-1,-1,-1,-1),board],1))
        for cls in (Predictor,PairPredictor,SkipPredictor):
            net = cls().eval()
            out = net(image).detach()
            v,g,q = predictions(net,raw)
            np.testing.assert_allclose(out[...,0].softmax(-1).max(-1).values.numpy(),
                                       v[0,indices],atol=1e-5)
            np.testing.assert_allclose(out[...,1].sigmoid().numpy(),q[0,indices],atol=1e-5)

    def test_search_only_buys_a_useful_sequence(self):
        prob = np.full((1,len(CODES)),.5)
        yes = np.full((1,len(CODES),8),.5)
        self.assertEqual(solve(prob,yes,4)[0,0],8)
        for i in (1,2):
            for j in (1,2):
                prob[0,MAP[i*POW[3]+j*POW[5]]] = 1
        self.assertEqual(solve(prob,yes,1)[0,0],8)
        plan = solve(prob,yes,2)
        self.assertEqual(plan[0,0],3)
        self.assertEqual(plan[0,MAP[POW[3]]],5)
        self.assertEqual(solve(prob,yes,2,.26)[0,0],8)

    def test_repainting_changes_only_appearance(self):
        changed = paint(self.data)
        self.assertFalse(np.array_equal(changed["raw"],self.data["raw"]))
        np.testing.assert_array_equal(worlds(changed)["reply"],self.d["reply"])
        for a,b in zip(changed["paint"],self.d["trim"]):
            np.testing.assert_array_equal(np.sort(a),np.sort(b))

    def test_worlds_identical_on_all_possible_lamps(self):
        for i in range(32):
            np.testing.assert_array_equal(self.d["reply"][:,i],self.d["reply"][:,i^28])
            self.assertTrue(np.all(self.d["truth"][:,i]!=self.d["truth"][:,i^28]))

    def test_deployed_weights_and_prefix_tamper(self):
        inputs = {k:v[:3] for k,v in boards().items()}
        d = dict(inputs,**worlds(inputs))
        for kind,tag in ((Predictor,"1"),(PairPredictor,"pair-1"),(SkipPredictor,"skip-1")):
            model = kind()
            model.load_state_dict(torch.load(OUT/f"model-{tag}.pt",map_location="cpu",weights_only=True))
            a = evaluate(model.eval(),inputs)
            score(d,a,audit(d))
            with np.load(OUT/f"run-{tag}.npz") as recorded:
                for k in ("query","guess"):
                    np.testing.assert_array_equal(a[k],recorded[k][:,:3])
            a["query"][4,0,0,0] = 8
            with self.assertRaises(AssertionError):
                score(d,a,audit(d))

    def test_joint_histogram_search(self):
        from scripts.diagnostic_joint import tables,joint
        from scripts.check_diagnostic_joint import independent_policy
        rng = np.random.default_rng(40)
        ids = rng.random((800,8)).argsort(1)
        freq = joint(ids,rng.integers(2,size=(800,8)),rng.integers(8,size=800))
        p,g,yes = tables(freq)
        strategy = solve(p[None],yes[None],4)
        optimum = independent_policy(freq)
        self.assertEqual(strategy[0,0],optimum(0,0)[1])
        for i,h in enumerate(ALL[CODES[:17]]):
            closed = sum(1<<j for j,v in enumerate(h) if v)
            lit = sum(1<<j for j,v in enumerate(h) if v==2)
            self.assertEqual(g[i],optimum(closed,lit)[2])

    def test_order_recovered_from_images(self):
        from scripts.diagnostic_joint import read_model,order
        data = boards(256,9755)
        for seed in (1,2,3):
            model = SkipPredictor()
            model.load_state_dict(torch.load(OUT/f"model-skip-{seed}.pt",map_location="cpu",weights_only=True))
            p,b = read_model(model.eval(),data["raw"][:8])
            for link in (True,False):
                with np.load(OUT/f"joint-fresh-{seed}-{int(link)}.npz") as f:
                    np.testing.assert_array_equal(order(p,b,link),f["order"][:8])
            blank = order(p,b,False)
            np.testing.assert_array_equal(blank,order(p,0*b,True))

    def test_unknown_fault_cannot_change_checks(self):
        with np.load(OUT/"joint-fresh-1-1.npz") as f:
            for key in ("guess","query","confidence"):
                x = f[key]
                np.testing.assert_array_equal(x,x[:,:,np.arange(32)^28])

    def test_replay_is_own_on_diagonal(self):
        with np.load(OUT/"joint-fresh-1-1.npz") as f:
            x = f["replay"]
            np.testing.assert_array_equal(x.diagonal(axis1=1,axis2=2),f["guess"][4])
            self.assertTrue((x!=f["guess"][4,:,None,:]).any())
