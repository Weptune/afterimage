"""Independent simulator replay and invariants for the visual scaling comparisons."""
import unittest
import numpy as np
import torch
from afterimage import latch_doors as ld
from scripts import visual_scale_data as images
from scripts import visual_movie_data as movie
from scripts import bay_evidence as bays


class VisualTests(unittest.TestCase):
    def test_movie_and_forks_against_actual_simulator(self):
        for seed, mode in [(49200000,"train"), (50070002,"dev"), (50070003,"paint")]:
            spec = seed,mode
            x, y = images.sample(spec)
            refs, future, palette, reveal = movie.sample(spec)
            layout = images.layout(*spec)
            for k,case in enumerate(ld.CASES):
                bank = np.concatenate([x[k],movie.neutral(palette,case.lamp),
                                       np.zeros_like(x[k,:1])])
                for j,query in enumerate(ld.QUERIES[:2]):
                    ep = ld.build(layout,case,query)
                    np.testing.assert_array_equal(bank[refs[k]],np.stack([movie.pool(f) for f in ep.inputs[:17]]))
                    np.testing.assert_array_equal(y[k,j],ep.targets[layout.outcome,30,32])
                    np.testing.assert_array_equal(future[k,j],movie.pool(ep.targets[layout.outcome]))
                    self.assertEqual(np.nonzero(ep.visible)[0].max(),reveal)
                    self.assertEqual(ld.cart_path(layout,case,j)["completed"],case.safe_bay == j)

    def test_splits_and_repainting(self):
        normal = images.layout(50070000,"dev")
        other = images.layout(50070000,"paint")
        self.assertEqual(normal.shapes,other.shapes)
        np.testing.assert_array_equal(np.roll(normal.colors,1,axis=1),other.colors)
        self.assertFalse(set(map(tuple,ld.libraries()[0])) & set(map(tuple,ld.libraries()[1])))

    def test_pixels_are_indistinguishable_until_check(self):
        for n in bays.SIZES:
            bank = bays.signs(True,"cpu")
            p,v,c,j,q = bays.scenes(bank,n,64,torch.Generator().manual_seed(n),True)
            self.assertTrue(torch.equal(p[:32],p[64:]))
            self.assertTrue(torch.equal(v[:32],v[64:]))
            self.assertTrue(torch.all(j[:32]!=j[64:]))
            # Distinct codes: any changed stripe exceeds the maximum jitter.
            ref = ((c-p[:,None]).abs().amax(2)<.1)
            self.assertTrue(torch.equal(ref.sum(1),torch.ones_like(j)))
            self.assertTrue(ref[torch.arange(len(j)),j].all())
            hits = ((v-p[:,None]).abs().amax(2)<.1).sum(1)
            self.assertTrue((hits[32:64]==1).all())
            self.assertTrue((hits[:32]==2).all() and (hits[64:]==2).all())
            for field in (0,1):
                selected = bays.visual(p,v,c,q[:,field])[2]
                self.assertTrue(((selected[:32]-selected[64:]).abs().amax((1,2))>.1).all())

    def test_no_unpaid_access(self):
        p,v,c,j,q = bays.scenes(bays.signs(True,"cpu"),8,32,torch.Generator().manual_seed(6))
        for query in (torch.full_like(j,-1),q[:,0]):
            altered = torch.randn_like(c)
            valid = query >= 0
            row = torch.arange(len(j))[valid]
            altered[row,query[valid]] = c[row,query[valid]]
            for x,y in zip(bays.visual(p,v,c,query),bays.visual(p,v,altered,query)):
                self.assertTrue(torch.equal(x,y))

    def test_permutation_equivariance(self):
        p,v,c,j,q = bays.scenes(bays.signs(False,"cpu"),8,24,torch.Generator().manual_seed(7))
        perm = torch.randperm(8)
        for diff in (True,False):
            net = bays.BayNet(diff,True)
            x = net(bays.visual(p,v,c,-torch.ones_like(j)))
            z = net(bays.visual(p,v[:,perm],c[:,perm],-torch.ones_like(j)))
            torch.testing.assert_close(x[:,perm],z[:,:8])
            torch.testing.assert_close(x[:,8],z[:,8])

    def test_aggregates_do_not_include_padding_or_darkness(self):
        from scripts.visual_timing import summarize
        bank = torch.tensor([[1.,3.],[4.,1.],[0.,0.]])
        data = dict(bank=bank, codes=torch.tensor([[0,2,1,2],[2,1,0,2]]),length=torch.tensor([2,2]))
        out = summarize(data)
        torch.testing.assert_close(out[0], torch.tensor([[1.,1.],[2.5,2.],[4.,3.]]))
        torch.testing.assert_close(out[1],out[0])

    def test_paired_score_hand_example(self):
        from scripts.check_visual_scale import weighted
        data = np.array([1,0,1,1,0,1])
        self.assertEqual(weighted(data),.75)

    def test_saved_models_on_clean_codes_for_both_branches(self):
        from scripts.bay_transfer import load
        for architecture in ("bays","top"):
            key = architecture+"-concat-1"
            repair, policy = load(key,False,architecture=="top","cpu")
            with torch.no_grad():
                for size in (8,32):
                    with np.load(bays.OUT/f"codes-{size}.npz") as codes:
                        rows = np.r_[0:32,2048:2080,4096:4128]
                        def pixels(name):
                            bars = codes[name][rows].astype(float)
                            rgb = np.stack([np.full_like(bars,230),25+139*bars,25+139*bars],-1)
                            return (torch.tensor(rgb,dtype=torch.float32).flatten(-2)-128)/128
                        p,v,c = (pixels(k) for k in ("panel","view","actual"))
                        stop = -torch.ones(len(rows),dtype=torch.long)
                        s = policy(bays.visual(p,v,c,stop)).sigmoid()
                        s[:,:size] -= bays.PRICE
                        q = s.argmax(1)
                        q = torch.where(q==size,stop,q)
                        pred = repair(bays.visual(p,v,c,q)).argmax(1)
                        self.assertTrue(torch.equal(q[:32],q[-32:]))
                        self.assertTrue(torch.equal(pred[32:64],torch.tensor(codes["jam"][rows[32:64]])))
                        if architecture == "top":
                            self.assertTrue((q[:32]>=0).all())
                            self.assertTrue((q[32:64]==-1).all())
