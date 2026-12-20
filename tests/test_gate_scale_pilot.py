"""Forward-only tests. Never fit models or create an optimizer."""
import itertools
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from afterimage_wm.analyze_scale import analyze, effects, save_decisions
from afterimage_wm.scale_tokens import QUERY, Tokens, forecast, template
from afterimage_wm.scale_validation import (TRANSFER, fingerprint, grid_control, score_paths,
                                           transfer_bank, transfer_paths)
from afterimage_wm.train_scale import (FLOOR, PEAK, STEPS, WARMUP, evaluation, initialize, losses,
                                       pilot, rate, state_hash, tensors_for_step)


class PilotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.dev = {law:transfer_bank(law,n=4) for law in TRANSFER}
        cls.b = cls.dev["oscillating_wind"]
        cls.d = cls.b["inputs"]
        cls.obs = cls.b["clips"]["observed"]

    def test_token_geometry_and_units(self):
        x = template(self.d,self.obs)
        self.assertEqual(x.shape,(8,72,16))
        np.testing.assert_array_equal(x[::2,60:],x[1::2,60:])
        np.testing.assert_array_equal(x[:,:,:5].sum(2),1)
        np.testing.assert_allclose(x[:,20,7:9],x[:,20,5:7]/.15,atol=1e-6)
        np.testing.assert_allclose(x[:,20,9:11],self.d["demo_actions"][:,1]/3,atol=1e-6)
        offset = np.array([.14,-.22])
        moved = {k:v.copy() for k,v in self.d.items()}
        for key in ("bodies","demo_bodies"):
            moved[key][:,:5,:2] += offset
        np.testing.assert_allclose(x,template(moved,self.obs+offset),atol=1e-6)

    def test_private_fields_rejected(self):
        with self.assertRaises(ValueError):
            template(dict(self.d,goals=self.b["goals"]),self.obs)
        s = self.d["scene"].copy()
        s[:,6] = .1
        with self.assertRaises(ValueError):
            template(dict(self.d,scene=s),self.obs)
        with self.assertRaises(ValueError):
            template(self.d,self.obs[:,:2])

    def test_only_query_changes_and_xy_round_trip(self):
        t = Tokens(self.d,self.obs,"cpu")
        rows = torch.arange(8)
        v = rows*0
        a,b = t.get(rows,v),t.get(rows,v+1)
        self.assertTrue(torch.equal(a[:,:QUERY],b[:,:QUERY]))
        self.assertTrue(torch.equal(a[:,QUERY+1:],b[:,QUERY+1:]))
        self.assertFalse(torch.equal(a[:,QUERY],b[:,QUERY]))
        self.assertTrue((t.base[:,QUERY,9:11]==0).all())
        y = self.b["truth"]["target"]
        np.testing.assert_allclose(t.restore(t.labels(y)[rows,rows],rows),y[rows,rows],atol=2e-7)

    def test_transfer_and_boundaries(self):
        for law,b in self.dev.items():
            self.assertEqual(fingerprint(b),fingerprint(transfer_bank(law,n=4)))
            t = b["truth"]
            np.testing.assert_array_equal(b["goals"]["goals"],b["goals"]["goals"][t["twin"]])
            self.assertTrue((np.abs(t["target"]-t["target"][t["twin"]]).max((1,2,3))>.01).all())
        for name in ("mass","dry","curl","vortex","final"):
            with self.assertRaises(ValueError):
                transfer_bank(name)
        with self.assertRaises(ValueError):
            grid_control(self.d,self.obs,tuple(TRANSFER))

    @torch.inference_mode()
    def test_source_exposure_groups(self):
        source = dict(self.b,truth=dict(self.b["truth"],law=np.repeat(["mass","constant_wind"],4)))
        for n in (3,12):
            row = next(r for r in pilot() if r["width"]==32 and r["families"]==n)
            net = initialize(row,"cpu").eval()
            stats,_ = evaluation(net,dict(self.dev,source=source),"cpu",row)
            groups = stats["source"]["by_exposure"]
            self.assertEqual(groups["trained_laws"]["pairs"],2 if n==3 else 4)
            self.assertEqual("other_source_laws" in groups,n==3)
            weighted = sum(v["pairs"]*v["methods"]["model"]["utility"] for v in groups.values())
            self.assertAlmostEqual(weighted/4,stats["source"]["methods"]["model"]["utility"])

    def test_force_laws_without_rails(self):
        b = self.d["bodies"][:1].copy()
        b[:,0,:2] = 0.
        b[:,1,0],b[:,2,0],b[:,3,1],b[:,4,1] = -10,10,-10,10
        a = np.array([[[1.,0.]]])
        t = np.arange(1,21)*.05
        w = 2*np.pi
        ref = 2/(w*w+.48**2)*(.48*np.sin(w*t)/w-np.cos(w*t)+np.exp(-.48*t))
        path = transfer_paths(b,a,"oscillating_wind",[2.])
        np.testing.assert_allclose(path[0,0,:,1],ref,atol=4e-6)
        x = transfer_paths(b,a,"cubic_spring",[22.])
        mirror = transfer_paths(b,-a,"cubic_spring",[22.])
        np.testing.assert_allclose(x,-mirror,atol=1e-6)
        self.assertTrue(x[0,0,-1,0]<(1-np.exp(-.48))/.48)

    @torch.inference_mode()
    def test_frozen_batching_and_swap(self):
        r = pilot()[0]
        t = Tokens(self.d,self.obs,"cpu")
        net = initialize(r,"cpu").eval()
        before = state_hash(net)
        y = forecast(net,t,batch=64)
        other = Tokens(self.d,self.obs[self.b["truth"]["twin"]],"cpu")
        np.testing.assert_allclose(y[self.b["truth"]["twin"]],forecast(net,other,32),atol=1e-6)
        pair = np.arange(128)%8,np.zeros(128,dtype=int)
        with patch.object(torch.Tensor,"backward",side_effect=AssertionError):
            values = list(losses(net,t,t.labels(self.b["truth"]["target"]),pair))
        self.assertEqual(len(values),4)
        self.assertTrue(all(not z.requires_grad for z in values))
        self.assertEqual(before,state_hash(net))
        with self.assertRaises(ValueError):
            tensors_for_step((np.zeros(128,dtype=int),pair[1]),"cpu")

    def test_schedule_and_contrasts(self):
        self.assertEqual(len(pilot()),8)
        self.assertAlmostEqual(rate(1),PEAK/WARMUP)
        self.assertAlmostEqual(rate(WARMUP),PEAK)
        self.assertAlmostEqual(rate(STEPS),FLOOR)
        with self.assertRaises(ValueError):
            rate(0)
        data = {(a,b,c):a+3*b+2*c+a*b+2*a*b*c for a,b,c in itertools.product((-1,1),repeat=3)}
        self.assertEqual(effects(data),dict(size=2,volume=6,diversity=4,size_x_volume=4,
            size_x_diversity=0,volume_x_diversity=0,size_x_volume_x_diversity=16))

    def test_analysis_using_oracle_records(self):
        paths = {k:b["truth"]["target"] for k,b in self.dev.items()}
        expected = {}
        for k,b in self.dev.items():
            m = score_paths(b,{"oracle":paths[k]})["methods"]["oracle"]
            expected[k] = [m["above_blind"],m["matched_minus_swapped"]]
        excess,swap = np.mean(list(expected.values()),axis=0)
        with tempfile.TemporaryDirectory(dir=".") as tmp:
            out = Path(tmp)
            rows = {}
            for job in pilot():
                save_decisions(out/(job["run"]+".npz"),self.dev,paths)
                rows[job["run"]] = dict(job=job,train_seconds=0,peak_reserved_mib=0,
                    validation={"4800":dict(transfer_above_blind=excess,transfer_matched_minus_swapped=swap)})
            result = analyze(out,rows)
            self.assertEqual(len(result["contrasts"]),7)
            for v in result["contrasts"].values():
                self.assertAlmostEqual(v["gain"],0.)


if __name__=="__main__":
    unittest.main()
