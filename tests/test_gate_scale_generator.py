"""Physics, matched exposures, split boundaries and serialization. No model training."""
from pathlib import Path
import tempfile
import unittest

import numpy as np

from afterimage_wm.build_hidden import PUBLIC, observations, read
from afterimage_wm.build_scale import (BLOCK, Bank, assignments, base_block, batch_indices,
                                        block, examples, export, materialize)
from afterimage_wm.hidden_physics import DT, NOMINAL, bounds, simulate as legacy
from afterimage_wm.scale_physics import LAWS, simulate
from afterimage_wm.scaling_plan import (BATCH, DIVERSITIES, PANELS, SEEDS, VOLUMES, jobs)


class PhysicsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = base_block(601,"calibration",1)[0]
        cls.b = cls.d["bodies"][:1].copy()
        cls.b[:,0,:2] = 0.
        cls.b[:,1,0],cls.b[:,2,0],cls.b[:,3,1],cls.b[:,4,1] = -10,10,-10,10
        cls.t = np.arange(1,21)*DT
        cls.travel = -np.expm1(-.48*cls.t)/.48

    def test_prior_equivalence(self):
        b,a = self.d["bodies"],self.d["actions"]
        for i,(name,coefficient) in enumerate((("mass",.79),("viscous",1.34),("restitution",.31))):
            p = np.tile(NOMINAL,(len(b),1))
            p[:,i] = coefficient
            result,_ = simulate(b,a,name,p[:,i])
            np.testing.assert_array_equal(result,legacy(b,a,p))

    def test_launch_response(self):
        a = np.array([[[2.,1.]]])
        for name,h,v in [
                ("axis_gain",.75,[1.5,1.25]),
                ("saturating_impulse",2.,[2/1.5,1/1.5]),
                ("rotated_impulse",.25,[2*np.cos(.25)-np.sin(.25),2*np.sin(.25)+np.cos(.25)])]:
            xy,hit = simulate(self.b,a,name,[h])
            self.assertFalse(hit.any())
            np.testing.assert_allclose(xy[0,0],self.travel[:,None]*v,atol=2e-7)

    def test_accelerations_against_free_flight(self):
        a = np.array([[[1.,0.]]])
        xy,_ = simulate(self.b,a,"quadratic_drag",[.8])
        np.testing.assert_allclose(xy[0,0,:,0],np.log1p(.8*self.t)/.8,atol=2e-6)
        xy,_ = simulate(self.b,a,"constant_wind",[1.4])
        np.testing.assert_allclose(xy[0,0,:,1],1.4*(self.t-self.travel)/.48,atol=3e-6)
        xy,_ = simulate(self.b,a,"center_spring",[4.])
        rate = np.sqrt(4.-.24**2)
        np.testing.assert_allclose(xy[0,0,:,0],np.exp(-.24*self.t)*np.sin(rate*self.t)/rate,atol=1e-5)

    def test_impact_velocities(self):
        b = self.b.copy()
        b[:,2,0] = .5+.055+.02
        self.assertAlmostEqual(bounds(b)[1][0,0],.5)
        a = np.array([[[1.,.5]]])
        for name,h,e,retained in (("tangent_loss",.8,.7,.2),("axis_bounce",.3,.3,1.),
                                  ("speed_bounce",-.4,.7-.4*(1-.48*.5)/2.4,1.)):
            xy,hit = simulate(b,a,name,[h])
            self.assertTrue(hit.all())
            remaining = self.travel[-1]-.5
            np.testing.assert_allclose(xy[0,0,-1],[.5-e*remaining,.25+.5*remaining*retained],atol=1e-7)
        b[:,4,1] = .5+.055+.02
        xy,_ = simulate(b,np.array([[[0.,1.]]]),"axis_bounce",[.3])
        self.assertAlmostEqual(xy[0,0,-1,1],.5-.96*(self.travel[-1]-.5),places=6)

    def test_reject_held_laws(self):
        for name in ("dry","curl","vortex","unknown"):
            with self.assertRaises(ValueError):
                simulate(self.b,np.ones((1,1,2)),name,[1.])
        with self.assertRaises(ValueError):
            Bank(split="test")


class BankTests(unittest.TestCase):
    def test_volume_prefix(self):
        for seed in SEEDS:
            for panel in PANELS:
                for index in (0,3):
                    same = [assignments(Bank(v,6,panel,seed),index) for v in VOLUMES]
                    for x in same[1:]:
                        np.testing.assert_array_equal(x,same[0])
        small = materialize(Bank(diversity=12))
        for index in range(4):
            other = block(Bank(12288,12),index)
            for key,values in other.items():
                for k,v in values.items():
                    np.testing.assert_array_equal(small[key][k][2*BLOCK*index:2*BLOCK*(index+1)],v)

    def test_paired_data_and_no_leakage(self):
        tables = [block(Bank(diversity=d),0) for d in DIVERSITIES]
        for t,d in zip(tables,DIVERSITIES):
            self.assertEqual(set(t["inputs"]),set(PUBLIC))
            self.assertEqual(set(t["clips"]),{"observed"})
            for section in ("inputs","goals"):
                for k,v in t[section].items():
                    np.testing.assert_array_equal(v[::2],v[1::2])
                    np.testing.assert_array_equal(v,tables[0][section][k])
            counts = np.unique(t["truth"]["law"],return_counts=True)[1]
            self.assertEqual(len(counts),d)
            self.assertTrue((counts==2*BLOCK//d).all())
            for v in (t["truth"]["target"],t["clips"]["observed"]):
                self.assertTrue((np.linalg.norm(v[::2]-v[1::2],axis=-1).max((1,2))>.05).all())
        self.assertEqual(set(tables[-1]["truth"]["law"]),set(LAWS))

    def test_stream_and_order(self):
        spec = Bank.from_job(next(jobs()))
        d,c,y = next(examples(spec))
        self.assertEqual(set(d),set(PUBLIC))
        self.assertEqual(y.shape,(BATCH,20,2))
        self.assertEqual(c.shape,(BATCH,3,20,2))
        rows,shots = next(batch_indices(spec))
        z = materialize(spec)
        np.testing.assert_array_equal(d["actions"][:,0],z["inputs"]["actions"][rows,shots])
        np.testing.assert_array_equal(y,z["truth"]["target"][rows,shots])
        for x in d.values():
            np.testing.assert_array_equal(x[::2],x[1::2])
        with self.assertRaises(ValueError):
            next(examples(Bank(split="dev")))

    def test_export_and_integrity(self):
        with tempfile.TemporaryDirectory(dir=".") as folder:
            out = Path(folder)
            spec = Bank(split="dev")
            export(spec,out)
            key = "dev/d3/p0"
            d,c = observations(out,key)
            np.testing.assert_array_equal(d["bodies"][:BLOCK*2],block(spec,0)["inputs"]["bodies"])
            t = read(out,key,"truth")
            np.testing.assert_array_equal(d["actions"],d["actions"][t["twin"]])
            self.assertEqual(c.shape,(1536,3,20,2))
            with self.assertRaises(FileExistsError):
                export(spec,out)
            with (out/key/"clips.npz").open("ab") as f:
                f.write(b"changed")
            with self.assertRaises(ValueError):
                observations(out,key)


if __name__=="__main__":
    unittest.main()
