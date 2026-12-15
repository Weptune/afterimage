"""Physical information boundary, small-instance planning and held-out replay."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
import unittest
import numpy as np
from scripts.physical_boards import slide,observe,door_images,DATA
from scripts.physical_policy import GRID,update,transition,plan,command,execute
from scripts.physical_monitor import model,policies,INITIAL,DYNAMIC
from scripts.check_physical_audit import load,evaluate,confirm_boards


class PhysicalAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d,cls.env,cls.f = load("boards"),load("streams"),load("fit")
        cls.d["tiles"] = door_images(cls.d["raw"])
        cls.r = load("price-24")

    def test_pixel_response_and_reset(self):
        img = self.d["tiles"][:4,0].copy()
        ref = img.copy()
        result = slide(img,np.array([0,0,1,1],bool),np.array([0,1,0,1],bool))
        np.testing.assert_array_equal(img,ref)
        np.testing.assert_array_equal(observe(img,result),[0,0,0,1])
        np.testing.assert_array_equal(result[3,3:8,6:11],img[3,3:8,1:6])
        np.testing.assert_array_equal(result[:,9:],img[:,9:])

    def test_opposite_boards_are_identical_until_motion(self):
        confirm_boards(self.d,self.f)
        np.testing.assert_array_equal(self.r["actions"][8,:,:,:64],self.r["actions"][9,:,:,:64])
        a = self.r["actions"][8:10,0,:,64]
        np.testing.assert_array_equal(a[0,:,:2],a[1,:,:2])
        np.testing.assert_array_equal(a[0,:,2]!=a[1,:,2],self.env["drive"][:,64]<8)

    def test_independent_frozen_lamp_replay(self):
        from scripts.physical_boards import lamp_policy
        for seed in (1,2,3):
            counts = load(f"fit-{seed}-1",DATA)["count"]
            new = lamp_policy(counts,self.d["order"][:12],self.d["reply"][:12])
            for got,k in zip(new,("query","rank")):
                np.testing.assert_array_equal(got,self.d[k][:12])

    def test_bayes_with_a_sticky_motor(self):
        law = np.array([.8,0])
        self.assertAlmostEqual(update(.5,0,law)[0],5/6)
        self.assertAlmostEqual(update(.5,1,law)[0],0)
        self.assertAlmostEqual(transition(.5,.03),.5)
        self.assertAlmostEqual(transition(1.,.03),.97)

    def test_exact_short_horizon_by_enumeration(self):
        law = self.f["likelihood"]
        cost,h = self.f["lamp_cost"],self.f["hazard"]
        def recurse(b,n):
            if n==0:
                return 0.
            nxt = recurse(h+b*(1-2*h),n-1)
            offers = [.70+nxt,max(b,1-b,.70)-cost+nxt]
            for rank in range(8):
                r = -.24-cost
                for moved in (0,1):
                    x,y = law[rank] if moved else 1-law[rank]
                    wrong,right = (1-b)*x,b*y
                    mass = wrong+right
                    r += max(wrong,right,.70*mass)+mass*recurse(h+(1-2*h)*right/mass,n-1)
                offers.append(r)
            # A single unassisted push cannot earn more than .70 at this fee.
            return max(offers)
        _,v = plan(h,law,cost,.24,3)
        for n in (1,2,3):
            self.assertAlmostEqual(recurse(.5,n),v[n-1],delta=1e-5)

    def test_no_access_only_uses_prior_and_cost(self):
        x = command("plan64",self.r["rules"],0,np.array([.5,1.,0.]),np.zeros(3,bool))
        np.testing.assert_array_equal(x,[0,2,2])

    def test_no_regime_or_truth_leaks(self):
        # Disable pushes through price and no access. Alter every hidden target.
        env = dict(self.env,normal=~self.env["normal"])
        for i,name in [(0,"trust"),(10,"plan64")]:
            r,_ = execute(self.d,env,self.f,self.r["rules"],.24,i,name)
            np.testing.assert_array_equal(r,self.r["actions"][i,3 if i==0 else 0])

    def test_replay_policy_and_costs(self):
        row,belief = execute(self.d,self.env,self.f,self.r["rules"],.24,3,"plan64")
        np.testing.assert_array_equal(row,self.r["actions"][3,0])
        np.testing.assert_array_equal(belief,self.r["prior"][3])
        for field in (2,4):
            bad = row.copy()
            bad[0,0,field] ^= 1
            with self.assertRaises(AssertionError):
                evaluate(self.d,self.env,3,bad,.24)

    def test_transition_probabilities_and_actions(self):
        for dynamic,b in ((False,INITIAL),(True,DYNAMIC)):
            m,tr,c = model(self.f,dynamic)
            np.testing.assert_allclose(tr.sum(1),1.)
            np.testing.assert_allclose(m.sum((1,3)),1.)
            self.assertFalse(m[:,1,2].any())
            self.assertAlmostEqual(c[1],.24)
            self.assertAlmostEqual(c[3],.24+self.f["lamp_cost"])
            v,commands = policies(self.f,depth=1,dynamic=dynamic)[0]
            self.assertEqual(commands[(v@b).argmax()],0)
            self.assertAlmostEqual((v@b).max(),.70)

    def test_same_motor_failure_fifth_branch(self):
        z = load("reset")
        f = z["fork"]
        np.testing.assert_array_equal(f[0,:,:4],f[1,:,:4])
        self.assertTrue((f[:,:,4,0]>=5).all())
        self.assertTrue((f[0,:,4,2]==0).all() and (f[1,:,4,2]==1).all())
        self.assertFalse(f[0,:,5:,0].any())
        self.assertTrue((z["fork_prior"][1,:,5,2]==0).all())

    def test_twinned_display_has_no_effect_on_actions(self):
        z = load("reset")
        np.testing.assert_array_equal(z["actions"][0],z["actions"][7])
        self.assertFalse(np.array_equal(z["normal"][0],z["normal"][7]))
        self.assertFalse((z["actions"][:,[2,4],:,:,0]>=5).any())

    def test_fresh_policies_break_ties_without_labels(self):
        r = self.r
        self.assertEqual(r["rules"][0,len(GRID)//2],0)
        self.assertIn(int(r["rules"][-1,len(GRID)//2]),(3,4))
        np.testing.assert_array_equal(r["actions"][3,0,:,:,0],
                                      r["actions"][3,10,np.arange(256)^1,:,0])
