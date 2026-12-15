import itertools
import unittest
import numpy as np
from scripts.unnamed_fit import forward,step,learned,select
from scripts.unnamed_policy import transfer
from scripts.unnamed_light import light,unlit,choice
from scripts.unnamed_gate import Gate
from scripts.first_encounter import evidence
from scripts.unnamed_sequence import enumerate_paths,summarize
from scripts.check_unnamed import get,load,oracle,sequences


class Discovery(unittest.TestCase):
    def test_enumerate_hidden_paths(self):
        p = np.array([.2,.8])
        trans = np.array([[.7,.3],[.5,.5]])
        r = np.array([[.3,.9],[.4,.1]])
        data = np.array([[1,2,3]])
        model = p,trans,r
        joint = {}
        for i,j,k in itertools.product(range(2),repeat=3):
            joint[i,j,k] = p[i]*r[i,0]*trans[i,j]*(1-r[j,1])*trans[j,k]*r[k,1]
        z = sum(joint.values())
        loss,b,*_ = forward(data,model)
        self.assertAlmostEqual(loss[0],-np.log(z)/3)
        self.assertAlmostEqual(b[-1,0,1],sum(x for (_,_,k),x in joint.items() if k)/z)
        counts = np.full((2,2),.1)
        hits = np.full((2,2),.5)
        totals = np.ones((2,2))
        init = np.full(2,.5)
        for (i,j,k),x in joint.items():
            counts[i,j] += x/z
            counts[j,k] += x/z
            init[i] += x/z
            hits[i,0] += x/z
            hits[k,1] += x/z
            totals[i,0] += x/z
            totals[j,1] += x/z
            totals[k,1] += x/z
        m,_ = step(data,model)
        for a,c in zip(m,(init/init.sum(),counts/counts.sum(1,keepdims=True),hits/totals)):
            np.testing.assert_allclose(a,c)

    def test_rename_states(self):
        p,t,r = learned()
        order = [2,0,1]
        alt = p[order],t[order][:,order],r[order]
        x = get("observations")["intact"][:8]
        np.testing.assert_allclose(forward(x,(p,t,r))[0],forward(x,alt)[0])
        f = load("fit")
        np.testing.assert_allclose(transfer(alt,f)[0],transfer((p,t,r),f)[0][:,:,order])

    def test_paired_selection(self):
        self.assertEqual(select(np.array([[2.,3.,5.],[1.,3.,5.],[1.,3.,5.]])),1)
        self.assertEqual(select(np.array([[2.,4.,6.],[1.,3.,5.],[1.,3.,5.]])),2)

    def test_alarm_prefix_and_recovery(self):
        gate = Gate(2,.8)
        obs = np.zeros((2,39),bool)
        obs[1,::2] = True
        lr = evidence(np.full((2,39),.8),obs)
        for t in range(6):
            gate.ingest(np.arange(2),obs[:,t])
            np.testing.assert_array_equal(gate.paused,lr[:,t]>=20)
            np.testing.assert_allclose(gate.level,np.where(gate.paused,1,lr[:,t]))
        self.assertTrue(gate.paused[0])
        self.assertFalse(gate.paused[1])
        for _ in range(10):
            gate.ingest(np.array([0]),np.array([True]))
        self.assertFalse(gate.paused[0])

    def test_camera_twin_and_echo(self):
        gate = get("gate")["actions"]
        np.testing.assert_array_equal(gate[:,8],gate[:,10])
        np.testing.assert_array_equal(gate[:,0],gate[:,7])
        self.assertTrue((gate[2,8,:,96:128,3]==255).all())
        for label in ("learned","repeat1","repeat2","working"):
            a = get("decisions-"+label)["actions"]
            np.testing.assert_array_equal(a[8],a[10])
            np.testing.assert_array_equal(a[0],a[7])

    def test_independent_lamp(self):
        img = np.zeros((2,12,12,3),np.uint8)
        after = light(img,np.array([True,False]))
        self.assertFalse(img.any())
        self.assertFalse(after[:,:9].any())
        self.assertFalse(after[1].any())
        self.assertEqual(after[0].sum(),(91+230+148)*18)
        np.testing.assert_array_equal(unlit(np.array([[3,0,1,2]]),np.array([[3,1,8]])),[0])

    def test_challenge(self):
        z = get("light-test")
        for i in range(2):
            p,gain = choice(learned(f"light-{i}"))
            self.assertAlmostEqual(p.sum(),1)
            self.assertEqual(gain.argmax(),8)
            np.testing.assert_allclose(gain,z[f"light-{i}"])
        np.testing.assert_array_equal(z["outcomes"][:8,0],z["outcomes"][:8,1])
        np.testing.assert_array_equal(z["outcomes"][:,1],z["outcomes"][:,3])

    def test_oracle(self):
        self.assertAlmostEqual(oracle(np.array([[0.],[1.]]),0),.25)
        self.assertAlmostEqual(oracle(np.array([[0.],[1.]]),1),0)
        self.assertAlmostEqual(oracle(np.full((3,2),.4)),.24)

    def test_adaptation_and_cost(self):
        archived = sequences()
        for i in range(2):
            z = enumerate_paths(learned(f"light-{i}"))
            q = summarize(z,[0,1,2,3])
            s = archived[str(i)]["balanced"]
            for k in ("adaptive","replay","fee","best","best_fee"):
                self.assertAlmostEqual(s[k],q[k])
            self.assertLess(s["adaptive"],s["ideal_fixed"])
            self.assertLess(s["ideal_adaptive"],s["adaptive"])
            self.assertLess(s["adaptive"],s["replay"])
            self.assertTrue((z["action"][-1,:,0]==8).all())
            self.assertTrue((z["action"][-1,:4,1]==8).all())
            self.assertTrue((z["action"][-1,4:,1]!=8).all())
