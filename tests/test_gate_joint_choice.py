"""Tests for the matched two-push choice loss and fixed evaluation window."""
import json
import unittest
import numpy as np
import torch

from afterimage_wm.fit_joint_choice import OUT, COMMON, RUNS, TAIL, terms, exit_ranking


class JointChoiceTest(unittest.TestCase):
    def test_rank_and_choice(self):
        for push in (0,1):
            z = torch.tensor([[2.,1.,4.],[-1.,3.,2.]],requires_grad=True)
            y = torch.eye(3)[push:push+2]
            rank,choice = terms(z,y,push)
            old,n = exit_ranking(z[:,push:push+2],torch.eye(2))
            self.assertEqual(n.item(),2)
            torch.testing.assert_close(old,rank)
            delta = [z[i,j]-z[i,push+i] for i in (0,1) for j in range(3) if j!=push+i]
            torch.testing.assert_close(choice,torch.logaddexp(torch.stack(delta),z.new_zeros(())).mean())
            grad_rank = torch.autograd.grad(rank,z)[0]
            grad_choice = torch.autograd.grad(choice,z)[0]
            self.assertTrue((grad_rank[:,2 if push==0 else 0]==0).all())
            self.assertTrue((grad_choice[y==0]>0).all())
            self.assertTrue((grad_choice[y==1]<0).all())
            torch.testing.assert_close(grad_choice.sum(-1),torch.zeros(2))

    def test_counterexample(self):
        # Both old comparisons are correct, yet the formerly unsupervised
        # +90 mm column wins both decisions after push 1.
        z = torch.tensor([[3.83,-4.27,7.63],[-5.43,6.83,7.45]])
        y = torch.eye(3)[:2]
        before = terms(z,y,0)
        z[:,2] = -10.
        after = terms(z,y,0)
        self.assertEqual(before[0].item(),after[0].item())
        self.assertGreater(before[1].item(),after[1].item()+1)

    def test_unequal_offsets(self):
        # A constant shift in one world's scores must not affect the menu loss.
        z = torch.arange(6.).reshape(2,3)
        y = torch.eye(3)[1:]
        r,c = terms(z,y,1)
        new_r,new_c = terms(z+torch.tensor([[8.],[-3.]]),y,1)
        self.assertNotEqual(r.item(),new_r.item())
        torch.testing.assert_close(c,new_c)
        with self.assertRaises(ValueError):
            terms(z[:,:2],y,1)

    def test_fresh_offsets_and_pairing(self):
        from afterimage_wm.joint_choice_replay import new_offsets, GRID_MM
        from afterimage_wm.score_joint_choice import fresh_measurement
        offsets=new_offsets(np.array([15.035,90.397,-82.436]))
        self.assertEqual(len(np.unique(offsets)),75)
        self.assertTrue((abs(offsets)<=125).all())
        self.assertFalse(np.isin(offsets,GRID_MM).any())
        np.testing.assert_allclose(np.diff(offsets,axis=1),5.)
        truth=np.zeros((2,2,25,3),dtype=bool)
        for a in (0,1):
            for b in (0,1):
                truth[a,b,2*a+b]=True
        def measure(y):
            return fresh_measurement(y.reshape(2,2,75).astype(np.float32),offsets,truth)
        perfect=measure(truth)
        self.assertEqual(perfect["perfect"],4)
        self.assertEqual(perfect["success"],1)
        self.assertEqual(measure(truth[::-1].copy())["perfect"],0)
        self.assertEqual(measure(truth[:,::-1].copy())["perfect"],0)

    def test_final_window(self):
        from afterimage_wm.score_joint_choice import verdict
        menus={str(t):{k:dict(solved=4) for k in ("common","all","other")} for t in TAIL}
        audit=dict(menus=menus,common_every_step=[4]*101)
        grid={str(t):dict(perfect=4) for t in TAIL}
        self.assertTrue(verdict(audit,grid)["pass_every_grid_check"])
        grid["85"]["perfect"]=3
        self.assertTrue(verdict(audit,grid)["pass_local"])
        self.assertFalse(verdict(audit,grid)["pass_every_grid_check"])
        menus["95"]["all"]["solved"]=3
        self.assertFalse(verdict(audit,grid)["pass_local"])
        audit["common_every_step"][94]=3
        self.assertFalse(verdict(audit,grid)["uninterrupted_common"])

    @unittest.skipUnless((OUT/"summary.json").exists(),"needs completed runs")
    def test_archive(self):
        from afterimage_wm.score_joint_choice import audit_history, verdict, fresh_measurement
        from afterimage_wm.score_two_push import grid_measurement
        setup = json.loads((OUT/"setup.json").read_text())
        result = json.loads((OUT/"summary.json").read_text())
        extra = json.loads((OUT/"fresh.json").read_text())
        truth,aims = np.asarray(setup["labels"]),np.asarray(setup["aims_mm"])
        self.assertEqual(setup["common"],COMMON)
        self.assertEqual(TAIL,[80,85,90,95,100])
        self.assertEqual(len(result["methods"]),len(RUNS))
        for mode,arm,rep in RUNS:
            name = f"{arm}_{mode}_{rep}"
            saved = json.loads((OUT/name/"history.json").read_text())
            run = result["methods"][name]
            audit = audit_history(saved,truth,aims)
            self.assertEqual(json.loads(json.dumps(audit)),run["audit"])
            for g in run["grid"].values():
                calc = grid_measurement(np.asarray(g["logits"],dtype=np.float32),np.asarray(result["exits"]))
                self.assertEqual(calc,g)
            self.assertEqual(verdict(audit,run["grid"]),run["verdict"])
            self.assertEqual(fresh_measurement(np.asarray(run["fresh"]["logits"],dtype=np.float32),
                                              np.asarray(extra["offsets_mm"]),np.asarray(extra["exits"])),
                             run["fresh"])
