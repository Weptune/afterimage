"""Protocol and scoring checks for two-push learning."""
import json
import unittest

import numpy as np

from afterimage_wm.two_push import (OUT, ROOT, STEPS, LAYOUT, SHOTS, COMMON, SCHEDULES,
                                    MODES, examples, schedule, decide, margins, read_family)
from afterimage_wm.score_two_push import (METHODS, trajectory, grid_context, grid_measurement,
                                         history_summary, menus)


class TwoPushTest(unittest.TestCase):
    def test_budget(self):
        for name in SCHEDULES:
            order = schedule(name)
            self.assertEqual([order.count(0),order.count(1)], [100,100])
        self.assertEqual(schedule("forward")[99:101],[0,1])
        self.assertEqual(schedule("reverse")[99:101],[1,0])
        self.assertEqual(schedule("alternate"), [0,1]*100)

    def test_forgetting_and_recovery(self):
        good = np.eye(2)
        bad = 1-good
        def measure(t):
            z = np.stack([good if 50<=t<104 or t>=180 else bad, good if t>=112 else bad])
            return dict(logits=z.tolist(), margins=[margins(p) for p in z])
        h = [measure(t) for t in range(201)]
        result = trajectory(h,"forward")
        self.assertEqual(result["first_loss"],4)
        self.assertEqual(result["first_second_success"],12)
        self.assertEqual(result["longest"],21)
        self.assertEqual(result["first_all"],180)
        self.assertFalse(result["lost_at_end"])
        self.assertIsNone(trajectory(h,"reverse")["first_loss"])

    def test_joint_accounting(self):
        scores = np.zeros((2,2,11))
        scores[0,0,8]=scores[0,1,3]=scores[1,0,3]=scores[1,1,2]=1.
        truth = scores.astype(bool)
        h = []
        for t in range(STEPS+1):
            item = dict(step=t,trained=[t,t],next_push=[0,1] if t<STEPS else None,
                        logits=[np.eye(2).tolist()]*2,margins=[[1.,1.]]*2,
                        loss=np.logaddexp(0,-1))
            if t%5==0:
                item["full"]=scores.tolist()
                item.update({k:v["success"] for k,v in menus(scores,truth,np.arange(11)).items()})
            h.append(item)
        summary=history_summary(dict(name="joint",history=h),truth,np.arange(11))
        self.assertEqual(summary["center_both_steps"],101)
        self.assertEqual(summary["common_steps"],list(range(0,101,5)))
        self.assertNotIn("first_loss",summary)

    @unittest.skipUnless((ROOT/"train/manifest.json").exists(),"needs cached data")
    def test_common_menu_prevents_push_shortcut(self):
        truth, aims = examples()
        self.assertEqual(menus(truth.astype(float), truth, aims)["common"]["solved"],4)
        scores = np.zeros_like(truth, dtype=float)
        self.assertFalse(np.any(decide(scores,truth,COMMON)))
        # Ignoring the first command or ignoring the starting position cannot
        # produce four successes using one common menu.
        for dimension in (0,1):
            invariant = np.repeat(truth.take([0],axis=dimension),2,axis=dimension)
            self.assertLessEqual(np.sum(decide(invariant,truth,COMMON)),2)
        # Each pair-specific binary decision can be solved by the same
        # position-only score order without learning the effect of the push.
        scores[:,0,COMMON] = [3,2,1]
        scores[:,1,COMMON] = [1,2,3]
        for p in (0,1):
            self.assertGreater(margins(scores[p][:,SHOTS[p]])[0],0)
        self.assertEqual(np.sum(decide(scores,truth,COMMON)),2)

    @unittest.skipUnless((ROOT/"train/planning_check.npz").exists(),"needs grid")
    def test_grid_and_inputs(self):
        base = ROOT/"train"
        home = json.loads((base/"manifest.json").read_text())["families"][LAYOUT]["layout"]["home_xy"]
        with np.load(base/"planning_check.npz") as f:
            y = f["truth"][LAYOUT,:,:,1].reshape(2,2,-1).transpose(1,0,2)
        self.assertEqual(grid_measurement(y.astype(np.float32),y)["perfect"],4)
        for mode in MODES:
            ctx,_ = read_family(base,LAYOUT,mode)
            grid = grid_context(ctx,home)
            self.assertIs(grid.z_observed,ctx.z_observed)
            self.assertEqual(grid.commands.shape[1],51)
            np.testing.assert_array_equal(grid.commands[:,:,:-7].numpy(),
                np.repeat(ctx.commands[:,:1,:-7].numpy(),51,axis=1))

    @unittest.skipUnless((OUT/"summary.json").exists(),"needs completed run")
    def test_saved_runs(self):
        truth,aims = examples()
        summary = json.loads((OUT/"summary.json").read_text())
        self.assertEqual(len(summary["methods"]),len(METHODS)*len(MODES))
        for name in METHODS:
            for mode in MODES:
                key = f"{name}_{mode}"
                saved = json.loads((OUT/key/"history.json").read_text())
                metrics = history_summary(saved,truth,aims)
                for k,v in metrics.items():
                    self.assertEqual(json.loads(json.dumps(v)),summary["methods"][key][k])


if __name__ == "__main__":
    unittest.main()
