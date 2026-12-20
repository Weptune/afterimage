"""Small CPU checks for the hidden-physics paired run. No optimization."""
import unittest

import numpy as np
import torch

from afterimage_wm.analyze_hidden import pair_rows
from afterimage_wm.build_hidden import make
from afterimage_wm.context_models import ContextNet, predict_xy as reference
from afterimage_wm.score_hidden import controls, metrics
from afterimage_wm.train_hidden import data_for, dataset, predict_xy, schedule


class FirstHiddenTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.z = make("dev","familiar","drag",9)
        cls.d = cls.z["inputs"]
        cls.t = cls.z["truth"]["twin"]
        cls.obs = cls.z["clips"]["observed"]

    def test_pair_schedule(self):
        ids = schedule(451,1536,25,"cpu")
        torch.testing.assert_close(ids[:,::2]+25,ids[:,1::2])
        self.assertTrue(((ids[:,::2]//25)%2==0).all())
        self.assertTrue((ids.reshape(len(ids),3,-1)//(512*25)==torch.arange(3)[None,:,None]).all())
        torch.testing.assert_close(ids,schedule(451,1536,25,"cpu"))
        with self.assertRaises(ValueError):
            dataset("test","cpu")

    def test_swap_equivalence_and_padding(self):
        data = data_for(self.d,self.obs,"cpu")
        flipped = data_for(self.d,self.obs[self.t],"cpu")
        start = self.d["bodies"][:,0,:2]
        for kind in ("direct","rollout"):
            model = ContextNet(kind,"context").eval()
            torch.nn.init.normal_(model.physics.fuse[-1].weight,std=.2)
            y = predict_xy(model,data,start)
            np.testing.assert_allclose(y,reference(model,data,start),atol=1e-6)
            np.testing.assert_allclose(y[self.t],predict_xy(model,flipped,start),atol=1e-6)
            blind = predict_xy(model,data,start,blank=True)
            np.testing.assert_allclose(blind,blind[self.t],atol=1e-6)
            self.assertGreater(np.max(abs(y-y[self.t])),1e-5)

    def test_interval_rows(self):
        paths = controls(self.d,self.obs)
        paths["direct_blind"] = np.stack([paths["nominal"]]*2)
        goals = self.z["goals"]["goals"]
        args = self.d,self.z["truth"],goals,paths
        stats = metrics(*args)
        rows,ids,err = pair_rows(*args,stats)
        self.assertAlmostEqual(rows["ceiling"].mean(),stats["blind"])
        self.assertAlmostEqual(rows["source_id"].mean(),stats["informed"])
        self.assertEqual(ids["direct_blind"].shape,(2,18,5,2))
        self.assertEqual(err["direct_blind"],0.)


if __name__=="__main__":
    unittest.main()
