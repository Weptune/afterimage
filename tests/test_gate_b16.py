"""B1.6 storage, observation boundaries and matched-branch checks."""
import unittest
from pathlib import Path
import tempfile

import numpy as np
import torch

from afterimage_wm.data_gate_b16 import ROOT, read_family


class B16DataTest(unittest.TestCase):
    def test_private_targets_and_time_alignment(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            (root/"features").mkdir()
            # A distinct constant code for each target frame lets us spot off-by-one
            # errors and accidental exposure of future feature rows.
            ids=np.arange(4*2*18).reshape(4,2,18)
            bank=np.broadcast_to(np.arange(ids.size,dtype=np.float16)[:,None,None],(ids.size,1,1))
            np.save(root/"features/z_000.npy",bank)
            np.savez(root/"frames_000.npz",frame_ids=ids,home=[.1,.2],
                     first=np.arange(40).reshape(2,10,2),menu=np.zeros((2,7,2)))
            np.savez(root/"truth_000.npz",labels=np.zeros((4,2,5)),hidden_xy=np.ones((4,2)),
                     reveal=np.zeros((4,2,7,4)))
            for mode,t in (("imagined",0),("observed",6)):
                ctx,labels=read_family(root,0,mode,[1])
                np.testing.assert_array_equal(ctx.z_observed[...,0,0].numpy(),ids[:,0,:t+1])
                np.testing.assert_array_equal(labels.z_future[...,0,0].numpy(),ids[:,1:2,t+1:])
                self.assertEqual(ctx.commands.shape[2],labels.z_future.shape[2])
                self.assertFalse(hasattr(ctx,"hidden_xy"))
                self.assertFalse(hasattr(ctx,"exit"))
            with self.assertRaises(ValueError):
                read_family(root,0,"invalid")
            with self.assertRaises(ValueError):
                read_family(root,0,"observed",[-1])

    @unittest.skipUnless((ROOT/"val/features/index.json").exists(),"needs frozen dataset")
    def test_actual_crossed_views(self):
        for split in ("train","val"):
            a,ta=read_family(ROOT/split,0,"imagined",[0,4])
            b,tb=read_family(ROOT/split,0,"observed",[0,4])
            self.assertTrue(torch.equal(a.z_observed, b.z_observed[:,:1]))
            self.assertTrue(torch.equal(a.commands[:2],a.commands[2:]))
            self.assertTrue(torch.equal(a.commands[:,:,6:],b.commands))
            self.assertTrue(torch.equal(ta.z_future[:,:,6:],tb.z_future))
            self.assertTrue(torch.equal(ta.contact,tb.contact))
            self.assertTrue(torch.equal(ta.exit,tb.exit))
            self.assertTrue(torch.equal(a.z_observed[0],a.z_observed[1]))
            self.assertFalse(torch.equal(a.z_observed[0],a.z_observed[2]))
            self.assertTrue(torch.equal(b.z_observed[0,-1],b.z_observed[2,-1]))
            self.assertTrue(torch.equal(b.z_observed[:,1:],ta.z_future[:,0,:6].float()))


if __name__=="__main__":
    unittest.main()
