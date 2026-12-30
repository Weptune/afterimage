"""No training or panels. Run as python -m unittest sandbox.pilot.general.branch_checks."""
import unittest

import numpy as np
import torch

from afterimage_wm.candidate_futures import CandidateFutures
from afterimage_wm.shared_futures import _contacts, _run
from .branch_benchmark import same


def ball(x,z=0.,vx=0.):
    return dict(kind='Ball',dynamic=True,size=[.1]*3,mass=1.,friction=.2,bounce=.8,
                pos=[x,1.,z],vel=[vx,0.,0.],spin=[.3,.2,.1])


def scene(bodies):
    floor = dict(kind='Mesh',asset='ground',dynamic=False,size=[20,1,20],rot=[0,0,0],
                 pos=[0,0,0],friction=.2,bounce=.6)
    mesh = dict(size=floor['size'],vertices=[-10,0,-10,10,0,-10,10,0,10,-10,0,10],
                indices=[0,1,2,0,2,3])
    return dict(gravity=0.,bodies=[*bodies,floor],meshes={'ground':mesh},floor=False,
                systems=dict(fields=[],joints=[],agents=[]))


@unittest.skipUnless(torch.cuda.is_available(), 'requires CUDA')
class BranchChecks(unittest.TestCase):
    def test_lost_contact_and_chain(self):
        bodies = [ball(0,vx=2),ball(.5),ball(.8),ball(1.1)] + [ball(3+i) for i in range(31)]
        solver = CandidateFutures(scene(bodies))
        plans = [[[0,-3,0,0]],[[0,1,0,0]],[[70,-1,0,0]],[[0,0,0,0]]]
        ref = solver.prepare_branches(bodies,1)
        self.assertGreater(int(ref.hits[0,0,1]),0)
        dense = solver.simulate(bodies,plans,1,mode='dense')
        self.assertFalse(dense[0]['contacts'])
        self.assertGreaterEqual(len(dense[1]['contacts']),3)
        same(dense,solver.simulate(bodies,plans,1,reference=ref))
        same(dense,solver.simulate(bodies,plans,1,mode='shared'))

    def test_simultaneous_contacts(self):
        # 2 is woken by 0 in the same step as the unchanged 1-2 contact.
        bodies = [ball(.115,-.114),ball(0,vx=2.5),ball(.115)]+[ball(i+2) for i in range(13)]
        solver = CandidateFutures(scene(bodies))
        plans = [[[0,0,0,2]]]
        dense = solver.simulate(bodies,plans,1,mode='dense')
        self.assertEqual(dense[0]['contacts'][:2],[[1,0,2,1],[1,1,2,1]])
        same(dense,solver.simulate(bodies,plans,1,mode='shared'))

    def test_legacy_frozen_field_and_spin(self):
        bodies = [ball(i*.25) for i in range(8)]
        solver = CandidateFutures(scene(bodies))
        rule = dict(mass=.75,friction=.3,bounce=.7,bias=[0,0,.2,0,0,0],
                    left=np.zeros((16,14)),right=np.zeros((6,16)))
        rule['left'][0,0]=rule['right'][2,0]=1
        program = dict(gravity=9.81,rules=[rule]*8)
        plans = [[[0,i,0,0],[57,0,0,.2],[99,0,1,0]] for i in range(7)]
        legacy = solver.simulate(bodies,plans,1,program)
        same(legacy,solver.simulate(bodies,plans,1,program,mode='dense'))
        same(legacy,solver.simulate(bodies,plans,1,program,mode='shared'))

    @torch.inference_mode()
    def test_revisions(self):
        bodies = [ball(i*.2) for i in range(39)]
        solver = CandidateFutures(scene(bodies))
        plans = [[[0,1,0,0],[53,1,0,0]],[[17,1,0,0]]]
        ref = solver.prepare_branches(bodies,1,plans=plans)
        for edits in [plans,plans[::-1],[[plans[0][0]],[[16,-1,0,0]]]]:
            same(solver.simulate(bodies,edits,1,mode='dense'),
                 solver.simulate(bodies,edits,1,reference=ref))
        altered = [dict(b) for b in bodies]
        altered[7]['vel'] = [-5,0,0]
        same(solver.simulate(altered,plans,1,mode='dense'),
             solver.simulate(altered,plans,1,reference=ref))
        rows,g,u,t = solver._inputs(bodies,plans,1,None)
        _,_,_,start,fallback = _run(solver,rows,g,u,t,ref)
        self.assertTrue((start==t).all() and (fallback==t).all())
        _,_,trace,_,fallback = _run(solver,rows,9.81,u,t,ref,record=True)
        self.assertTrue((fallback==0).all())
        self.assertTrue(torch.equal(trace,_run(solver,rows,9.81,u,t,record=True)[2]))
        for other,p,seconds in [(solver,plans,.5),(solver,plans[:1],1),
                                (CandidateFutures(scene(bodies)),plans,1)]:
            with self.assertRaises(ValueError):
                other.simulate(bodies,p,seconds,reference=ref)

    def test_limit_and_overflow(self):
        bodies = [ball(i*.2) for i in range(512)]
        solver = CandidateFutures(scene(bodies))
        plans = [[[0,1,0,0]]]
        same(solver.simulate(bodies,plans,.25,mode='dense'),
             solver.simulate(bodies,plans,.25,mode='shared'))
        with self.assertRaises(ValueError):
            CandidateFutures(scene(bodies+[ball(-1)]))
        with self.assertRaises(ValueError):
            solver.simulate(bodies,plans,.25,mode='warp')
        hits = torch.ones(2,20,20,dtype=torch.int16,device='cuda').triu(1)
        self.assertEqual([len(x) for x in _contacts(hits,list(range(20)))],[190,190])
