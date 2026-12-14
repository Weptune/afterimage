from collections import Counter
from dataclasses import replace
import unittest
import numpy as np
import torch

from afterimage import fourdoor_active as fa
from scripts.second_question import ID, TRUE, BOARDS, classes, move, calibrate, decoder_score, experiment
from scripts.visual_worlds import trials, observe
from scripts.visual_inspection import plan, decide, planner, visual_filter, VIEWS, templates
from scripts.register_inspection import estimate, reader, shift
from scripts.board_mixture import Board,likelihoods
from scripts.alignment_test import offsets,mixed_angles
from scripts.check_second_question import parse
from scripts.active_matched import features


class PhysicalTests(unittest.TestCase):
    def test_classes_and_calibration(self):
        groups=classes()
        self.assertEqual(len(set(groups.values())),6)
        for op in BOARDS:
            self.assertEqual(len(groups[op]),4)
            for bay in ID:
                self.assertEqual({q[bay] for q in groups[op]},set(ID))
                for other in groups[op]:
                    for board in BOARDS:
                        self.assertEqual(fa.pairing(move(board,op)),fa.pairing(move(board,other)))
        alternatives=[next(p for p in groups[q] if p!=q) for q in TRUE]
        self.assertEqual(calibrate(alternatives,[q[0] for q in TRUE]),TRUE)
        with self.assertRaises(ValueError):
            calibrate(alternatives, [1]*4)

    def test_physical_and_observational(self):
        table=np.eye(4)[np.array(TRUE)]
        for d in (1,2):
            result=experiment(table,d)
            self.assertEqual(result["counts"]["rounded"]["literal"],result["n"])
            self.assertEqual(result["counts"]["calibrated"]["optimal"],result["n"])
        self.assertEqual(decoder_score([ID]*24,BOARDS),24)
        self.assertEqual(decoder_score(BOARDS,BOARDS),96)


class VisualTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.lay,cls.pair=next(trials())
        traces=[observe(cls.lay,c) for c in cls.pair]
        cls.img=tuple(torch.from_numpy(np.stack(xs)) for xs in zip(*traces))

    def test_balance_and_sampling(self):
        counts=Counter()
        for layout,(c,d) in trials():
            self.assertEqual((c.swaps,c.offer,c.fault,c.now,c.wheel),(d.swaps,d.offer,d.fault,d.now,d.wheel))
            self.assertNotEqual(c.best(),d.best())
            counts[c.swaps,c.fault,c.offer]+=1
        self.assertEqual(len(counts),720)
        self.assertEqual(set(counts.values()),{1})
        self.assertFalse({l.seed for l,_ in trials()} & {l.seed for l,_ in trials(12000)})

    def test_visible_history_and_yaw(self):
        pre=self.img[0]
        self.assertFalse(torch.equal(pre[0,1],pre[1,1]))
        self.assertTrue(torch.equal(pre[0,2:],pre[1,2:]))
        shifted=observe(replace(self.lay,yaw=np.deg2rad(3)),self.pair[0])[0]
        self.assertFalse(np.array_equal(shifted,pre[0].numpy()))
        ref=templates()["offer"][0]
        self.assertEqual(estimate(pre[:,-1],ref).tolist(),[0,0])
        self.assertTrue(torch.equal(pre,shift(pre,torch.zeros(2,dtype=torch.long))))

    @torch.no_grad()
    def test_no_peeking_and_physical_action(self):
        nets,model,signs=reader(),planner(1),visual_filter()
        pre,photos,now=self.img
        a,send,*_=decide(pre,photos,now,nets,model,signs,"supervised")
        self.assertEqual(a.tolist(),[0,1])
        changed=photos.clone()
        changed[[0,1],1-a]=255
        other=decide(pre,changed,now,nets,model,signs,"supervised")
        self.assertTrue(np.array_equal(send,other[1]))
        for i,c in enumerate(self.pair):
            ep=fa.build(self.lay,c,int(a[i]),int(send[i]))
            self.assertTrue(ep["success"])
            self.assertTrue(np.array_equal(ep["inputs"][ep["timeline"].photo],photos[i,a[i]]))
        blind=plan(pre,nets,model,"erase")[0]
        self.assertEqual(int(blind[0]),int(blind[1]))

    def test_mixture_has_no_source_labels_in_likelihood(self):
        x=tuple(z[:4] for z in features([1])[0])
        b=Board().boards
        model=planner(2)
        original=likelihoods(model,b,x)
        changed=likelihoods(model,b,(None,*x[1:4],None,None))
        self.assertTrue(torch.equal(original,changed))
        self.assertTrue(torch.allclose(original.exp().sum(-1),torch.ones_like(original[...,0])))
        self.assertFalse(torch.equal(original[:,0],original[:,2]))

    def test_alignment_cannot_see_the_early_route(self):
        pre=self.img[0]
        edited=pre.clone()
        edited[:,:2]=255-edited[:,:2]
        for method,v in offsets(pre).items():
            self.assertTrue(torch.equal(v,offsets(edited)[method]))
            self.assertEqual(v.tolist(),[0,0])
        self.assertEqual(set(Counter(mixed_angles()).values()),{60})
        self.assertEqual(len(set(mixed_angles())),12)

    def test_case_identifier_recovery(self):
        for lay,pair in trials(14000):
            for c in pair:
                self.assertEqual(parse(c.id)[-1],c.at_fault)
                self.assertEqual(parse(c.id)[0],c.route0)
