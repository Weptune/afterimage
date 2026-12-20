"""Mechanistic replay tests, including independent scoring of every intervention."""
import json
import unittest
import numpy as np
import torch

from afterimage_wm.mechanism import OUT,SOURCE,group,hybrid,compact,digest
from afterimage_wm.mechanism_heads import transplant


class MechanismTest(unittest.TestCase):
    def test_group_boundaries(self):
        self.assertEqual(group("blocks.2.mem_q.weight"),"reader")
        self.assertEqual(group("blocks.2.qkv.weight"),"dynamics")
        self.assertEqual(group("mem_init"),"writer")
        self.assertEqual(group("pos_emb"),"input")
        a={"act_enc.net.0.weight":0,"pos_emb":1}
        b={"act_enc.net.0.weight":2,"pos_emb":3}
        self.assertEqual(hybrid(a,b,lambda k:group(k)=="input"),
                         {"act_enc.net.0.weight":0,"pos_emb":3})
        self.assertEqual(a["pos_emb"],1)

    def test_single_head_slice(self):
        a={"blocks.0."+k:torch.zeros(shape) for k,shape in
           [("qkv.weight",(24,8)),("qkv.bias",(24,)),("proj.weight",(8,8)),("proj.bias",(8,))]}
        b={k:torch.ones_like(v) for k,v in a.items()}
        edited=transplant(a,b,0,2,4)
        mask=torch.tensor([0,0,0,0,1,1,0,0],dtype=torch.float32)
        torch.testing.assert_close(edited["blocks.0.qkv.bias"],mask.repeat(3))
        torch.testing.assert_close(edited["blocks.0.qkv.weight"],mask.repeat(3)[:,None].expand(24,8))
        torch.testing.assert_close(edited["blocks.0.proj.weight"],mask.expand(8,8))
        self.assertEqual(edited["blocks.0.proj.bias"].sum().item(),0.)
        self.assertTrue(all((x==0).all() for x in a.values()))

    @unittest.skipUnless((OUT/"window.json").exists(),"needs saved interventions")
    def test_frozen_archives(self):
        prev=json.loads((SOURCE/"summary.json").read_text())
        extra=json.loads((SOURCE/"fresh.json").read_text())
        w=json.loads((OUT/"weights.json").read_text())
        for key,(name,t) in w["cases"].items():
            self.assertEqual(digest(SOURCE/name/f"step_{t}.pt"),w["hashes"][key])
        self.assertEqual(len(w["swaps"]),4)
        self.assertEqual(len(w["groups"]),8)
        for case in w["swaps"].values():
            self.assertEqual(case["router"]["norm"],0)
        def verify(d):
            if not isinstance(d,dict):
                return
            if set(d)=={"grid","fresh"}:
                for menu,m in d.items():
                    z=np.asarray(m["logits"],dtype=np.float32)
                    self.assertEqual(compact(z,menu,prev,extra),m)
                return
            for item in d.values():
                verify(item)
        for filename in ("weights","paths","detail","heads","attention","window","timing"):
            data=json.loads((OUT/(filename+".json")).read_text())
            self.assertEqual(data["hashes"],w["hashes"])
            verify(data)
        self.assertEqual(len(data["timing"]),20)
        self.assertEqual(len(data["mode"]),7)
        self.assertEqual(len(data["cross"]),9)
        self.assertEqual(len(json.loads((OUT/"attention.json").read_text())["components"]),8)
        self.assertEqual(len(json.loads((OUT/"heads.json").read_text())["heads"]),16)
        self.assertEqual(len(json.loads((OUT/"detail.json").read_text())["factorial"]),16)
        paths=json.loads((OUT/"paths.json").read_text())
        windows=json.loads((OUT/"window.json").read_text())
        self.assertEqual(len(windows["windows"]),13)
        self.assertEqual(len(windows["cross"]),3)
        self.assertEqual(len(windows["components"]),5)
        for menu in ("grid","fresh"):
            for direction,phase in (("repair","prior_win_last"),("damage","prior_win_first")):
                np.testing.assert_allclose(windows["windows"]["0_7"][direction][menu]["logits"],
                                           paths["phases"][phase][menu]["logits"],atol=1e-5,rtol=1e-5)
            swapped=paths["paths"]["swap_delta"][menu]
            opposite=np.asarray(w["baseline"]["win"][menu]["aims_mm"])[::-1]
            np.testing.assert_array_equal(swapped["aims_mm"],opposite)
            for section,key in (("paths","none"),("phases","self"),("routes","self")):
                np.testing.assert_allclose(paths[section][key][menu]["logits"],
                                           w["baseline"]["win"][menu]["logits"],atol=1e-5,rtol=1e-5)
