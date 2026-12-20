"""Controlled parameter sets, untuned actions and reproducible score checks."""
import json
import unittest

import numpy as np
import torch

from afterimage_wm.fit_joint_stability import (ARMS,CONTROL,OUT,TAIL,allowed,configure,
                                                examples,setup,load_model,RANKED,digest)
from afterimage_wm.score_joint_stability import (ALL,assess,transfers,ROOT,LAYOUT,read_family,
        audit_history,grid_measurement,fresh_measurement,fixed_parameters)
from afterimage_wm.stability_menu import offsets,GRID_MM


class StabilityTest(unittest.TestCase):
    def test_review_order(self):
        from afterimage_wm.review_stability import recommend,decisions,TRIPLETS
        z=np.zeros((1,2,2,51),np.float32)
        for p in (0,1):
            for a in (0,1):
                z[0,p,a,TRIPLETS[2*a+p]]=5.
        ids=recommend(z)
        np.testing.assert_array_equal(ids,[[0,1,2,3]])
        u=np.eye(25)[None,:4]
        y=decisions(u,ids)
        self.assertEqual(y["exits"],12)
        self.assertEqual(y["geometry"],dict(eligible=2,solved=2))
        self.assertEqual(y["push"],dict(eligible=2,solved=2))

    @unittest.skipUnless((OUT/"development.json").exists(),"requires development predictions")
    def test_development(self):
        from afterimage_wm.review_stability import recommend,decisions,TRIPLETS
        s=json.loads((OUT/"development.json").read_text())
        with np.load(ROOT/"val"/"planning_check.npz") as f:
            u=f["truth"][...,1][...,TRIPLETS].mean(-1)
        self.assertEqual(len(s["methods"]),len(ALL)+2)
        self.assertEqual(s["layout08_rgb"]["exits"],12)
        for key,item in s["methods"].items():
            actual=decisions(u,recommend(np.array(item["logits"],np.float32)))
            for field,value in actual.items():
                self.assertEqual(item[field],value)
            if "imagined" in key and not key.startswith("parent"):
                self.assertEqual(set(item["swap"]),{"none","swap_mem","swap_delta"})

    def test_membership(self):
        for k in ("blocks.1.norm1.bias","blocks.1.proj.weight","blocks.1.qkv.weight"):
            self.assertTrue(all(allowed(k,a) for a in ARMS))
        for k in ("out_proj.1.weight","final_norm.bias","pos_emb","in_proj.0.weight",
                  "outcome_head.mlp.0.bias","router.head.0.bias"):
            self.assertTrue(allowed(k,"lower"))
            self.assertFalse(allowed(k,"select") or allowed(k,"dynamics"))
        self.assertTrue(allowed("in_proj.1.weight","select"))
        self.assertFalse(allowed("in_proj.1.weight","dynamics"))
        for k in ("act_enc.net.0.weight","blocks.0.ff.0.weight","mem_init",
                  "mem_writer.kv_proj.weight","blocks.3.mem_q.weight"):
            self.assertFalse(allowed(k,"select"))
            self.assertTrue(allowed(k,"dynamics"))

    def test_check_changes(self):
        original=dict(a=torch.zeros(1),b=torch.zeros(1))
        changed=dict(a=torch.ones(1),b=torch.zeros(1))
        self.assertEqual(fixed_parameters(changed,original,["a"]),["a"])
        with self.assertRaises(ValueError):
            fixed_parameters(changed,original,["b"])

    def test_stability_and_generalization(self):
        menus={str(t):{k:dict(solved=4) for k in ("common","all","other")} for t in TAIL}
        audit=dict(menus=menus,common_every_step=[4]*101)
        grid={str(t):dict(perfect=4,success=1.) for t in TAIL}
        novel={str(t):dict(perfect=4,success=1.) for t in TAIL}
        fresh=dict(perfect=4)
        self.assertTrue(assess(audit,grid,novel,fresh)["full_stability"])
        novel["90"]["perfect"]=3
        summary=assess(audit,grid,novel,fresh)
        self.assertTrue(summary["pass_local"] and summary["all_menus_at_end"])
        self.assertFalse(summary["full_stability"])
        menus["95"]["common"]["solved"]=2
        self.assertFalse(assess(audit,grid,novel,fresh)["pass_local"])

    @unittest.skipUnless((OUT/"novel.json").exists(),"requires cached layout")
    def test_commands(self):
        data=json.loads((OUT/"novel.json").read_text())
        old=json.loads((CONTROL/"fresh.json").read_text())
        _,aims=examples()
        prior=np.r_[aims,np.ravel(old["offsets_mm"])]
        mm=offsets(prior,data["seed"])
        np.testing.assert_array_equal(mm,data["offsets_mm"])
        self.assertGreaterEqual(abs(mm.reshape(-1,1)-np.r_[prior,GRID_MM]).min(),.25)
        self.assertTrue((np.array(data["exits"]).all(-1).any(-1)).all())
        base=ROOT/"train"
        home=json.loads((base/"manifest.json").read_text())["families"][LAYOUT]["layout"]["home_xy"]
        for mode in ("imagined","observed"):
            ctx,_=read_family(base,LAYOUT,mode)
            for menu in transfers(ctx,home,old,data):
                self.assertIs(ctx.z_observed,menu.z_observed)
                self.assertTrue(torch.equal(menu.commands[:,:,:-7],ctx.commands[:,:1,:-7].expand_as(menu.commands[:,:,:-7])))

    @unittest.skipUnless((OUT/"setup.json").exists(),"requires local checkpoint")
    @torch.inference_mode()
    def test_rates(self):
        net=load_model(RANKED,setup()["history"][-1])
        for arm in ARMS:
            opt,policy=configure(net,arm)
            expected=[1e-4/3,3e-5/3] if arm=="lower" else [1e-4]
            self.assertEqual(policy["rates"],expected)
            self.assertEqual(policy["count"],sum(p.numel() for p in net.parameters() if p.requires_grad))
            self.assertEqual(len(policy["names"]),sum(len(g["params"]) for g in opt.param_groups))

    @unittest.skipUnless((OUT/"summary.json").exists(),"requires completed transfer scores")
    def test_results(self):
        s=json.loads((OUT/"summary.json").read_text())
        self.assertEqual(len(s["methods"]),len(ALL))
        novel=json.loads((OUT/"novel.json").read_text())
        grid_y=np.array(json.loads((CONTROL/"summary.json").read_text())["exits"])
        fresh=json.loads((CONTROL/"fresh.json").read_text())
        truth,aims=examples()
        for mode,arm,rep in ALL:
            name=f"{arm}_{mode}_{rep}"
            result=s["methods"][name]
            folder=(CONTROL if arm=="control" else OUT)/name
            self.assertEqual(digest(folder/"history.json"),result["history"])
            saved=json.loads((folder/"history.json").read_text())
            audit=audit_history(saved,truth,aims)
            self.assertEqual(result["audit"],audit)
            for grid in result["grid"].values():
                self.assertEqual(grid,grid_measurement(np.array(grid["logits"],np.float32),grid_y))
            for menu,scores in [(novel,list(result["novel"].values())),(fresh,[result["fresh"]])]:
                for m in scores:
                    self.assertEqual(m,fresh_measurement(np.array(m["logits"],np.float32),
                                     np.array(menu["offsets_mm"]),np.array(menu["exits"])))
            self.assertEqual(result["verdict"],assess(audit,result["grid"],result["novel"],result["fresh"]))
