"""Score the original ranking controls and three variants at a fixed set of steps."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .fit_joint_stability import (OUT,CONTROL,RANKED,ROOT,LAYOUT,RUNS,TAIL,KEEP,STEPS,
                                  configure,setup,examples,digest,write_json,load_model,read_family)
from .score_joint_choice import audit_history,verdict,fresh_context,fresh_measurement,bounds
from .score_two_push import grid_context,grid_measurement
from .score_gate_b15 import TRIPLETS,GRID_MM
from .mechanism import predict

CONTROLS=[("imagined","control",1),("imagined","control",2),("observed","control",1)]
ALL=CONTROLS+RUNS


def assess(audit,grids,novel,fresh):
    result=verdict(audit,grids)
    tail=[str(t) for t in TAIL]
    result["novel_perfect"]=[novel[t]["perfect"] for t in tail]
    result["novel_exits"]=[round(12*novel[t]["success"]) for t in tail]
    result["grid_exits"]=[round(12*grids[t]["success"]) for t in tail]
    result["all_menus_at_end"]=all(x==4 for x in (
        result["last_five"]["common"][-1],result["last_five"]["all"][-1],
        result["perfect_grid"][-1],result["novel_perfect"][-1],fresh["perfect"]))
    result["full_stability"]=bool(result["pass_every_grid_check"] and
                                 min(result["novel_perfect"])==4 and fresh["perfect"]==4)
    result["training_perfect_updates"]=sum(x==4 for x in audit["common_every_step"][1:])
    result["full_menu_perfect_steps"]=[int(t) for t,m in audit["menus"].items() if m["all"]["solved"]==4]
    return result


def transfers(ctx,home,fresh,novel):
    grid=grid_context(ctx,home)
    old=fresh_context(ctx,fresh["controls"])
    new=fresh_context(ctx,novel["controls"])
    offsets=[v.commands[0,:,-1,1] for v in (ctx,grid,old,new)]
    assert len(torch.unique(torch.cat(offsets)))==sum(map(len,offsets))
    for menu in (fresh,novel):
        mm=np.array(menu["offsets_mm"])
        np.testing.assert_allclose(np.diff(mm,axis=1),5)
        np.testing.assert_allclose(np.array(menu["controls"])[:,0,1],
                                   home[1]+mm.reshape(-1)/1000,atol=1e-7)
    return grid,old,new


def fixed_parameters(current,original,active):
    changed=[]
    for k,tensor in current.items():
        if not torch.equal(tensor,original[k]):
            if k not in active or k.startswith("router."):
                raise ValueError(f"Change to frozen parameter {k}")
            changed.append(k)
    assert changed
    return changed


def measure(net,ctx,menu):
    return fresh_measurement(predict(net,ctx),np.array(menu["offsets_mm"]),np.array(menu["exits"]))


@torch.inference_mode()
def run(out):
    parent=setup()["history"][-1]
    spec=json.loads((out/"setup.json").read_text())
    assert spec["start"]==parent["sha256"] and spec["tail"]==TAIL and spec["keep"]==KEEP
    assert spec["runs"]==[list(r) for r in RUNS]
    for filename,sha in spec["sources"].items():
        assert digest(Path(__file__).with_name(filename))==sha
    assert spec["control"]==digest(CONTROL/"summary.json")
    original=json.loads((CONTROL/"summary.json").read_text())
    assert original["fresh"]==digest(CONTROL/"fresh.json")
    fresh=json.loads((CONTROL/"fresh.json").read_text())
    novel=json.loads((out/"novel.json").read_text())
    assert novel["code"]==digest(Path(__file__).with_name("stability_menu.py"))
    assert novel["seed"]==spec["new_menu_seed"]
    base=ROOT/"train"
    assert digest(base/"manifest.json")==novel["manifest"]==fresh["manifest"]
    home=json.loads((base/"manifest.json").read_text())["families"][LAYOUT]["layout"]["home_xy"]
    truth,aims=examples()
    grid_y=np.asarray(original["exits"])
    np.testing.assert_array_equal(GRID_MM,original["grid_mm"])
    result=dict(code=digest(__file__),spec=digest(out/"setup.json"),novel=digest(out/"novel.json"),
                bounds=dict(grid=bounds(grid_y[...,TRIPLETS].mean(-1)),
                            novel=bounds(np.asarray(novel["exits"]).mean(-1)),
                            fresh=bounds(np.asarray(fresh["exits"]).mean(-1))),methods={})
    net=load_model(RANKED,parent)
    reference={k:v.cpu().clone() for k,v in net.state_dict().items()}
    policy={}
    for arm in ("lower","select","dynamics"):
        _,policy[arm]=configure(net,arm)
    net.requires_grad_(False)
    contexts={}
    for mode in ("imagined","observed"):
        ctx,_=read_family(base,LAYOUT,mode)
        contexts[mode]=(ctx,*transfers(ctx,home,fresh,novel))
    initial={}
    for mode,arm,rep in ALL:
        name=f"{arm}_{mode}_{rep}"
        control=arm=="control"
        folder=(CONTROL if control else out)/name
        saved=json.loads((folder/"history.json").read_text())
        assert (saved["mode"],saved["arm"],saved["rep"])==(mode,arm,rep)
        if not control:
            assert saved["policy"]==policy[arm]
        else:
            assert digest(folder/"history.json")==original["methods"][name]["history"]
        active=policy["lower" if control else arm]["names"]
        start=saved["history"][0]["full"]
        np.testing.assert_allclose(initial.setdefault(mode,start),start,atol=1e-5,rtol=1e-5)
        audit=audit_history(saved,truth,aims)
        ctx,grid,old,new=contexts[mode]
        grids,unseen={},{}
        for t in KEEP:
            path=folder/f"step_{t}.pt"
            assert saved["checkpoints"][str(t)]==digest(path)
            pack=torch.load(path,map_location="cpu",weights_only=True)
            assert (pack["mode"],pack["arm"],pack["rep"],pack["step"])==(mode,arm,rep,t)
            changes=fixed_parameters(pack["state_dict"],reference,active)
            net.load_state_dict(pack["state_dict"],strict=True)
            np.testing.assert_allclose(predict(net,ctx),saved["history"][t]["full"],
                                       rtol=1e-5,atol=1e-5)
            grids[str(t)]=grid_measurement(predict(net,grid),grid_y)
            if control:
                ref=original["methods"][name]["grid"][str(t)]
                np.testing.assert_allclose(grids[str(t)]["logits"],ref["logits"],rtol=1e-5,atol=1e-5)
                assert grids[str(t)]["aims_mm"]==ref["aims_mm"]
            if t in TAIL:
                unseen[str(t)]=measure(net,new,novel)
            if t==STEPS:
                final=measure(net,old,fresh)
                if control:
                    assert final["aims_mm"]==original["methods"][name]["fresh"]["aims_mm"]
        summary=assess(audit,grids,unseen,final)
        counted=sum(reference[k].numel() for k in changes)
        result["methods"][name]=dict(audit=audit,grid=grids,novel=unseen,fresh=final,
             verdict=summary,history=digest(folder/"history.json"),changed_tensors=changes,
             elements_in_changed_tensors=counted)
        write_json(out/"summary.json",result)
        print(name,"3/11/grid/new"," ".join("".join(map(str,s)) for s in
              (summary["last_five"]["common"],summary["last_five"]["all"],
               summary["perfect_grid"],summary["novel_perfect"])),
              "final exits",summary["grid_exits"][-1],round(12*final["success"]),
              summary["novel_exits"][-1],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=OUT)
    run(parser.parse_args().out)
