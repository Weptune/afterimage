"""Read-only inference interventions on the joint layout-08 checkpoints."""
from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np
import torch

from .fit_joint_choice import (OUT as SOURCE, ROOT, LAYOUT, RANKED, setup, load_model,
                               read_family, digest, write_json, rollout, DEVICE)
from .score_two_push import grid_context, grid_measurement
from .score_joint_choice import fresh_context, fresh_measurement
from .score_gate_b15 import TRIPLETS

OUT = Path("runs/gate-b16-mechanism")
CASES = dict(win=("control_imagined_2",100), prior=("control_imagined_2",95),
             repeat=("control_imagined_1",100), choice1=("choice_imagined_1",100),
             choice2=("choice_imagined_2",100), observed=("control_observed_1",100),
             observed_choice=("choice_observed_1",100))


def group(k):
    root=k.split(".")[0]
    if root=="blocks":
        return "reader" if k.split(".")[2].startswith("mem_") else "dynamics"
    return dict(in_proj="input",pos_emb="input",out_proj="output",final_norm="output",
                act_enc="action",mem_init="writer",mem_writer="writer",router="router",
                outcome_head="head")[root]


def hybrid(base,donor,select):
    if base.keys()!=donor.keys():
        raise ValueError("Different model structures")
    return {k:donor[k] if select(k) else v for k,v in base.items()}


def conditions():
    log=setup()
    trained=json.loads((SOURCE/"setup.json").read_text())
    assert log["history"][-1]["sha256"]==trained["start"]
    previous=json.loads((SOURCE/"summary.json").read_text())
    assert previous["setup"]==digest(SOURCE/"setup.json")
    assert previous["fresh"]==digest(SOURCE/"fresh.json")
    evidence=Path("docs/evidence/afterimage-wm-joint-choice")
    assert digest(SOURCE/"summary.json")==digest(evidence/"summary.json")
    extra=json.loads((SOURCE/"fresh.json").read_text())
    base=ROOT/"train"
    assert extra["manifest"]==digest(base/"manifest.json")
    home=json.loads((base/"manifest.json").read_text())["families"][LAYOUT]["layout"]["home_xy"]
    contexts={}
    for mode in ("imagined","observed"):
        ctx,_=read_family(base,LAYOUT,mode)
        contexts[mode]=dict(grid=grid_context(ctx,home),fresh=fresh_context(ctx,extra["controls"]))
    states,expected,hashes={},{},{}
    for key,(name,t) in CASES.items():
        path=SOURCE/name
        archive=previous["methods"][name]
        assert digest(path/"history.json")==archive["history"]
        saved=json.loads((path/"history.json").read_text())
        file=path/f"step_{t}.pt"
        hashes[key]=digest(file)
        assert hashes[key]==saved["checkpoints"][str(t)]
        pack=torch.load(file,weights_only=True,map_location="cpu")
        assert pack["step"]==t and name==f"{pack['arm']}_{pack['mode']}_{pack['rep']}"
        states[key]=pack["state_dict"]
        expected[key]=dict(grid=archive["grid"][str(t)])
        if t==100:
            expected[key]["fresh"]=archive["fresh"]
    net=load_model(RANKED,log["history"][-1]).eval().requires_grad_(False)
    assert net.spec.sparse_mode=="persistent" and net.spec.use_memory
    return net,states,contexts,expected,hashes,previous,extra


def compact(z,kind,prior,extra):
    if not np.isfinite(z).all():
        raise ValueError("Nonfinite logits")
    if kind=="grid":
        exits=np.array(prior["exits"])[...,TRIPLETS]
        m=grid_measurement(z,np.array(prior["exits"]))
        score=torch.from_numpy(z).sigmoid().numpy()[...,TRIPLETS].mean(-1)
    else:
        exits=np.array(extra["exits"])
        m=fresh_measurement(z,np.array(extra["offsets_mm"]),exits)
        score=torch.from_numpy(z).sigmoid().numpy().reshape(2,2,25,3).mean(-1)
    # Positive when best fully robust aim scores higher than all imperfect aims.
    perfect=exits.all(-1)
    gap=np.where(perfect,score,-np.inf).max(-1)-np.where(perfect,-np.inf,score).max(-1)
    m["margin"]=gap.tolist()
    m["exits"]=round(12*m["success"])
    return m


def predict(net,ctx,intervention="none"):
    ids=list(range(ctx.commands.size(1)))
    return torch.stack([rollout(net,ctx,ids,push=p,intervention=intervention)
                        for p in (0,1)]).cpu().numpy()


def evaluate(net,contexts,prior,extra,fn=predict):
    return {key:compact(fn(net,c),key,prior,extra) for key,c in contexts.items()}


def counts(m):
    return [v["exits"] for v in m.values()]


def verify(m,expected):
    for k,v in expected.items():
        np.testing.assert_allclose(m[k]["logits"],v["logits"],rtol=1e-5,atol=1e-5)
        assert m[k]["aims_mm"]==v["aims_mm"] and m[k]["success"]==v["success"]


@torch.inference_mode()
def run():
    start=time.monotonic()
    net,states,contexts,expected,hashes,prior,extra=conditions()
    OUT.mkdir(parents=True,exist_ok=False)
    result=dict(hashes=hashes,code=digest(__file__),source=digest(SOURCE/"summary.json"),
                cases=CASES,baseline={},swaps={},groups={})
    keys=sorted(set(map(group,states["win"])))
    for k in keys:
        result["groups"][k]=[s for s in states["win"] if group(s)==k]
    for case,weights in states.items():
        net.load_state_dict(weights)
        mode="observed" if case.startswith("observed") else "imagined"
        m=evaluate(net,contexts[mode],prior,extra)
        verify(m,expected[case])
        result["baseline"][case]=m
        print("base",case,counts(m),round(time.monotonic()-start),flush=True)
    write_json(OUT/"weights.json",result)
    for failed in ("prior","repeat","choice1","choice2"):
        s=result["swaps"][failed]={}
        for k in keys:
            select=lambda key: group(key)==k
            a,b=states["win"],states[failed]
            delta=sum(float((v.double()-b[key].double()).square().sum())
                      for key,v in a.items() if select(key))**.5
            if delta==0:
                s[k]=dict(norm=0,repair=result["baseline"][failed],damage=result["baseline"]["win"])
            else:
                s[k]=dict(norm=delta)
                for label,base,donor in (("repair",b,a),("damage",a,b)):
                    net.load_state_dict(hybrid(base,donor,select),strict=True)
                    s[k][label]=evaluate(net,contexts["imagined"],prior,extra)
            print(failed,k,"repair",counts(s[k]["repair"]),"damage",counts(s[k]["damage"]),
                  round(time.monotonic()-start),flush=True)
            write_json(OUT/"weights.json",result)
    assert all(digest(SOURCE/name/f"step_{t}.pt")==hashes[k] for k,(name,t) in CASES.items())


if __name__=="__main__":
    run()
