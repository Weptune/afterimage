"""Frozen transfer review on the existing B1.6 development split. No checkpoint search."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .fit_joint_stability import (ROOT,OUT,CONTROL,RANKED,STEPS,LAYOUT,load_model,setup,
                                  read_family,digest,write_json)
from .score_joint_stability import ALL
from .score_gate_b16 import truth
from .score_gate_b15 import TRIPLETS,AIM,choose,gather,bootstrap,PAIRS,aim_from_rgb
from .score_two_push import grid_context
from .mechanism import predict
from .mechanism_paths import paired
from .score_joint_choice import fresh_context,fresh_measurement


def decisions(utility,idx):
    success=gather(utility,idx)
    best=utility.max(-1)
    report=dict(aims=AIM[idx].tolist(),result=success.tolist(),success=float(success.mean()),
                exits=round(success.mean()*success.size*3),ci95=bootstrap(success))
    for factor,pairs in PAIRS.items():
        a,b=map(list,zip(*pairs))
        optimal=utility==best[...,None]
        need=(best[:,a]>0)&(best[:,b]>0)&~(optimal[:,a]&optimal[:,b]).any(-1)
        hits=(success==best)
        report[factor]=dict(eligible=int(need.sum()),solved=int((need&hits[:,a]&hits[:,b]).sum()))
    return report


def recommend(scores):
    # predict returns push, position, shot. The replay uses position-major order.
    z=np.asarray(scores)
    assert z.shape[1:]==(2,2,51) and np.isfinite(z).all()
    u=torch.from_numpy(z).sigmoid().numpy()[...,TRIPLETS].mean(-1)
    return choose(u.transpose(0,2,1,3).reshape(len(z),4,25))


def rgb_menu(out):
    with np.load(ROOT/"train"/f"frames_{LAYOUT:03d}.npz") as f:
        a,home,rgb,ids=(f[k] for k in ("first","home","rgb","frame_ids"))
    targets=np.array([aim_from_rgb(rgb[ids[j,0,0]],home,a[j%2]) for j in range(4)])
    results={}
    for key,folder in (("novel",out),("fresh",CONTROL)):
        menu=json.loads((folder/f"{key}.json").read_text())
        aims=np.array(menu["offsets_mm"])[:,1]
        order=np.lexsort((aims,abs(aims)))
        idx=order[abs(targets[:,None]-aims[order]).argmin(-1)]
        y=np.asarray(menu["exits"]).transpose(1,0,2,3).reshape(4,25,3)
        actual=y[np.arange(4),idx]
        results[key]=dict(aims=aims[idx].tolist(),exits=int(actual.sum()),perfect=int(actual.all(-1).sum()))
    return AIM[choose(-abs(targets[:,None]-AIM))],results


def swap_check(net,ctx,menu,recorded):
    result={}
    offsets=np.array(menu["offsets_mm"])
    exits=np.array(menu["exits"])
    for intervention in ("none","swap_delta","swap_mem"):
        z=paired(net,ctx,intervention)
        measured=fresh_measurement(z,offsets,exits)
        if intervention=="none":
            np.testing.assert_allclose(z,recorded["logits"],atol=1e-5,rtol=1e-5)
            assert measured["aims_mm"]==recorded["aims_mm"]
        original=np.asarray(recorded["aims_mm"])
        active=original!=original[::-1]
        measured["different_aims"]=int(active.sum())
        measured["donor_matches"]=int(((np.asarray(measured["aims_mm"])==original[::-1])&active).sum())
        measured["unchanged"]=int((np.asarray(measured["aims_mm"])==original).sum())
        result[intervention]=measured
    return result


@torch.inference_mode()
def run(out):
    parent=setup()["history"][-1]
    data=json.loads((out/"setup.json").read_text())
    assert data["start"]==parent["sha256"]
    base=ROOT/"val"
    sha=digest(base/"manifest.json")
    rows,controls,_=truth("val",sha)
    meta=json.loads((base/"manifest.json").read_text())
    features=json.loads((base/"features/index.json").read_text())
    assert features["dataset_sha256"]==sha and len(rows)==16
    u=rows[...,1].astype(bool)[...,TRIPLETS].mean(-1)
    controls["center"]=np.full(u.shape[:2],int(np.flatnonzero(AIM==0)[0]))
    report=dict(manifest=sha,cache=digest(base/"features/index.json"),code=digest(__file__),
                parent=parent["sha256"],controls_hash=digest(ROOT/"controls.json"),
                oracle=float(u.max(-1).mean()),methods={},controls={})
    for key,idx in controls.items():
        report["controls"][key]=decisions(u,idx)
    train_y,train_controls,_=truth("train",digest(ROOT/"train/manifest.json"))
    train_u=train_y[...,1].astype(bool)[...,TRIPLETS].mean(-1)
    report["layout08_rgb"]=decisions(train_u[[LAYOUT]],train_controls["rgb_geometry"][[LAYOUT]])
    anchors,report["other_rgb"]=rgb_menu(out)
    np.testing.assert_array_equal(anchors,report["layout08_rgb"]["aims"][0])
    assert report["controls"]["rgb_geometry"]["geometry"]["eligible"]==27
    ctxs={mode:[] for mode in ("imagined","observed")}
    for i,family in enumerate(meta["families"]):
        path=base/"features"/f"z_{i:03d}.npy"
        assert digest(path)==features["hashes"][path.name]
        frames=base/f"frames_{i:03d}.npz"
        assert digest(frames)==meta["sha256"][frames.name]
        for mode in ctxs:
            ctx,_=read_family(base,i,mode)
            ctxs[mode].append(grid_context(ctx,family["layout"]["home_xy"]))
    net=load_model(RANKED,parent).eval().requires_grad_(False)
    menu=json.loads((out/"novel.json").read_text())
    scores_local=json.loads((out/"summary.json").read_text())
    assert digest(out/"novel.json")==scores_local["novel"]
    ctx08=fresh_context(read_family(ROOT/"train",LAYOUT,"imagined")[0],menu["controls"])
    for mode,arm,rep in [(m,"parent",0) for m in ctxs]+ALL:
        name=f"{arm}_{mode}_{rep}"
        checksum=parent["sha256"]
        if arm!="parent":
            folder=(CONTROL if arm=="control" else out)/name
            path=folder/f"step_{STEPS}.pt"
            checksum=digest(path)
            assert checksum==json.loads((folder/"history.json").read_text())["checkpoints"][str(STEPS)]
            state=torch.load(path,map_location="cpu",weights_only=True)
            assert (mode,arm,rep,STEPS)==(state["mode"],state["arm"],state["rep"],state["step"])
            net.load_state_dict(state["state_dict"],strict=True)
        scores=np.stack([predict(net,ctx) for ctx in ctxs[mode]])
        record=decisions(u,recommend(scores))
        if arm!="parent" and mode=="imagined":
            record["swap"]=swap_check(net,ctx08,menu,scores_local["methods"][name]["novel"]["100"])
        ref=np.asarray(report["controls"]["rgb_geometry"]["result"])
        record.update(checkpoint=checksum,logits=scores.tolist(),vs_rgb_ci95=bootstrap(np.asarray(record["result"])-ref))
        report["methods"][name]=record
        print(name,record["exits"],"of 192, pairs",record["geometry"]["solved"],
              record["push"]["solved"],flush=True)
    write_json(out/"development.json",report)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=OUT)
    run(parser.parse_args().out)
