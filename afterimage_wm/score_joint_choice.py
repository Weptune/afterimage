"""Verify supervised decisions, then replay fixed checkpoints at untrained aims."""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import torch

from .fit_joint_choice import (OUT,PREVIOUS,ROOT,LAYOUT,COMMON,RANKED,STEPS,RUNS,TAIL,
                               setup,load_model,read_family,examples,rollout,digest,write_json)
from .score_two_push import grid_context,grid_measurement,menus
from .score_gate_b15 import GRID_MM,TRIPLETS


def audit_history(saved,truth,aims):
    """Independently reconstruct the two losses and check every logged decision."""
    y = truth[:,:,COMMON]
    assert np.all(y.sum(-1)==1)
    history = saved["history"]
    assert len(history)==STEPS+1
    z = np.array([r["logits"] for r in history])
    assert z.shape==(STEPS+1,2,2,3) and np.isfinite(z).all()
    sign = y[:,0].astype(int)-y[:,1].astype(int)
    across = ((z[:,:,0]-z[:,:,1])*sign)[:,sign!=0]
    assert across.shape==(STEPS+1,4)
    winners = z[:,y].reshape(-1,2,2,1)
    losers = z[:,~y].reshape(-1,2,2,2)
    within = (winners-losers).reshape(-1,8)
    rank = np.logaddexp(0,-across).mean(1)
    choice = np.logaddexp(0,-within).mean(1)
    total = rank + choice if saved["arm"]=="choice" else rank
    for key,computed in (("rank",rank),("choice",choice),("loss",total)):
        np.testing.assert_allclose([r[key] for r in history],computed,rtol=1e-5,atol=1e-6)
    decisions = {}
    for step,r in enumerate(history):
        assert r["step"]==step
        if step<STEPS:
            assert np.isfinite(r["grad"])
        assert ("full" in r)==(step%5==0)
        if step%5==0:
            result=menus(np.asarray(r["full"]),truth,aims)
            for k,v in result.items():
                assert v["success"]==r[k]
            decisions[str(step)]=result
    assert set(decisions)==set(saved["checkpoints"])
    return dict(menus=decisions,
                common_every_step=(within.reshape(-1,4,2).min(-1)>0).sum(1).tolist(),
                choice_margin=within.min(1).tolist(),rank_margin=across.min(1).tolist(),
                rank_correct=(across>0).sum(1).tolist())


def verdict(audit,grid):
    final = [str(t) for t in TAIL]
    exact={k:[audit["menus"][t][k]["solved"] for t in final]
           for k in ("common","all","other")}
    robust = [grid[t]["perfect"] for t in final]
    stable = all(min(exact[k])==4 for k in ("common","all"))
    return dict(last_five=exact,perfect_grid=robust,stable_exact=stable,
                pass_local=stable and robust[-1]==4,
                pass_every_grid_check=stable and min(robust)==4,
                uninterrupted_common=min(audit["common_every_step"][TAIL[0]:])==4)


def fresh_context(ctx,controls):
    actions = torch.as_tensor(controls,dtype=ctx.commands.dtype)
    commands = ctx.commands[:,:1].expand(4,len(actions),-1,2).clone()
    assert torch.equal(commands[0,:,-7:,0],actions[:,:,0])
    commands[:,:,-7:] = actions
    assert not torch.isin(actions[:,-1,1],ctx.commands[0,:,-1,1]).any()
    return replace(ctx,commands=commands)


def fresh_measurement(logits,offsets,exits):
    assert logits.shape==(2,2,75) and np.isfinite(logits).all()
    aim = offsets[:,1]
    order = np.lexsort((aim,abs(aim)))
    score = torch.from_numpy(logits).sigmoid().reshape(2,2,25,3).mean(-1).numpy()
    idx = order[score[...,order].argmax(-1)]
    actual = exits[np.arange(2)[:,None],np.arange(2),idx]
    return dict(perfect=int(actual.all(-1).sum()),nominal=int(actual[:,:,1].sum()),
                success=float(actual.mean()),by_context=actual.mean(-1).tolist(),
                aims_mm=aim[idx].tolist(),logits=logits.tolist())


def bounds(utility):
    # Each element is the fraction of three executions that exit.
    assert (utility.max(-1)==1).all()
    return dict(no_push=int(round(12*utility.mean(0).max(-1).mean())),
                no_position=int(round(12*utility.mean(1).max(-1).mean())))


@torch.inference_mode()
def run(out):
    log = setup()
    spec = json.loads((out/"setup.json").read_text())
    assert spec["code"]==digest(Path(__file__).with_name("fit_joint_choice.py"))
    assert spec["previous"]==digest(PREVIOUS/"setup.json")
    assert spec["start"]==log["history"][-1]["sha256"]
    assert spec["tail"]==TAIL and spec["grid_steps"]==[50]+TAIL
    assert spec["runs"]==[list(r) for r in RUNS] and spec["common"]==COMMON
    truth,aims=examples()
    np.testing.assert_array_equal(truth,spec["labels"])
    np.testing.assert_array_equal(aims,spec["aims_mm"])
    base=ROOT/"train"
    fresh=json.loads((out/"fresh.json").read_text())
    assert fresh["code"]==digest(Path(__file__).with_name("joint_choice_replay.py"))
    replay=json.loads((base/"replay.json").read_text())
    assert replay["dataset"]==digest(base/"manifest.json")==fresh["manifest"]
    assert replay["planning_sha256"]==digest(base/"planning_check.npz")
    home=json.loads((base/"manifest.json").read_text())["families"][LAYOUT]["layout"]["home_xy"]
    with np.load(base/"planning_check.npz") as f:
        exits=f["truth"][LAYOUT,:,:,1].astype(bool).reshape(2,2,-1).transpose(1,0,2)
    offsets,fx=np.asarray(fresh["offsets_mm"]),np.asarray(fresh["exits"])
    np.testing.assert_allclose(np.diff(offsets,axis=1),5)
    np.testing.assert_allclose(np.asarray(fresh["controls"])[:,0,1],
                               home[1]+offsets.flatten()/1000,atol=1e-7)
    result=dict(setup=digest(out/"setup.json"),fresh=digest(out/"fresh.json"),
                code=digest(__file__),grid_mm=GRID_MM.tolist(),exits=exits.tolist(),
                bounds=bounds(exits[...,TRIPLETS].mean(-1)),fresh_bounds=bounds(fx.mean(-1)),methods={})
    net=load_model(RANKED,log["history"][-1])
    initial={}
    for mode,arm,rep in RUNS:
        name=f"{arm}_{mode}_{rep}"
        folder=out/name
        saved=json.loads((folder/"history.json").read_text())
        assert (saved["mode"],saved["arm"],saved["rep"])==(mode,arm,rep)
        start=saved["history"][0]["full"]
        np.testing.assert_allclose(initial.setdefault(mode,start),start,rtol=1e-5,atol=1e-5)
        audit=audit_history(saved,truth,aims)
        ctx,_=read_family(base,LAYOUT,mode)
        grid=grid_context(ctx,home)
        extra=fresh_context(ctx,fresh["controls"])
        assert not torch.isin(extra.commands[0,:,-1,1],grid.commands[0,:,-1,1]).any()
        def predict(c):
            ids=list(range(c.commands.shape[1]))
            z=torch.stack([rollout(net,c,ids,push=p) for p in (0,1)]).cpu().numpy()
            assert np.isfinite(z).all()
            return z
        grids={}
        for t,sha in saved["checkpoints"].items():
            path=folder/f"step_{t}.pt"
            assert digest(path)==sha
            if int(t) not in spec["grid_steps"]:
                continue
            state=torch.load(path,map_location="cpu",weights_only=True)
            assert (state["mode"],state["arm"],state["rep"],state["step"])==(mode,arm,rep,int(t))
            net.load_state_dict(state["state_dict"],strict=True)
            np.testing.assert_allclose(predict(ctx),saved["history"][int(t)]["full"],rtol=1e-5,atol=1e-5)
            grids[t]=grid_measurement(predict(grid),exits)
            if int(t)==STEPS:
                final=fresh_measurement(predict(extra),offsets,fx)
        verdicts=verdict(audit,grids)
        result["methods"][name]=dict(audit=audit,grid=grids,verdict=verdicts,
                                     fresh=final,history=digest(folder/"history.json"))
        print(name,verdicts,"exits",round(grids[str(STEPS)]["success"]*12),
              round(final["success"]*12),flush=True)
    write_json(out/"summary.json",result)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=OUT)
    run(parser.parse_args().out)
