"""Compare choices before and after the switch. No fitting or checkpoint selection."""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import torch

from .two_push import (OUT, LAYOUT, SHOTS, COMMON, STEPS, SCHEDULES, ROOT, MODES,
                       RANKED, setup, schedule, decide, examples, load_model, read_family,
                       digest, write_json, rollout)
from .score_gate_b15 import choose, gather, AIM, GRID_MM, TRIPLETS

METHODS = (*SCHEDULES, "joint")


def trajectory(history, name):
    """Strict two-shot margins every update. Common-menu decisions every 10."""
    raw = np.asarray([v["logits"] for v in history])
    pos_a = raw[...,0,0] - raw[...,0,1]
    pos_b = raw[...,1,1] - raw[...,1,0]
    choices = np.stack((pos_a, pos_b), axis=2)
    scores = (choices>0).sum(-1)
    both = scores==2
    same_shot = np.minimum(raw[...,0,0]-raw[...,1,0],raw[...,1,1]-raw[...,0,1])
    # +15 mm succeeds at B for push 1 and A for push 2.
    center = np.stack((raw[:,0,1,1]-raw[:,0,0,1],raw[:,1,0,0]-raw[:,1,1,0]),-1)
    mid = (len(history)-1)//2
    computed = np.stack((choices.min(-1),same_shot),axis=-1)
    np.testing.assert_allclose(computed, [v["margins"] for v in history])
    all_ok = both.all(-1)
    times = np.flatnonzero(all_ok)
    edge = np.diff(np.r_[False, all_ok, False].astype(int))
    lengths = np.flatnonzero(edge==-1)-np.flatnonzero(edge==1)
    out = dict(first_all=int(times[0]) if len(times) else None, all_steps=int(all_ok.sum()),
               longest=int(lengths.max(initial=0)), last50=int(all_ok[-50:].sum()),
               both_ranked_steps=int((same_shot>0).all(-1).sum()),
               center_both_steps=int((center>0).all(-1).sum()),
               center_margins=center[[0,mid,-1]].tolist(),
               solved=scores[[0,mid,-1]].tolist(), final_ranked=(same_shot[-1]>0).tolist())
    if name in ("forward","reverse"):
        first = schedule(name)[0]
        later = both[STEPS+1:, first]
        lost = np.flatnonzero(~later)
        learned = np.flatnonzero(both[STEPS+1:, 1-first])
        out.update(first_push=first+1, learned_before=bool(both[STEPS,first]),
                   first_loss=int(lost[0]+1) if len(lost) and both[STEPS,first] else None,
                   first_second_success=int(learned[0]+1) if len(learned) else None,
                   old_solved_after_switch=int(later.sum()),
                   lost_at_end=bool(both[STEPS,first] and not later[-1]))
    return out


def menus(scores, truth, aims):
    result = {}
    for key, ids in {"common":COMMON, "all":list(range(11)),
                     "other":[i for i in range(11) if i not in COMMON]}.items():
        idx = np.array(ids)[scores[:,:,ids].argmax(-1)]
        ok = np.asarray(decide(scores,truth,ids))
        result[key] = dict(solved=int(ok.sum()), by_push=ok.sum(1).tolist(), success=ok.tolist(),
                           picks=idx.tolist(), aims_mm=aims[idx].tolist())
    return result


def history_summary(report, truth, aims):
    history = report["history"]
    joint = report["name"]=="joint"
    order = [[0,1]]*STEPS if joint else schedule(report["name"])
    assert len(history)==len(order)+1
    checkpoints = {}
    for step, item in enumerate(history):
        counts = [step,step] if joint else [order[:step].count(p) for p in (0,1)]
        assert item["step"]==step and item["trained"]==counts
        assert item["next_push"]==(order[step] if step<len(order) else None)
        if step < len(order):
            s = np.asarray(item["logits"])[order[step]].reshape(-1,2,2)
            loss = np.logaddexp(0, np.diagonal(s[:,::-1],axis1=1,axis2=2)-
                                 np.diagonal(s,axis1=1,axis2=2)).mean()
            np.testing.assert_allclose(loss, item["loss"], rtol=1e-5, atol=1e-6)
        if "full" in item:
            z = np.asarray(item["full"])
            checkpoints[step] = menus(z,truth,aims)
            for key, sub in checkpoints[step].items():
                assert item[key]==sub["success"]
    assert list(checkpoints)==list(range(0,len(order)+1,5 if joint else 10))
    summary = trajectory(history,report["name"])
    summary["common_steps"] = [t for t,c in checkpoints.items() if c["common"]["solved"]==4]
    summary["all_steps_11"] = [t for t,c in checkpoints.items() if c["all"]["solved"]==4]
    summary["menus"] = checkpoints
    return summary


def grid_context(ctx, home):
    # Recreate the exact controls used in the existing 51-offset simulator replay.
    commands = ctx.commands[:, :1].expand(4,len(GRID_MM),-1,2).clone()
    commands[:, :, -7:, 1] = torch.tensor(home[1]+GRID_MM[:,None]/1000, dtype=commands.dtype)
    assert torch.equal(commands[:2],commands[2:])
    assert torch.equal(commands[0,:,-7:],commands[1,:,-7:])
    assert not torch.isin(commands[0,:, -1, 1],ctx.commands[0,:, -1, 1]).any()
    return replace(ctx, commands=commands)


def grid_measurement(logits, exits):
    prediction = torch.from_numpy(logits).sigmoid().numpy()[...,TRIPLETS].mean(-1)
    truth = exits[...,TRIPLETS].mean(-1)
    picks = choose(prediction)
    actual = gather(truth, picks)
    return dict(success=float(actual.mean()), by_context=actual.tolist(),
                perfect=int((actual==1).sum()), nominal=int(gather(exits[...,TRIPLETS[:,1]],picks).sum()),
                aims_mm=AIM[picks].tolist(), logits=logits.tolist())


def trace_shared(net, ctx, targets):
    """Trace +15 mm with all 11 candidates. Only use targets after forecasting."""
    center = COMMON[1]
    cut = ctx.commands.shape[2]-7
    slots, grids = [], []
    def before(module, args):
        if args[2] is not None:
            slots.append(args[3].reshape(2,11,-1)[:,center].clone())
    def terminal(module, args):
        grids.append(args[0].reshape(2,11,-1)[:,center].clone())
    h1 = net.blocks[0].register_forward_pre_hook(before)
    h2 = net.outcome_head.register_forward_pre_hook(terminal)
    try:
        scores = torch.stack([rollout(net,ctx,list(range(11)),push=p) for p in (0,1)]).cpu()
    finally:
        h1.remove()
        h2.remove()
    assert len(slots)==2*(cut+7) and len(grids)==2
    def compare(x):
        x = x.float().reshape(2,2,-1)
        return dict(change_push=(x[0]-x[1]).square().mean(-1).sqrt().tolist(),
                    change_position=(x[:,0]-x[:,1]).square().mean(-1).sqrt().tolist())
    distances = dict(cut_memory=compare(torch.stack([slots[cut],slots[2*cut+7]])),
                     predicted=compare(torch.stack(grids)),
                     actual=compare(targets.z_future[[0,2,1,3],center,-1]),
                     logit=compare(scores[:,:,center]))
    return scores.numpy(), distances


@torch.inference_mode()
def run(out):
    log = setup()
    spec = json.loads((out/"setup.json").read_text())
    assert spec["start"]==log["history"][-1]["sha256"]
    assert spec["code"]==digest(Path(__file__).with_name("two_push.py"))
    assert spec["shared"]==digest(Path(__file__).with_name("fit_one_pair.py"))
    truth, aims = examples()
    np.testing.assert_array_equal(truth,spec["labels"])
    base = ROOT/"train"
    replay = json.loads((base/"replay.json").read_text())
    assert replay["dataset"]==digest(base/"manifest.json")
    assert replay["planning_sha256"]==digest(base/"planning_check.npz")
    home = json.loads((base/"manifest.json").read_text())["families"][LAYOUT]["layout"]["home_xy"]
    with np.load(base/"planning_check.npz") as f:
        exits = f["truth"][LAYOUT,:,:,1].astype(bool).reshape(2,2,-1).transpose(1,0,2)
    utility = exits[...,TRIPLETS].mean(-1)
    assert (utility.max(-1)==1).all()
    perfect = utility==1
    assert not ((perfect[0] & perfect[1]).any() or (perfect[:,0] & perfect[:,1]).any())
    result = dict(setup=digest(out/"setup.json"), code=digest(__file__),
                  grid_mm=GRID_MM.tolist(), exits=exits.tolist(), methods={})
    net = load_model(RANKED, log["history"][-1])
    for mode in MODES:
        ctx,targets = read_family(base, LAYOUT, mode)
        grid = grid_context(ctx, home)
        initial = None
        for name in METHODS:
            folder = out/f"{name}_{mode}"
            data = json.loads((folder/"history.json").read_text())
            assert (data["name"],data["mode"])==(name,mode)
            if name=="joint":
                assert data["code"]==digest(Path(__file__).with_name("joint_two_push.py"))
            if initial is None:
                initial=data["history"][0]["full"]
            np.testing.assert_allclose(initial,data["history"][0]["full"],rtol=1e-5,atol=1e-5)
            summary = history_summary(data, truth, aims)
            summary["grid"] = {}
            summary["geometry"] = {}
            end = STEPS if name=="joint" else 2*STEPS
            for step in (end//2,end):
                path = folder/f"step_{step}.pt"
                assert data["checkpoints"][str(step)]==digest(path)
                state = torch.load(path, map_location="cpu",weights_only=True)
                assert (state["name"],state["mode"],state["steps"])==(name,mode,step)
                assert state["trained"]==data["history"][step]["trained"]
                net.load_state_dict(state["state_dict"],strict=True)
                def predict(context, ids):
                    return torch.stack([rollout(net,context,ids,push=p) for p in (0,1)]).cpu().numpy()
                check, summary["geometry"][step] = trace_shared(net,ctx,targets)
                np.testing.assert_allclose(check,data["history"][step]["full"],rtol=1e-5,atol=1e-5)
                summary["grid"][step] = grid_measurement(predict(grid,list(range(len(GRID_MM)))),exits)
            print(name,mode,"both",summary["all_steps"],"common",summary["menus"][end]["common"]["solved"],
                  "grid",summary["grid"][end]["success"],flush=True)
            result["methods"][folder.name] = summary
            write_json(out/"summary.json",result)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=OUT)
    run(parser.parse_args().out)
