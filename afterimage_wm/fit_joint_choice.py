"""Layout 08 joint fit. Same three commands in both arms, one extra loss."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from .two_push import (OUT as PREVIOUS, RANKED, DEVICE, ROOT, LAYOUT, STEPS, COMMON,
                       setup, load_model, read_family, rollout, exit_ranking, examples,
                       digest, write_json, decide)

OUT = Path("runs/gate-b16-joint-choice")
TAIL = list(range(STEPS-20, STEPS+1, 5))
# Second execution tests numerical reproducibility of the same imagined fit.
# It is not an independent initialization or data draw.
RUNS = [(mode, arm, rep) for mode,rep in
        (("imagined",1),("observed",1),("imagined",2)) for arm in ("choice","control")]
OTHER = [j for j in range(11) if j not in COMMON]


def terms(z, y, push):
    """One 2 x 3 block. Column push wins for A, column push+1 for B."""
    if z.shape != (2,3) or y.shape != z.shape or push not in (0,1):
        raise ValueError("Expected both positions and the full shared menu")
    rank, n = exit_ranking(z[:,push:push+2],y[:,push:push+2])
    # Each positive faces exactly two negatives, including the all-failure column.
    winner = (z*y).sum(dim=1,keepdim=True)
    choice = (F.softplus(z-winner)*(1-y)).sum()/4
    return rank, choice


def run_one(folder, parent, mode, arm, rep, truth):
    folder.mkdir(exist_ok=False)
    torch.manual_seed(1729)
    net = load_model(RANKED,parent)
    ctx, _ = read_family(ROOT/"train", LAYOUT, mode)
    assert torch.equal(ctx.commands[:2],ctx.commands[2:])
    y = torch.tensor(truth[:,:,COMMON],dtype=torch.float32,device=DEVICE)
    assert torch.equal(y.sum(-1),torch.ones_like(y[:,:,0]))
    trunk = [p for k,p in net.named_parameters() if not k.startswith("outcome_head.")]
    opt = torch.optim.AdamW([dict(params=trunk, lr=1e-4),
                             dict(params=net.outcome_head.parameters(), lr=3e-5)], weight_decay=0.)
    report = dict(mode=mode, arm=arm, rep=rep, history=[], checkpoints={})
    start=time.monotonic()
    for step in range(STEPS+1):
        opt.zero_grad(set_to_none=True)
        net.train()
        values, parts = [], []
        for p in (0,1):
            with torch.set_grad_enabled(step<STEPS):
                z = rollout(net,ctx,COMMON,push=p)
                rank, choice = terms(z,y[p],p)
                loss = rank + choice if arm=="choice" else rank
                if step<STEPS:
                    (loss/2).backward()
                values.append(z.detach())
                parts.append(torch.stack([rank,choice,loss]).detach())
        scores = torch.stack(values).cpu().numpy()
        assert np.isfinite(scores).all()
        rank, choice, loss = torch.stack(parts).mean(0).tolist()
        rec = dict(step=step,logits=scores.tolist(),rank=rank,choice=choice,loss=loss)
        if step%5==0:
            net.eval()
            with torch.no_grad():
                full = torch.stack([rollout(net,ctx,list(range(11)),push=p)
                                    for p in (0,1)]).cpu().numpy()
            assert np.isfinite(full).all()
            rec.update(full=full.tolist(),common=decide(full,truth,COMMON),
                       all=decide(full,truth,list(range(11))),other=decide(full,truth,OTHER))
            path = folder/f"step_{step}.pt"
            torch.save(dict(state_dict=net.state_dict(),mode=mode,arm=arm,rep=rep,step=step),path)
            report["checkpoints"][str(step)]=digest(path)
        if step<STEPS:
            rec["grad"]=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True).item()
            opt.step()
        report["history"].append(rec)
        if step%5==0:
            report["seconds"]=round(time.monotonic()-start,2)
            write_json(folder/"history.json",report)
            print(folder.name,step,"3/11/8",[int(np.sum(rec[k])) for k in ("common","all","other")],
                  "loss",round(loss,5),"s",report["seconds"],flush=True)


def run(out):
    log = setup()
    previous = json.loads((PREVIOUS/"setup.json").read_text())
    parent = log["history"][-1]
    assert previous["start"]==parent["sha256"]
    assert previous["code"]==digest(Path(__file__).with_name("two_push.py"))
    assert previous["shared"]==digest(Path(__file__).with_name("fit_one_pair.py"))
    truth, aims = examples()
    assert previous["common"]==COMMON and previous["layout"]==LAYOUT
    np.testing.assert_array_equal(truth,previous["labels"])
    np.testing.assert_array_equal(aims,previous["aims_mm"])
    out.mkdir(parents=True,exist_ok=False)
    write_json(out/"setup.json",dict(start=parent["sha256"],code=digest(__file__),
               previous=digest(PREVIOUS/"setup.json"),runs=RUNS,layout=LAYOUT,seed=1729,
               common=COMMON,aims_mm=aims.tolist(),labels=truth.tolist(),steps=STEPS,
               tail=TAIL,grid_steps=[50]+TAIL,coefficient=1.,device=torch.cuda.get_device_name()))
    for mode,arm,rep in RUNS:
        run_one(out/f"{arm}_{mode}_{rep}",parent,mode,arm,rep,truth)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=OUT)
    run(parser.parse_args().out)
