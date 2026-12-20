"""Three matched ranking-only experiments on the same joint shot menu."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import time

import numpy as np
import torch

from .fit_joint_choice import (OUT as CONTROL, RANKED, DEVICE, ROOT, LAYOUT, STEPS, TAIL,
                               COMMON, OTHER, setup, load_model, read_family, rollout, terms,
                               examples, digest, write_json, decide)
from .mechanism import group
from .mechanism_detail import subgroups

OUT = Path("runs/gate-b16-joint-stability")
ARMS = ("lower","select","dynamics")
RUNS = [(mode,arm,rep) for mode,rep in (("imagined",1),("imagined",2),("observed",1))
        for arm in ARMS]
KEEP = [50]+TAIL


def allowed(k,arm):
    if arm=="lower":
        return True
    if arm=="select":
        return bool(set(subgroups(k)) & {"input_linear","attention"})
    if arm=="dynamics":
        return group(k) in {"dynamics","action","writer","reader"}
    raise ValueError(arm)


def configure(net,arm):
    buckets=[[],[]]
    names=[]
    for k,p in net.named_parameters():
        p.requires_grad_(allowed(k,arm))
        if p.requires_grad:
            buckets[int(k.startswith("outcome_head."))].append(p)
            names.append(k)
    divisor = 3 if arm=="lower" else 1
    groups=[dict(params=b,lr=lr/divisor) for b,lr in zip(buckets,(1e-4,3e-5)) if b]
    return torch.optim.AdamW(groups,weight_decay=0.),dict(
        names=names,count=sum(p.numel() for b in buckets for p in b),
        rates=[g["lr"] for g in groups])


def run_one(folder, parent, mode, arm, rep, truth):
    folder.mkdir(exist_ok=False)
    torch.manual_seed(1729)
    net = load_model(RANKED,parent)
    ctx, _ = read_family(ROOT/"train", LAYOUT, mode)
    assert torch.equal(ctx.commands[:2],ctx.commands[2:])
    y = torch.tensor(truth[:,:,COMMON],dtype=torch.float32,device=DEVICE)
    assert torch.equal(y.sum(-1),torch.ones_like(y[:,:,0]))
    opt,policy=configure(net,arm)
    report=dict(mode=mode,arm=arm,rep=rep,policy=policy,history=[],checkpoints={})
    start=time.monotonic()
    for step in range(STEPS+1):
        opt.zero_grad(set_to_none=True)
        net.train()
        values, parts = [], []
        for p in (0,1):
            with torch.set_grad_enabled(step<STEPS):
                z = rollout(net,ctx,COMMON,push=p)
                rank, choice = terms(z,y[p],p)
                loss = rank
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
            # Hash all evaluations. Retain only the six replay checkpoints per fit.
            buf=io.BytesIO()
            torch.save(dict(state_dict=net.state_dict(),mode=mode,arm=arm,rep=rep,step=step),buf)
            report["checkpoints"][str(step)]=hashlib.sha256(buf.getbuffer()).hexdigest()
            if step in KEEP:
                (folder/f"step_{step}.pt").write_bytes(buf.getbuffer())
            buf.close()
        if step<STEPS:
            rec["grad"]=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True).item()
            assert all(p.grad is None for p in net.router.parameters())
            assert all(p.grad is None for p in net.parameters() if not p.requires_grad)
            opt.step()
        report["history"].append(rec)
        if step%5==0:
            report["seconds"]=round(time.monotonic()-start,2)
            write_json(folder/"history.json",report)
            print(folder.name,step,"3/11/8",[int(np.sum(rec[k])) for k in ("common","all","other")],
                  "loss",round(loss,5),"s",report["seconds"],flush=True)


def run(out):
    parent=setup()["history"][-1]
    control=json.loads((CONTROL/"setup.json").read_text())
    assert control["code"]==digest(Path(__file__).with_name("fit_joint_choice.py"))
    assert parent["sha256"]==control["start"] and control["common"]==COMMON
    truth,aims=examples()
    np.testing.assert_array_equal(truth,control["labels"])
    np.testing.assert_array_equal(aims,control["aims_mm"])
    out.mkdir(parents=True,exist_ok=False)
    write_json(out/"setup.json",dict(start=parent["sha256"],runs=RUNS,
               sources={f:digest(Path(__file__).with_name(f)) for f in
                        ("fit_joint_stability.py","mechanism.py","mechanism_detail.py",
                         "fit_joint_choice.py","two_push.py","fit_one_pair.py")},
               control=digest(CONTROL/"summary.json"),layout=LAYOUT,common=COMMON,
               seed=1729,steps=STEPS,keep=KEEP,tail=TAIL,device=torch.cuda.get_device_name(),
               new_menu_seed=81372))
    for mode,arm,rep in RUNS:
        folder=out/f"{arm}_{mode}_{rep}"
        run_one(folder,parent,mode,arm,rep,truth)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=OUT)
    run(parser.parse_args().out)
