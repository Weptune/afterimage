"""Exposure-matched companion to two_push. Average both losses before each update."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from .two_push import (OUT, RANKED, DEVICE, ROOT, LAYOUT, MODES, STEPS, SHOTS, COMMON,
                       setup, load_model, read_family, rollout, exit_ranking, examples,
                       digest, write_json, margins, decide)


def run(out):
    log = setup()
    spec = json.loads((out/"setup.json").read_text())
    assert spec["start"] == log["history"][-1]["sha256"]
    assert spec["code"] == digest(Path(__file__).with_name("two_push.py"))
    assert spec["shared"] == digest(Path(__file__).with_name("fit_one_pair.py"))
    truth, _ = examples()
    target = torch.eye(2,device=DEVICE)
    for mode in MODES:
        start = time.monotonic()
        folder = out/f"joint_{mode}"
        folder.mkdir(exist_ok=False)
        net = load_model(RANKED,log["history"][-1])
        ctx, _ = read_family(ROOT/"train",LAYOUT,mode)
        main = [p for k,p in net.named_parameters() if not k.startswith("outcome_head.")]
        opt = torch.optim.AdamW([dict(params=main, lr=1e-4),
                                 dict(params=net.outcome_head.parameters(), lr=3e-5)], weight_decay=0.)
        report = dict(mode=mode, name="joint", code=digest(__file__), history=[], checkpoints={})
        for t in range(STEPS+1):
            opt.zero_grad(set_to_none=True)
            net.train()
            scores = []
            losses = []
            for push in (0,1):
                with torch.set_grad_enabled(t<STEPS):
                    z = rollout(net, ctx, SHOTS[push], push=push)
                    scores.append(z.detach())
                    if t<STEPS:
                        loss, n = exit_ranking(z,target)
                        assert n.item()==2
                        (loss/2).backward()
                        losses.append(loss.detach())
            values = torch.stack(scores).cpu().numpy()
            assert np.isfinite(values).all()
            entry = dict(step=t, trained=[t,t], next_push=[0,1] if t<STEPS else None,
                         logits=values.tolist(), margins=[margins(x) for x in values])
            if t%5==0:
                net.eval()
                with torch.no_grad():
                    full = torch.stack([rollout(net,ctx,list(range(11)),push=p)
                                        for p in (0,1)]).cpu().numpy()
                entry.update(full=full.tolist(), common=decide(full,truth,COMMON),
                             all=decide(full,truth,list(range(11))),
                             other=decide(full,truth,[j for j in range(11) if j not in COMMON]))
                print("joint",mode,t,"3/11/other",[int(np.sum(entry[k])) for k in ("common","all","other")],
                      round(time.monotonic()-start,1),flush=True)
            if t in (STEPS//2, STEPS):
                path = folder/f"step_{t}.pt"
                torch.save(dict(state_dict=net.state_dict(), mode=mode, name="joint",
                                steps=t, trained=[t,t]),path)
                report["checkpoints"][str(t)]=digest(path)
            if t<STEPS:
                entry["loss"] = torch.stack(losses).mean().item()
                entry["grad"] = torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True).item()
                opt.step()
            report["history"].append(entry)
            if t%5==0:
                report["seconds"]=round(time.monotonic()-start,2)
                write_json(folder/"history.json",report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=OUT)
    run(parser.parse_args().out)
