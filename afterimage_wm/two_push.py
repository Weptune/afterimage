"""Same architecture, same shots per push. Vary only when each push is practiced."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from .fit_one_pair import (OUT as SINGLE, ROOT, RANKED, IDS, MODES, STEPS, DEVICE,
                           load_model, setup, read_family, rollout, exit_ranking,
                           exact_inputs, digest, write_json)

OUT = Path("runs/gate-b16-two-push")
LAYOUT = IDS[0]
# Columns in each pair are ordered by which starting position succeeds.
SHOTS = ((8, 3), (3, 2))
COMMON = [8, 3, 2]
SCHEDULES = ("forward", "reverse", "alternate")


def schedule(name):
    if name == "forward":
        return [0]*STEPS + [1]*STEPS
    if name == "reverse":
        return [1]*STEPS + [0]*STEPS
    if name == "alternate":
        return [0, 1]*STEPS
    raise ValueError(name)


def examples():
    y, a = exact_inputs([LAYOUT])
    # Push, starting position, shot.
    truth = y[0, :, :, 1].reshape(2, 2, -1).transpose(1, 0, 2)
    expected = np.eye(3, dtype=bool)[[0, 1, 1, 2]].reshape(2, 2, 3)
    assert np.array_equal(truth[:, :, COMMON], expected)
    assert all(np.array_equal(truth[p][:, shots], np.eye(2)) for p,shots in enumerate(SHOTS))
    return truth, a[0]


def margins(z):
    """Minimum across both positions for action choice and across both shots for ranking."""
    return [float((z.diagonal()-z[:, ::-1].diagonal()).min()),
            float((z.diagonal()-z[::-1].diagonal()).min())]


def decide(scores, truth, menu):
    # Strict success: tied maxima only count if every maximizing shot succeeds.
    top = scores[:, :, menu]
    best = top == top.max(-1, keepdims=True)
    return (~(best & ~truth[:, :, menu]).any(-1)).tolist()


def train_run(out, log, mode, name, truth):
    start = time.monotonic()
    folder = out/f"{name}_{mode}"
    folder.mkdir(exist_ok=False)
    net = load_model(RANKED, log["history"][-1])
    ctx, _ = read_family(ROOT/"train", LAYOUT, mode)
    assert torch.equal(ctx.commands[:2], ctx.commands[2:])
    main = [p for k,p in net.named_parameters() if not k.startswith("outcome_head.")]
    opt = torch.optim.AdamW([dict(params=main, lr=1e-4),
                             dict(params=net.outcome_head.parameters(), lr=3e-5)], weight_decay=0.)
    target = torch.eye(2, device=DEVICE)
    plan = schedule(name)
    report = dict(mode=mode, name=name, history=[], checkpoints={})
    counts = [0, 0]
    print("start",name,mode,flush=True)
    for t in range(len(plan)+1):
        active = plan[t] if t < len(plan) else None
        opt.zero_grad(set_to_none=True)
        net.train()
        z = []
        for p in range(2):
            with torch.set_grad_enabled(active == p):
                z.append(rollout(net, ctx, SHOTS[p], push=p))
        scores = torch.stack([x.detach() for x in z]).cpu().numpy()
        if not np.isfinite(scores).all():
            raise ValueError("Nonfinite scores")
        rec = dict(step=t, trained=counts.copy(), next_push=active,
                   logits=scores.tolist(), margins=[margins(x) for x in scores])
        if t % 10 == 0:
            net.eval()
            with torch.no_grad():
                full = torch.stack([rollout(net, ctx, list(range(11)), push=p)
                                    for p in range(2)]).cpu().numpy()
            net.train()
            rec.update(full=full.tolist(), common=decide(full, truth, COMMON),
                       all=decide(full, truth, list(range(11))),
                       other=decide(full, truth, [j for j in range(11) if j not in COMMON]))
            print(name, mode, t, "margins", np.round(np.array(rec["margins"])[:,0],2).tolist(),
                  "3/11/other", [int(np.sum(rec[k])) for k in ("common","all","other")],
                  round(time.monotonic()-start,1), flush=True)
        if t in (STEPS, 2*STEPS):
            path = folder/f"step_{t}.pt"
            torch.save(dict(state_dict=net.state_dict(), mode=mode, name=name,
                            steps=t, trained=counts.copy()), path)
            report["checkpoints"][str(t)] = digest(path)
        if active is not None:
            loss, n = exit_ranking(z[active], target)
            assert n.item()==2
            loss.backward()
            rec["loss"] = loss.item()
            rec["grad"] = torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True).item()
            opt.step()
            counts[active] += 1
            del loss
        del z
        report["history"].append(rec)
        if t % 10 == 0:
            report["seconds"] = round(time.monotonic()-start,2)
            write_json(folder/"history.json", report)
    assert counts == [STEPS, STEPS]


def run(out):
    log = setup()
    out.mkdir(parents=True, exist_ok=False)
    truth, a = examples()
    single = json.loads((SINGLE/"pair/pair.json").read_text())
    assert single["start"] == log["history"][-1]["sha256"]
    assert single["shots"] == list(SHOTS[0])
    write_json(out/"setup.json", dict(start=single["start"], code=digest(__file__),
               shared=digest(Path(__file__).with_name("fit_one_pair.py")),
               layout=LAYOUT, menus=SHOTS, common=COMMON, labels=truth.tolist(), aims_mm=a.tolist(),
               order="push, geometry, shot", schedules={s:schedule(s) for s in SCHEDULES},
               device=torch.cuda.get_device_name(), per_push=STEPS))
    for name in SCHEDULES:
        for mode in MODES:
            train_run(out, log, mode, name, truth)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=OUT)
    run(p.parse_args().out)
