"""Audit ranked training on the exact final epoch order with frozen checkpoint weights."""
from __future__ import annotations

import argparse
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F

from . import train_gate_b16 as b
from .build_gate_b16 import ROOT, digest, write_json
from .fit_one_pair import OUT, RANKED, DEVICE, setup, load_model
from .overfit_gate_b16 import IDS, batches
from .rank_eight import exit_ranking


def epoch_batches(data, log):
    rng = np.random.default_rng(b.SEED)
    n = sum(d["ids"].shape[0]*d["ids"].shape[1]*(d["ids"].shape[2]-1) for d in data)
    for _ in range(4):
        rng.choice(n, b.WARM_STEPS, replace=False)
    queues = {}
    for epoch in range(1, 41):
        plan = []
        count = 0
        for i, (imagined, blocks) in enumerate(batches(data, rng, epoch, queues)):
            ref = (int(rng.integers(len(data))), int(rng.integers(2))) if i%2 == 0 else None
            plan.append((imagined, blocks, (i+epoch)%2==1, ref))
            for k, p, shots in blocks:
                y = data[k]["labels"]
                count += int((y[p,shots,1] != y[p+2,shots,1]).sum())
        assert log["history"][epoch-1]["comparisons"] == count
    return plan


def group(name):
    if name.startswith("blocks."):
        return "reader" if ".mem_" in name else "spatial"
    return {"mem_writer":"writer", "outcome_head":"head", "act_enc":"action",
            "mem_init":"initial_slots", "router":"router", "in_proj":"input",
            "pos_emb":"input", "out_proj":"decoder", "final_norm":"decoder"}[name.split(".")[0]]


def split_losses(net, batch, mean_ref, dtype=torch.bfloat16):
    """Get the original training graph. Taps have no forward effects."""
    saved = {}
    refs, memories = [], []
    rollout, step = net.rollout_counterfactual, net._dense_step

    def on_rollout(**kwargs):
        saved.update(kwargs)
        saved["result"] = rollout(**kwargs)
        return saved["result"]

    def on_dense(*args, **kwargs):
        value = step(*args, **kwargs)
        if not torch.is_grad_enabled():
            refs.append(value[0])
        return value

    def on_block(module, args):
        if args[2] is not None:
            memories.append(args[3])

    with patch.object(net, "rollout_counterfactual", on_rollout), patch.object(net, "_dense_step", on_dense):
        handle = net.blocks[0].register_forward_pre_hook(on_block)
        try:
            base, _ = b.compute_group_step(net, batch, mean_ref, dtype)
        finally:
            handle.remove()
    out = saved["result"]
    P = batch["n_groups"]
    imagined = batch["kind"] == "t2_fork"
    gt = batch["z"][:, 1 if imagined else 7:]
    assert len(refs) == len(memories) == gt.shape[1]
    with torch.autocast("cuda", dtype=dtype, enabled=dtype != torch.float32):
        z = out["z_seq"]
        prev = torch.cat([saved["z_start"][:,None], gt[:, :-1]], 1)
        motion = (gt-prev).square().mean(-1)
        def weight(x, scale, cap):
            return 1+scale*(x/(x.mean(-1,keepdim=True)+1e-4)).clamp(max=cap)
        full = ((z-gt).square().mean(-1)*weight(motion,3,5)).mean()
        end = gt[:, -3:].reshape(P,2,3,196,384)
        diff = (end[:,0]-end[:,1]).square().mean(-1)
        err = (z[:, -3:]-gt[:, -3:]).square().mean(-1).reshape(P,2,3,196)
        reveal = (err * weight(diff,5,8)[:,None]).mean()
        silent = slice(5 if imagined else 0, saved["cut_step"])
        delay = F.mse_loss(z[:,silent], gt[:,silent])
        visual = full + 2*delay + 2.5*reveal
        oh = out["outcomes"]
        logits = oh["exit_logit"]
        labels = batch["y_exit"]
        hit = F.binary_cross_entropy_with_logits(oh["collision_logit"], batch["y_col"])
        ex = F.binary_cross_entropy_with_logits(logits, labels)
        mask = labels > .5
        xy = F.smooth_l1_loss(oh["exit_rel_xy"][mask], batch["y_xy"][mask], beta=.04) if mask.any() else z.new_tensor(0.)
        task = 3*hit + 1.5*ex + 6*xy
        target = torch.log1p((gt-torch.stack(refs,1).repeat_interleave(2,0)).square().sum(-1))
        routing = .4*F.mse_loss(out["router_scores"], target)
    torch.testing.assert_close(base, visual+task+routing, atol=2e-5, rtol=1e-6)
    rank, n = exit_ranking(logits, labels)
    # Decompose gradients coming from successful and failed sides of each comparison.
    scores = logits.float().reshape(-1,2,2)
    y = labels.view_as(scores)
    sign = y[:,0]-y[:,1]
    valid = sign.abs()
    win = (scores*y).sum(1)
    lose = (scores*(1-y)).sum(1)
    coeff = ((lose-win).sigmoid()*valid/n.clamp_min(1)).detach()
    winner = (-coeff*win).sum()
    loser = (coeff*lose).sum()
    cut = saved["cut_step"]
    first_delay = 6 if imagined else 0
    taps = dict(logits=logits, terminal=out["z_final"], cut=memories[cut],
                delay_start=memories[first_delay], initial=saved["m_obs"],
                before_readout=memories[-1], router_scores=out["router_scores"])
    return dict(rank=rank, visual=visual, task=task, routing=routing,
                winner=winner, loser=loser, combined=base+rank), taps, int(n.item())


def grouped(params, grads):
    by_name = {}
    for (name, p), g in zip(params.items(), grads):
        by_name.setdefault(group(name), []).append(
            g.detach().flatten() if g is not None else p.new_zeros(p.numel()))
    return {k:torch.cat(v).float().cpu() for k, v in by_name.items()}


def norm(x):
    return float(torch.linalg.vector_norm(x, dtype=torch.float64))


def stats(vectors):
    # Double-precision reductions prevent spurious cosines outside [-1,1]
    # for nearly opposing directions on millions of parameters.
    vectors = {k:v.double() for k,v in vectors.items()}
    g = vectors["rank"]
    n = norm(g)
    lengths = {k:norm(v) for k,v in vectors.items()}
    result = dict(norms=lengths)
    if n:
        result["cosine"] = {k:float(g@v)/(n*lengths[k]) for k,v in vectors.items() if lengths[k]}
        result["projection"] = {k:float(g@v)/n**2 for k,v in vectors.items()}
        result["rank_retained"] = n/(lengths["winner"]+lengths["loser"])
        result["rank_fraction"] = n/lengths["combined"] if lengths["combined"] else None
        result["side_cosine"] = float(vectors["winner"]@vectors["loser"])/max(
            1e-30,lengths["winner"]*lengths["loser"])
        result["separate_retained"] = norm(vectors["winner"]+vectors["loser"])/(
            lengths["winner"]+lengths["loser"])
    return result

def audit_batch(net, data, item, accumulator, dtype=torch.bfloat16):
    imagined, blocks, mean_ref, ref = item
    batch = b.collate(data, imagined, blocks, DEVICE)
    params = dict(net.named_parameters())
    objectives, taps, n = split_losses(net, batch, mean_ref, dtype)
    row = dict(mode="imagined" if imagined else "observed", reference="mean" if mean_ref else "home",
               count=n, reference_loss=ref is not None,
               blocks=[[IDS[k], p, s.tolist()] for k,p,s in blocks])
    if n == 0:
        return row
    row["losses"] = {k:v.item() for k,v in objectives.items() if k not in ("winner","loser")}
    gradients = {}
    for key, loss in objectives.items():
        targets = list(params.values())
        if key == "rank":
            targets.extend(taps.values())
        grad = torch.autograd.grad(loss, targets, retain_graph=key!="combined", allow_unused=True)
        gradients[key] = grouped(params, grad)
        if key == "rank":
            row["taps"] = {name:norm(g.float()) if g is not None else None
                           for name, g in zip(taps, grad[len(params):])}
            assert all(g is None for name,g in zip(params, grad) if group(name)=="router")
            assert torch.equal(taps["cut"], taps["delay_start"])
        del grad
    del objectives, taps
    if ref is not None:
        k, root = ref
        l = b.reference_loss(net, data[k], root, DEVICE, dtype)
        # The dense reference bypasses the sparse router and the outcome head.
        gradients["reference"] = grouped(params,torch.autograd.grad(
            l, list(params.values()), allow_unused=True))
        for name, g in gradients["reference"].items():
            gradients["combined"][name].add_(g)
    row["groups"] = {}
    for name in [*gradients["rank"], "trunk", "all"]:
        if name in ("trunk","all"):
            items = {k:torch.cat([x for group_name,x in v.items()
                                  if name=="all" or group_name!="head"]) for k,v in gradients.items()}
        else:
            items = {k:v[name] for k,v in gradients.items()}
        row["groups"][name] = stats(items)
        if name not in ("trunk","all"):
            acc = accumulator.setdefault(name, torch.zeros_like(items["rank"]))
            acc.add_(items["rank"])
        del items
    return row


def report(rows, accumulator):
    valid = [row for row in rows if row["count"]]
    result = dict(batches=len(rows), active=len(valid), comparisons=sum(r["count"] for r in valid))
    for label in ("both","imagined","observed"):
        subset = [r for r in valid if label=="both" or r["mode"]==label]
        if not subset:
            continue
        summary = dict(active=len(subset), groups={})
        for name in subset[0]["groups"]:
            group_rows = [r["groups"][name] for r in subset]
            values = {}
            for key in ("norms","cosine","projection"):
                for component in set().union(*(r.get(key,{}) for r in group_rows)):
                    x = [r[key][component] for r in group_rows if component in r.get(key,{})]
                    values.setdefault(key,{})[component] = float(np.median(x))
                    if key=="cosine":
                        values.setdefault("opposed",{})[component] = sum(v<0 for v in x)
            for key in ("rank_retained","rank_fraction","side_cosine","separate_retained"):
                x = [r[key] for r in group_rows if r.get(key) is not None]
                if x:
                    values[key] = float(np.median(x))
            if label=="both" and name in accumulator:
                values["batch_retained"] = norm(accumulator[name])/max(1e-30,sum(
                    r["norms"]["rank"] for r in group_rows))
            summary["groups"][name] = values
        summary["median_activation_gradient"] = {k:float(np.median([r["taps"][k] for r in subset]))
            for k in subset[0]["taps"] if all(r["taps"][k] is not None for r in subset)}
        result[label] = summary
    return result


def run(out, limit):
    log = setup()
    data_all = b.read_training(ROOT/"train")
    data = [data_all[i] for i in IDS]
    del data_all
    record = log["history"][-1]
    net = load_model(RANKED, record).train()
    plan = epoch_batches(data, log)
    out.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    rows, accumulator = [], {}
    for i, item in enumerate(plan[:limit]):
        row = audit_batch(net, data, item, accumulator)
        rows.append(row)
        print(i, row["mode"], row["count"], round(time.monotonic()-start,1), flush=True)
        write_json(out/"batches.json", rows)
    summary = report(rows, accumulator)
    summary.update(checkpoint=record["sha256"], code=digest(__file__),
                   seconds=round(time.monotonic()-start,1))
    if limit is None:
        assert summary["active"] == record["active_batches"]
        assert summary["comparisons"] == record["comparisons"]
    write_json(out/"summary.json", summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=OUT/"audit")
    p.add_argument("--limit", type=int)
    args = p.parse_args()
    run(args.out, args.limit)
