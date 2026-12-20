"""Matched memory transplants on the isolated pair and full precision gradient check."""
import json

import numpy as np
import torch

from .audit_rank_gradients import grouped, stats
from .fit_one_pair import (OUT, RANKED, IDS, MODES, DEVICE, ROOT, STEPS, setup, load_model,
                           rollout, assess, read_family, exact_inputs, digest, write_json)


@torch.inference_mode()
def swap(net, ctx, shots):
    """Swap private geometry states immediately before the second shot."""
    cut = ctx.commands.shape[2]-7
    steps = 0
    applied = False
    def before(module, args):
        nonlocal steps, applied
        if args[2] is None:
            return
        if steps == cut:
            mem = args[3].view(2,len(shots), *args[3].shape[1:])
            mem.copy_(mem.flip(0))
            applied = True
        steps += 1
    handle = net.blocks[0].register_forward_pre_hook(before)
    try:
        result = rollout(net, ctx, shots)
    finally:
        handle.remove()
    assert applied and steps == cut+7
    return result


@torch.inference_mode()
def transfer(log):
    y, aims = exact_inputs(IDS)
    fits = {name:json.loads((OUT/name/"pair.json").read_text()) for name in ("pair","control")}
    shots = fits["pair"]["shots"]
    results = {}
    for mode in MODES:
        net = load_model(RANKED, log["history"][-1])
        contexts = [read_family(ROOT/"train", i, mode)[0] for i in IDS]
        for name in ("before", "pair", "control"):
            if name != "before":
                path = OUT/name/f"pair_{mode}.pt"
                assert digest(path) == fits[name]["modes"][mode]["sha256"]
                ckpt = torch.load(path, map_location="cpu", weights_only=True)
                assert ckpt["steps"] == STEPS
                net.load_state_dict(ckpt["state_dict"])
            grid = list(range(11))
            scores = np.stack([np.stack([rollout(net, ctx, grid, push=p).cpu().numpy()
                                         for p in (0,1)]) for ctx in contexts])
            previous = fits["pair" if name=="before" else name]["modes"][mode]["history"][0 if name=="before" else -1]
            np.testing.assert_allclose(previous["test"]["logits"], scores[0,0], atol=1e-5, rtol=1e-5)
            idx = scores.argmax(-1)
            truth = y[..., 1].reshape(len(IDS), 2, 2, 11).transpose(0, 2, 1, 3)
            success = np.take_along_axis(truth, idx[...,None], axis=-1)[...,0]
            eligible = truth.any(-1).all(-1) & ~(truth[:,:,0] & truth[:,:,1]).any(-1)
            assert eligible.sum()==13 and eligible[0,0]
            swapped = swap(net, contexts[0], grid)
            erased = rollout(net, contexts[0], grid, intervention="erase_mem")
            r = dict(indices=idx.tolist(), success=success.tolist(), other_push=success[0,1].tolist(),
                     other_pairs_solved=int((eligible & success.all(-1)).sum()-int(success[0,0].all())),
                     other_layout_successes=int(success[1:].sum()),
                     swap=assess(swapped,truth[0,0],shots), erase=assess(erased,truth[0,0],shots))
            results[name+"_"+mode] = r
            print(name, mode, "swap",r["swap"]["two"], "other pairs",r["other_pairs_solved"], flush=True)
    return results


def fp_check(log):
    """One flipped shot per disjoint pair, no pooling across shots or layouts."""
    net = load_model(RANKED, log["history"][-1])
    params = dict(net.named_parameters())
    labels, aims = exact_inputs(IDS)
    records = []
    for mode in MODES:
        for k,i in enumerate(IDS):
            ctx = read_family(ROOT/"train", i, mode)[0]
            for push in (0,1):
                y = labels[k,[push,push+2],:,1]
                if not y.any(-1).all() or (y[0] & y[1]).any():
                    continue
                # Select the most central exclusive success of position A.
                ok = np.flatnonzero(y[0])
                pick = int(ok[np.argmin(abs(aims[k,ok]))])
                logits = rollout(net, ctx, [pick], push=push)
                a, b = logits[:,0].unbind()
                coeff = (b-a).sigmoid().detach()
                loss = torch.nn.functional.softplus(b-a)
                vectors = {}
                for tag, term in (("winner",-coeff*a), ("loser",coeff*b), ("rank",loss)):
                    g = torch.autograd.grad(term,list(params.values()),allow_unused=True,
                                            retain_graph=tag!="rank")
                    vectors[tag] = grouped(params,g)
                info = {}
                for key in ("writer","reader","head","all"):
                    parts = {t:(torch.cat(list(v.values())) if key=="all" else v[key])
                             for t,v in vectors.items()}
                    parts["combined"] = parts["rank"]
                    s = stats(parts)
                    info[key] = {f:s[f] for f in ("side_cosine","rank_retained","separate_retained")}
                records.append(dict(layout=i, push=push, mode=mode, shot=pick, groups=info))
        print("Full precision single-shot gradients",mode,flush=True)
    assert len(records)==26
    return records


if __name__ == "__main__":
    log = setup()
    info = dict(start=log["history"][-1]["sha256"], code=digest(__file__))
    info["transfer"] = transfer(log)
    write_json(OUT/"signal.json",info)
    info["fp32"] = fp_check(log)
    write_json(OUT/"signal.json",info)
