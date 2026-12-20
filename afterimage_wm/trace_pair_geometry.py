"""Where does geometry change the frozen forward pass on the 79 exit flips?"""
import numpy as np
import torch

from .fit_one_pair import (OUT, ROOT, RANKED, IDS, MODES, setup, load_model, read_family,
                           rollout, digest, write_json)


def distance(x):
    v = x.float().reshape(2,11,-1)
    return (v[0]-v[1]).square().mean(-1).sqrt().cpu().numpy()


@torch.inference_mode()
def trace(net, ctx, targets, push):
    slots, selections, grids = [], [], []
    def block(module, args):
        if args[2] is not None:
            slots.append(distance(args[3]))
            idx = args[2].view(2,11,-1)
            selections.append((idx[0,:,:,None]==idx[1,:,None,:]).any(-1).float().mean(-1).cpu().numpy())
    def terminal(module, args):
        grids.append(distance(args[0]))
    h1 = net.blocks[0].register_forward_pre_hook(block)
    h2 = net.outcome_head.register_forward_pre_hook(terminal)
    try:
        logits = rollout(net,ctx,list(range(11)),push)
    finally:
        h1.remove()
        h2.remove()
    roots = [push,push+2]
    cut = ctx.commands.shape[2]-7
    assert len(slots)==cut+7 and len(grids)==1
    real = distance(targets.z_future[roots, :, -1])
    y = targets.exit[roots].numpy()
    valid = y[0]!=y[1]
    return dict(flip=valid, initial_slots=slots[0], cut_slots=slots[cut],
                last_slots=slots[-1], overlap=np.mean(selections[cut:],axis=0),
                terminal=grids[0], real=real, abs_logit=abs(logits[0]-logits[1]).cpu().numpy())


def main():
    log = setup()
    net = load_model(RANKED,log["history"][-1])
    report = dict(checkpoint=log["history"][-1]["sha256"], code=digest(__file__))
    for mode in MODES:
        rows = []
        for i in IDS:
            ctx, y = read_family(ROOT/"train",i,mode)
            rows.extend(trace(net,ctx,y,p) for p in (0,1))
        table = {k:np.concatenate([d[k] for d in rows]) for k in rows[0]}
        mask = table.pop("flip")
        assert mask.sum()==79 and (table["real"][mask]>0).all()
        v = {k:x[mask] for k,x in table.items()}
        v["relative"] = v["terminal"]/v["real"]
        report[mode] = dict(medians={k:float(np.median(x)) for k,x in v.items()},
                            identical_routes=int((v["overlap"]==1.).sum()),
                            rows={k:x.tolist() for k,x in v.items()})
        print(mode, report[mode]["medians"],report[mode]["identical_routes"],flush=True)
    write_json(OUT/"geometry.json",report)


if __name__ == "__main__":
    main()
