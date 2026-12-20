"""Experiment B. Supervise physical XY after every imagined transition with frozen A heads."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from .build_rollout_positions import OUT, ROOT, digest, write_json
from .build_position_holdout import OUT as A
from .eval_position_head import validate
from .fit_position_head import BACKBONE
from .position_head import commands, load_heads
from .trace_puck_position import AfterimageWorldModel, NAME, ALL_MODEL_SPECS, DEVICE

SEED = 1729
EPOCHS = 5
ARMS = ("trajectory", "endpoint")
LR = 1e-5


def backbone():
    model = AfterimageWorldModel(ALL_MODEL_SPECS[NAME])
    model.load_state_dict(torch.load(BACKBONE,map_location="cpu",weights_only=True)["state_dict"])
    # The original outcome head is unused. Top-k router indices do not pass gradients.
    model.outcome_head.requires_grad_(False)
    model.router.requires_grad_(False)
    return model.to(DEVICE)


def crop(grid,home):
    """Differentiable version of the registered 3x3 readout in Experiment A."""
    u, v = home[:,0]+.135, home[:,1]+.14
    depth = (1.12-.046)*.992 + v*.126
    f = 98/np.tan(np.deg2rad(22))
    col = 6.5+f*u/depth/14
    row = 6.5-f*(.992*v-.126*(1.12-.046))/depth/14
    a = torch.arange(-1,2,device=home.device)
    dy,dx = torch.meshgrid(a,a,indexing="ij")
    x = col[:,None,None]+dx
    y = row[:,None,None]+dy
    coords = torch.stack((x,y),-1)/6.5-1
    field = grid.transpose(1,2).reshape(-1,384,14,14)
    values = F.grid_sample(field,coords,align_corners=True)
    return values.reshape(-1,384,9).transpose(1,2)


def rollout(net,heads,z,h,push):
    # Adjacent pushes share the exact same frame and home reference.
    n,t = push.shape[:2]
    refs = []
    def collect(module,args,output):
        if output.shape[1]==196:
            refs.append((refs[-1] if refs else z[::2])+output)
    handle = net.out_proj.register_forward_hook(collect)
    try:
        with torch.autocast("cuda",dtype=torch.bfloat16):
            mem = net.observe_prefix(z[:,None],h[:,None])
            result = net.rollout_counterfactual(z,mem,push,h,n_groups=n//2,
                        ref_actions=h[::2,None].expand(-1,t,-1),return_all_z=True)
    finally:
        handle.remove()
    assert len(refs)==t
    delta = result["z_seq"]-torch.stack(refs,1).repeat_interleave(2,0)
    x = crop(delta.flatten(0,1),h.repeat_interleave(t,0))
    return torch.stack([head.correction(x).reshape(n,t,2) for head in heads]).mean(0)


def positions(out):
    base = ROOT/"train"
    m = json.loads((base/"manifest.json").read_text())
    cache = json.loads((base/"features/index.json").read_text())
    info = json.loads((out/"positions.json").read_text())
    assert info["code"]==digest(Path(__file__).with_name("build_rollout_positions.py"))
    assert info["dataset"]==cache["dataset_sha256"]==digest(base/"manifest.json")
    assert info["sha"]==digest(out/"positions.npz")
    rows = []
    with np.load(out/"positions.npz") as xy:
        for i,item in enumerate(m["families"]):
            src,bank = base/f"frames_{i:03d}.npz",base/"features"/f"z_{i:03d}.npy"
            assert digest(src)==m["sha256"][src.name] and digest(bank)==cache["hashes"][bank.name]
            with np.load(src) as f:
                z = np.load(bank,mmap_mode="r")[f["frame_ids"][:,0,0]]
                h = np.tile(f["home"],(4,1))
                push = np.tile(f["first"],(2,1,1))
            np.testing.assert_array_equal(z[::2],z[1::2])
            target = xy[str(i)][:,1:]
            np.testing.assert_allclose(target[:,-1],np.array(item["hidden_xy"])*1000,atol=.0001)
            rows.append(tuple(torch.tensor(v,dtype=torch.float32) for v in (z,h,push,target))+
                        (commands(h,push),))
    return rows


def scales(rows,head):
    """Time-dependent coordinate units for the early moving puck. Fit on train labels only."""
    a = torch.cat([r[-1] for r in rows])
    xy = torch.cat([r[3][:,:5] for r in rows])
    x = torch.column_stack([a,torch.ones(len(a))])
    beta = torch.linalg.lstsq(x.double(),xy.flatten(1).double(),driver="gelsd").solution.float()
    std = (xy-(x@beta).view_as(xy)).std(0).clamp_min(.1)
    # From frame six onward the puck is at rest. Use the actual A calibration at every step.
    return torch.cat((beta.view(4,5,2),head.beta.cpu()[:,None]),1),torch.cat((std,head.unit.cpu()[None]))


def coords(a,beta,unit,t):
    idx = torch.arange(t,device=a.device).clamp(max=5)
    x = torch.column_stack((a,torch.ones_like(a[:,0])))
    return torch.einsum("bi,itd->btd",x,beta[:,idx]),unit[idx]


def objective(pred,target,arm):
    sq = (pred-target).square().mean((0,2))
    if arm=="endpoint":
        return sq[-1]
    if arm!="trajectory":
        raise ValueError(arm)
    # Equal total weight for early motion and the stationary interval, plus the same cut loss.
    return sq[-1]+.5*(sq[:5].mean()+sq[5:-1].mean())


def batches(rows,epoch):
    rng = np.random.default_rng(SEED+epoch)
    lengths = [len(r[2][0]) for r in rows]
    order = []
    for t in sorted(set(lengths)):
        same = np.flatnonzero(np.array(lengths)==t)
        order.extend(rng.permutation(same).reshape(-1,2).tolist())
    rng.shuffle(order)
    return order


def run(out):
    torch.set_num_threads(2)
    locked = validate(A)
    heads = [m.to(DEVICE) for m in load_heads(A/"heads","delta",locked["selected"])]
    rows = positions(out)
    beta,unit = (v.to(DEVICE) for v in scales(rows,heads[0]))
    dest = out/"fit"
    dest.mkdir(exist_ok=False)
    spec = dict(code=digest(__file__),pilot=digest(BACKBONE),head_lock=digest(A/"heads/locked.json"),
                targets=digest(out/"positions.npz"),steps=EPOCHS*32,epochs=EPOCHS,lr=LR,seed=SEED,
                arms=ARMS,beta=beta.tolist(),unit=unit.tolist(),history={})
    write_json(dest/"setup.json",spec)
    for arm in ARMS:
        torch.manual_seed(SEED)
        net = backbone().train()
        params = [p for p in net.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params,lr=LR,weight_decay=.01)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,EPOCHS*32,eta_min=1e-6)
        history = []
        start = time.monotonic()
        for ep in range(EPOCHS):
            stats = []
            for i,pair in enumerate(batches(rows,ep)):
                z,h,push,actual,a = (torch.cat(v).to(DEVICE) for v in zip(*(rows[j] for j in pair)))
                opt.zero_grad(set_to_none=True)
                pred = rollout(net,heads,z,h,push)
                base,scale = coords(a,beta,unit,push.shape[1])
                loss = objective(pred,(actual-base)/scale,arm)
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
                opt.step()
                sched.step()
                error = (base+scale*pred.detach()-actual).abs()
                stats.append([loss.item(),norm.item(),error[:,-1,1].mean().item(),
                              error[:,:,1].mean().item()])
                if ep==i==0:
                    assert norm.item()>0 and all(p.grad is None for m in heads for p in m.parameters())
                    print(arm,"first update",stats[0],flush=True)
            history.append(np.mean(stats,0).tolist())
            print(arm,ep+1,"loss, norm, cut Y, trajectory Y",np.round(history[-1],4),
                  round(time.monotonic()-start,1),"seconds",flush=True)
        path = dest/f"{arm}.pt"
        torch.save(net.state_dict(),path)
        spec["history"][arm]=dict(epochs=history,sha=digest(path))
        write_json(dest/"training.json",spec)
        del opt,sched,net,params
    validate(A)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=OUT)
    run(p.parse_args().out)
