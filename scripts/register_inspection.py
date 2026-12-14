"""Shift the camera stream using only the offer seen before paying for a photograph."""
import json
import numpy as np
import torch
from torch import nn
from scripts.visual_inspection import (VIEWS, YAWS, network, load_view, templates, compress, planner,
                                       visual_filter, evaluate, save)
from scripts.visual_worlds import trials

EXTRA = (1.5,-4.25)


def reader():
    nets=nn.ModuleDict({k:network(n) for k,n in [("route",16),("move",6),("offer",8),("fault",4)]})
    nets.load_state_dict(torch.load(VIEWS/"parser.pt",weights_only=True,map_location="cpu"))
    return nets.eval()


def residuals(offer, nominal):
    # Sum squared error over a fixed 52-column interior to avoid padding effects.
    target=nominal.reshape(-1,4,64,3)[:,:,6:-6].flatten(1)
    x=compress(offer).reshape(-1,4,64,3)
    errors=[]
    for dx in range(-6,7):
        region=x.roll(dx,2)[:,:,6:-6].flatten(1)
        errors.append(torch.cdist(region,target).min(1).values)
    return torch.stack(errors,1)


def estimate(offer, nominal):
    return residuals(offer, nominal).argmin(1)-6


def shift(images,dx):
    out=torch.empty_like(images)
    for v in torch.unique(dx):
        mask=dx==v
        out[mask]=images[mask].roll(int(v),-2)
    return out


def route_reader(seed):
    net=network(16)
    net.load_state_dict(torch.load(VIEWS/f"outcome-{seed}.pt",weights_only=True,map_location="cpu"))
    return net.eval()


@torch.inference_mode()
def run():
    torch.set_num_threads(1)
    nets=reader()
    ref=templates()["offer"][0]
    signs=visual_filter()
    record={}
    for yaw in (*YAWS,*EXTRA):
        cases=[c for _,pair in trials(12000 if yaw in EXTRA else 10000) for c in pair]
        raw=load_view(yaw)
        dx=estimate(raw[0][:,-1],ref)
        print("yaw",yaw,"shifts",np.unique(dx.numpy(),return_counts=True),flush=True)
        assert torch.equal(dx[::2],dx[1::2])
        aligned=[shift(z,dx) for z in raw]
        np.save(VIEWS/f"shifts-{yaw}.npy",dx.numpy())
        for seed in range(1,6):
            model=planner(seed)
            learned=route_reader(seed)
            conditions=[("outcome",aligned,learned)]
            if yaw!=0:
                conditions.append(("aligned",aligned,None))
            if yaw in EXTRA:
                conditions.append(("unshifted",raw,None))
            for tag,data,net in conditions:
                mode=f"{tag}-s{seed}-yaw{yaw}"
                record[mode]=save(list(evaluate(data,cases,nets,model,signs,tag,net)),mode)
        (VIEWS/"alignment.json").write_text(json.dumps(record,indent=1)+"\n")


if __name__=="__main__":
    run()
