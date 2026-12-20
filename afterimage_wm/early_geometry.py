"""Experiment C. A persistent XY state alongside the frozen B rollout.

For this apparatus the first waypoint is a lateral aim with no puck motion.
The strike and four retraction steps update position and velocity. The remaining
commands are static home holds, so the final position is copied through them.
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .build_early_geometry import OUT, digest, write_json
from .build_rollout_positions import OUT as B
from .puck_position import SEEDS, STEPS, fit

KINDS = ("hybrid","geometry")


class BranchGeometry(nn.Module):
    """Per-branch state in millimeters. Reuse the same motion cell across five transitions."""
    def __init__(self, hybrid):
        super().__init__()
        self.hybrid = hybrid
        self.context = nn.Sequential(nn.Linear(5,32),nn.SiLU())
        self.cell = nn.Sequential(nn.Linear(32+5+4+2,32),nn.SiLU(),nn.Linear(32,2))
        for k,shape in (("mu",(5,)),("sd",(5,)),("step_mean",(5,2)),("step_sd",(5,2)),
                        ("xy_sd",(5,2)),("feature_mean",(6,2)),("feature_sd",(6,2))):
            self.register_buffer(k,torch.zeros(shape))

    @torch.no_grad()
    def calibrate(self,x,signals,target):
        self.mu.copy_(x.mean(0))
        self.sd.copy_(x.std(0).clamp_min(.01))
        diff = target[:,1:]-target[:,:-1]
        self.step_mean.copy_(diff.mean(0))
        self.step_sd.copy_(diff.std(0).clamp_min(1.))
        self.xy_sd.copy_(target[:,1:].std(0).clamp_min(1.))
        self.feature_mean.copy_(signals.mean(0))
        self.feature_sd.copy_(signals.std(0).clamp_min(1.))

    def forward(self,x,signals):
        # x = early XY relative to bridge, plus relative aim Y and strike XY.
        xy = start = x[:,:2]
        state = self.context((x-self.mu)/self.sd)
        velocity = torch.zeros_like(xy)
        history = [xy]
        phase = torch.eye(5,device=x.device,dtype=x.dtype)
        if self.hybrid:
            signal = (signals-self.feature_mean)/self.feature_sd
            # Randomly suppress visual corrections for a whole branch during training.
            signal = signal * F.dropout(torch.ones_like(signal[:,:1,:1]),.25,self.training)
        else:
            signal = torch.zeros_like(signals)
        for t in range(5):
            obs = torch.cat((state,phase[t].expand(len(x),5),(xy-start)/200.,
                             velocity/80.,signal[:,t+1]*.2),1)
            velocity = self.step_mean[t]+self.step_sd[t]*self.cell(obs)
            xy = xy+velocity
            history.append(xy)
        return torch.stack(history,1)

    @torch.inference_mode()
    def through_delay(self,x,signals,length):
        if length<6:
            raise ValueError("Incomplete stroke")
        states = self(x,signals)
        return torch.cat((states,states[:,-1:].expand(-1,length-6,-1)),1)


def arrays(out,split):
    index = json.loads((out/"features.json").read_text())
    assert index["code"]==digest(Path(__file__).with_name("early_geometry_features.py"))
    path = out/f"{split}_features.npz"
    assert index["files"][split]==digest(path)
    with np.load(path) as f:
        return dict(f)


def tensors(d):
    x = np.concatenate((d["start"],d["cmd"]),-1)
    return (torch.tensor(x.reshape(-1,5),dtype=torch.float32),
            torch.tensor(d["early_b"].reshape(-1,6,2),dtype=torch.float32))


def train_one(x,s,target,seed,hybrid):
    torch.manual_seed(seed)
    model = BranchGeometry(hybrid)
    model.calibrate(x,s,target)
    opt = torch.optim.AdamW(model.parameters(),lr=.005,weight_decay=.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.0002)
    for _ in range(STEPS):
        pred = model(x,s)
        err = ((pred[:,1:]-target[:,1:])/model.xy_sd).square()
        loss = err.mean()+err[:,-1].mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        sched.step()
    model.eval()
    with torch.no_grad():
        return model,float(abs(model(x,s)[:,-1,1]-target[:,-1,1]).mean())


def run(out):
    torch.set_num_threads(1)
    dest = out/"models"
    dest.mkdir(exist_ok=False)
    tr = arrays(out,"train")
    x,s = tensors(tr)
    ground = B/"positions.npz"
    assert digest(ground)==json.loads((B/"positions.json").read_text())["sha"]
    with np.load(ground) as f:
        motion = np.concatenate([f[str(i)][:,1:7] for i in range(64)])
        stop = np.concatenate([f[str(i)][:,-1] for i in range(64)])
    # The delay is a copy. Supervise its prediction against the actual final stop.
    motion[:,-1] = stop
    target = torch.tensor(motion,dtype=torch.float32)
    spec = dict(code=digest(__file__),targets=digest(ground),seeds=SEEDS,steps=STEPS,
                features=digest(out/"train_features.npz"),weights={},train_y={},params={},
                primary="hybrid",decision="nearest aim to mean predicted Y at final update")
    write_json(dest/"setup.json",spec)
    start = time.monotonic()
    for seed in SEEDS:
        for key in (*KINDS,"direct"):
            if key=="direct":
                # Identical five inputs, examples, seeds and optimizer steps.
                model = fit(x.numpy(),stop,seed)
                with torch.no_grad():
                    mae = float(abs(model(x)[:,1]-target[:,-1,1]).mean())
            else:
                model,mae = train_one(x,s,target,seed,key=="hybrid")
            path = dest/f"{key}_{seed}.pt"
            torch.save(model.state_dict(),path)
            spec["weights"][path.name] = digest(path)
            spec["params"][key] = sum(p.numel() for p in model.parameters())
            spec["train_y"][path.stem] = mae
            print(key,seed,round(mae,3),"mm train",round(time.monotonic()-start,1),"s",flush=True)
    write_json(dest/"locked.json",spec)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=OUT)
    run(p.parse_args().out)
