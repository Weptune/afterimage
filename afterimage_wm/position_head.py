"""Experiment A. Supervised position readout for a frozen imagined branch."""
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .probe_puck_position import registered
from .puck_position import aim_indices, SEEDS
from .score_gate_b15 import AIM

SOURCES = {"delta":"imagined_delta", "grid":"imagined_grid_cut",
           "dino":"dino", "reference":"imagined_reference"}
STEPS = 300


def patches(grid, home):
    """Home-aligned sampling only. No RGB, detector, sibling state or simulator position."""
    crop = registered(np.asarray(grid), np.asarray(home, dtype=float))
    return torch.tensor(crop, dtype=torch.float32)


def commands(home, push):
    way = (np.asarray(push, dtype=float)[:, :2] - np.asarray(home)[:, None]) * 1000
    return torch.tensor(way.reshape(len(home), 4)[:, 1:], dtype=torch.float32)


class PositionHead(nn.Module):
    """Predict pre-shot XY in millimeters relative to the bridge.

    The push-only linear path is fitted first. Train a visual correction on
    the remaining position error. All saved normalization is training-only.
    """
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        if kind == "shared":
            self.visual = nn.Sequential(nn.Dropout(.1),nn.Linear(384,12), nn.SiLU(),
                                        nn.Flatten(),nn.Linear(108,32),nn.SiLU(),nn.Linear(32,2))
        elif kind == "wide":
            self.visual = nn.Sequential(nn.Flatten(),nn.Dropout(.2),nn.Linear(3456,32),
                                        nn.SiLU(),nn.Linear(32,2))
        else:
            raise ValueError(kind)
        for name,shape in (("mean",(9,384)),("scale",(9,1)),("beta",(4,2)),("unit",(2,))):
            self.register_buffer(name, torch.zeros(shape))

    def correction(self, x):
        return self.visual((x-self.mean)/self.scale)

    def baseline(self, a):
        return a @ self.beta[:3] + self.beta[3]

    def forward(self, x, a):
        return self.baseline(a) + self.unit*self.correction(x)


def train_head(kind, x, a, xy, seed):
    torch.manual_seed(seed)
    net = PositionHead(kind)
    assert not x.requires_grad and not a.requires_grad and not xy.requires_grad
    design = torch.column_stack((a,torch.ones(len(a))))
    net.beta.copy_(torch.linalg.lstsq(design.double(),xy.double(),driver="gelsd").solution)
    net.mean.copy_(x.mean(0))
    net.scale.copy_((x-net.mean).square().mean((0,2)).sqrt().clamp_min(1e-5)[:,None])
    residual = xy-net.baseline(a)
    net.unit.copy_(residual.std(0).clamp_min(1e-5))
    opt = torch.optim.AdamW(net.parameters(),lr=.0015,weight_decay=.02)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS)
    for _ in range(STEPS):
        opt.zero_grad(set_to_none=True)
        err = net.correction(x)-residual/net.unit
        loss = err.square().mean()
        loss.backward()
        opt.step()
        schedule.step()
    return net.eval()


def load_heads(folder, source, kind):
    group = []
    for seed in SEEDS:
        net = PositionHead(kind)
        net.load_state_dict(torch.load(Path(folder)/f"{source}_{kind}_{seed}.pt",
                                       map_location="cpu", weights_only=True))
        group.append(net.requires_grad_(False).eval())
    return group


@torch.inference_mode()
def predict(group, x, a):
    return torch.stack([model(x,a) for model in group]).mean(0).numpy()


@torch.inference_mode()
def recommend(group, branch, reference, home, push):
    """One or more independent pre-shot grids as NumPy arrays. No candidate outcomes."""
    xy = predict(group, patches(branch-reference, home), commands(home, push))
    return xy, AIM[aim_indices(xy[:,1])]


@torch.inference_mode()
def imagined_prefix(net, z0, home, first, siblings=1):
    """Run just the first push and delay. Read the last dense reference before the shot.

    z0 is a batch of initial DINO grids. Each item owns an independent reference.
    Use siblings=51 to match archived GPU matrix shapes during a replay check.
    """
    if net.training or any(p.requires_grad for p in net.parameters()):
        raise ValueError("Expected a frozen evaluation backbone")
    b = len(z0)
    device = next(net.parameters()).device
    z0, home, first = (torch.as_tensor(a, device=device, dtype=torch.float32)
                       for a in (z0,home,first))
    refs = home[:,None].expand(-1,first.shape[1],-1)
    last = {}

    def read_ref(module, args, output):
        # Only dense reference calls project all 196 patches. Branch calls project 32.
        if output.shape[1] == 196:
            last["ref"] = last.get("ref", z0)+output

    handle = net.out_proj.register_forward_hook(read_ref)
    try:
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type=="cuda"):
            m = net.observe_prefix(z0[:,None], home[:,None])
            z, mem, actions, prev = [a.repeat_interleave(siblings,0) for a in (z0,m,first,home)]
            result = net.rollout_counterfactual(z,mem,actions,prev,ref_actions=refs,n_groups=b)
    finally:
        handle.remove()
    return result["z_final"][::siblings].float().cpu().numpy(), last["ref"].float().cpu().numpy()
