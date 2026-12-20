"""Trainable three-trial conditioning for the paired object-centric predictors."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .demo_memory import weights
from .transfer_models import BLOCKS, LENGTH, PREFIX, SCALE, STEPS, WIDTH, TransferNet, encode

VARIANTS = ("context", "hybrid")


def inputs(d, observed, device):
    if d["scene"][:, 6:].any():
        raise ValueError("Private physics must be masked")
    if observed.shape != (len(d["bodies"]), 3, STEPS, 2):
        raise ValueError("Expected three tracked XY paths")
    pos = d["bodies"][:, 0, :2]
    start = d["demo_bodies"][:, 0, :2]
    delta = observed-start[:, None, None]
    coeff = weights(d["actions"], d["demo_actions"])
    arrays = (*encode(d["bodies"], d["scene"], d["actions"]), d["demo_actions"],
              delta, start-pos, coeff)
    return tuple(torch.as_tensor(x, dtype=torch.long if i == 3 else torch.float32, device=device)
                 for i, x in enumerate(arrays))


class PhysicsContext(nn.Module):
    """Shared clip encoder, invariant to a joint permutation of commands and clips."""
    def __init__(self):
        super().__init__()
        self.trial = nn.Sequential(nn.Linear(2+4*STEPS, 96), nn.SiLU(),
                                   nn.Linear(96, 64), nn.SiLU())
        self.fuse = nn.Sequential(nn.Linear(130, WIDTH), nn.SiLU(), nn.Linear(WIDTH, WIDTH))
        nn.init.zeros_(self.fuse[-1].weight)
        nn.init.zeros_(self.fuse[-1].bias)

    def forward(self, commands, delta, shift, coeff):
        velocity = torch.diff(F.pad(delta, (0, 0, 1, 0)), dim=2)*20
        trial = self.trial(torch.cat((commands, delta.flatten(2)*2, velocity.flatten(2)), -1))
        return self.fuse(torch.cat((trial.mean(1), (trial*coeff[..., None]).sum(1), shift*10), -1))


class ContextNet(TransferNet):
    def __init__(self, kind, variant):
        super().__init__(kind)
        if variant not in VARIANTS:
            raise ValueError(variant)
        self.variant = variant
        self.physics = PhysicsContext()

    def forward(self, edges, mask, dynamic, delay, action, commands, delta, shift, coeff,
                *, blank=False, wrong_code=None):
        code, pre = self.scene_code(edges, mask, dynamic)
        n, m, _ = code.shape
        ctx = self.command(torch.cat((code, action[:, None].expand(-1, m, -1)), -1))
        if not blank:
            learned = self.physics(commands, delta if wrong_code is None else wrong_code, shift, coeff)
            ctx = ctx + learned[:, None]
        query = ctx[:, None]+self.phase[None, :, None]
        # Hybrid uses displacement from the *other* start. Align absolute time
        # to impulse-relative blocks before feeding corrected states forward.
        skip = None
        if self.variant == "hybrid":
            prior = (coeff[..., None, None]*delta).sum(1)*float(SCALE[0])
            idx = (self.ticks[None]+delay[:, None]).clamp_max(STEPS-1)
            prior = prior.gather(1, idx[..., None].expand(-1, -1, 2))
            skip = F.pad(prior[:, :, None], (0, 4, 0, m-1)).reshape(
                n, BLOCKS, LENGTH, m, 6).transpose(2, 3).flatten(3)
        if self.kind == "direct":
            segments = self.cell(query)
            if skip is not None:
                segments = segments+skip
        else:
            idx = (delay-1).clamp_min(0)[:, None, None, None].expand(-1, m, 1, 6)
            state = pre.gather(2, idx).squeeze(2)*(delay > 0)[:, None, None]
            segments = []
            for i in range(BLOCKS):
                block = self.cell(query[:, i]+self.feedback(state, dynamic))
                if skip is not None:
                    block = block+skip[:, i]
                segments.append(block)
                state = block[..., -6:]
            segments = torch.stack(segments, 1)
        future = segments.transpose(1, 2).reshape(n, m, STEPS, 6)*dynamic[:, :, None, None]
        ticks = self.ticks[None]-delay[:, None]
        idx = torch.where(ticks < 0, self.ticks[None], ticks+PREFIX)
        return torch.cat((pre, future), 2).gather(
            2, idx[:, None, :, None].expand(-1, m, -1, 6)).transpose(1, 2)


def select(data, scene, shot):
    return tuple(x[scene, shot] if i in (4, 8) else x.index_select(0, scene)
                 for i, x in enumerate(data))


@torch.inference_mode()
def predict_xy(net, data, start, blank=False, wrong_code=None):
    n, a = data[4].shape[:2]
    paths = []
    for ids in torch.arange(n*a, device=data[0].device).split(512):
        scene, shot = ids//a, ids%a
        wrong = None if wrong_code is None else wrong_code.index_select(0, scene)
        y = net(*select(data, scene, shot), blank=blank, wrong_code=wrong)
        paths.append(y[:, :, 0, :2])
    xy = torch.cat(paths).reshape(n, a, STEPS, 2).cpu().numpy()/SCALE[:2]
    return xy+start[:, None, None].astype(np.float32)
