"""Exact-coordinate three-contact experiment. No physics calls inside the networks."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .build_cascade import ROOT, digest
from .cascade import CUE_X, GRID, TIMES, TRIPLES

OUT = Path("runs/cascade-geometry-v1")
KINDS = ("utility", "parallel", "rollout")
SEEDS = (3101, 3102, 3103, 3104, 3105)
WIDTH = 96
CHUNKS = 5
STATE = 30  # 3 samples x 4 bodies x XY, plus 6 pairwise cumulative contacts


def verify(folder, filenames):
    manifest = json.loads((folder.parent/"manifest.json").read_text())
    for file in filenames:
        if digest(folder/file) != manifest["files"][folder.name+"/"+file]:
            raise ValueError(f"Checksum mismatch for {folder/file}")


def coordinates(folder, long_long=False):
    verify(folder, ["geometry.npz", "public.npz"])
    with np.load(folder/"geometry.npz") as geo, np.load(folder/"public.npz") as menu:
        xy, kick, goal = geo["xy"], menu["kick"], menu["goal"]
        np.testing.assert_array_equal(menu["executions"], GRID)
        np.testing.assert_array_equal(menu["seconds"], TIMES)
    gaps = np.diff(xy[..., 0], axis=-1)
    if xy.shape[2:] != (3, 2) or not np.all((gaps >= 95).all(-1) == long_long):
        raise ValueError("Incorrect depth or gap split")
    return xy, kick, goal


def features(xy, kick, goal, aims=GRID):
    """[family,start,kick,shot,7] and [family,start,kick,shot,goal,1].

    Lossless up to a common Y translation and the fixed gate X offset.
    No use of hidden or post-kick coordinates.
    """
    x, y = xy[..., 0], xy[..., 1]
    dx = np.diff(x, axis=-1)
    dy = np.diff(y, axis=-1)
    raw = [(x[..., 0]-CUE_X-86)/10, (dx[..., 0]-95)/11,
           (dx[..., 1]-95)/11, dy[..., 0]/15, dy[..., 1]/15]
    cols = [v[..., None, None] for v in raw]
    cols += [kick[:, None, :, None]/75, (aims-y[..., 0, None, None])/25]
    inputs = np.stack(np.broadcast_arrays(*cols), -1)
    targets = (goal[:, None, None, None, :, 1] - y[..., 2, None, None, None])/25
    return inputs, np.broadcast_to(targets[..., None], (*inputs.shape[:-1], 2, 1))


def labels(folder, xy):
    verify(folder, ["truth.npz"])
    with np.load(folder/"truth.npz") as f:
        outcomes = f["success"].swapaxes(-2, -1)
        path, events, edges = f["path"], f["time"], f["edges"]
    # Predict displacement relative to the known, pre-kick layout and launch rail.
    path[..., 1:, 1:, :] -= xy[:, :, None, None, None]
    path[..., 1:, 0, 0] -= CUE_X
    path[..., 1:, 0, 1] -= GRID[:, None]
    motion = path[..., 1:, :, :].reshape(-1, CHUNKS, 24)/100
    contacts = []
    for a, b in zip(*np.triu_indices(4, 1)):
        first = np.where((edges[..., 0] == a) & (edges[..., 1] == b), events, np.inf).min(-1)
        contacts.append(first[..., None] <= TIMES[3::3])
    return outcomes, motion, np.stack(contacts, -1).reshape(-1, CHUNKS, 6)


def tensor(a, device):
    return torch.as_tensor(np.array(a, dtype=np.float32, order="C", copy=True), device=device)


def dataset(folder, device):
    xyz = coordinates(folder)
    x, g = features(*xyz)
    y, p, c = labels(folder, xyz[0])
    return tuple(tensor(a, device) for a in (x.reshape(-1, 7), g.reshape(-1, 2, 1),
                                            y.reshape(-1, 2), p, c))


class Predictor(nn.Module):
    """The two trajectory predictors differ only in physical feedback.

    Each query uses an encoding of the relative object geometry and the
    candidate action. Time queries can run in parallel when feedback is off.
    Goal conditioning happens after dynamics and independently per goal.
    """
    def __init__(self, kind):
        super().__init__()
        if kind not in KINDS:
            raise ValueError(kind)
        self.kind = kind
        w = WIDTH
        self.encode = nn.Sequential(nn.Linear(7, w), nn.SiLU(), nn.Linear(w, w), nn.SiLU())
        self.cell = nn.Sequential(nn.Linear(w, w), nn.SiLU(), nn.Linear(w, w), nn.SiLU())
        if kind != "utility":
            self.phase = nn.Parameter(torch.randn(CHUNKS, w)*.1)
            self.state = nn.Linear(w, STATE)
        self.read = nn.Sequential(nn.Linear(w+1, w), nn.SiLU(), nn.Linear(w, 48),
                                  nn.SiLU(), nn.Linear(48, 1))

    def forward(self, x, goal, feedback=True):
        z = self.encode(x)
        states = None
        if self.kind == "utility":
            h = self.cell(z)
        elif self.kind == "parallel":
            h = self.cell(z[:, None, :] + self.phase)
            states = self.state(h)
            h = h[:, -1]
        else:
            predictions = []
            for i in range(CHUNKS):
                inp = z+self.phase[i]
                if i and feedback:
                    prev = predictions[-1]
                    physical = torch.cat((prev[:, :24], prev[:, 24:].sigmoid()), -1)
                    inp = inp+F.pad(physical, (0, WIDTH-STATE))
                h = self.cell(inp)
                predictions.append(self.state(h))
            states = torch.stack(predictions, 1)
        logits = self.read(torch.cat((h[:, None].expand(-1, goal.size(1), -1), goal), -1))
        return logits.squeeze(-1), states


def loss_for(model, batch):
    x, g, y, motion, contacts = batch
    logits, states = model(x, g)
    loss = F.binary_cross_entropy_with_logits(logits, y)
    if states is not None:
        loss = loss + F.smooth_l1_loss(states[..., :24], motion, beta=.1)
        loss = loss + .2*F.binary_cross_entropy_with_logits(states[..., 24:], contacts)
    return loss


@torch.inference_mode()
def predict(model, x, g, feedback=True, batch=4096):
    n = len(x)
    xf, gf = x.reshape(-1, 7), g.reshape(-1, 2, 1)
    result = []
    for i in range(0, len(xf), batch):
        scores, _ = model(xf[i:i+batch], gf[i:i+batch], feedback=feedback)
        result.append(scores.sigmoid())
    prob = torch.cat(result).cpu().numpy().reshape(n, 2, 2, len(GRID), 2).swapaxes(-2, -1)
    return prob[..., TRIPLES].mean(-1)
