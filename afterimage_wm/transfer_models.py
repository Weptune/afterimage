"""Shared object-centric trajectory predictors for the locked transfer suite."""
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .build_suite import ROOT, Observations, archive
from .suite_worlds import SOURCE, STEPS

OUT = Path("runs/transfer-paired-v1")
KINDS = ("direct", "rollout")
SEEDS = (451, 452, 453, 454, 455)
SCALE = np.array([4., 4., 1., 1., .45, .08], np.float32)
BLOCKS, LENGTH, PREFIX = 5, 4, 7
WIDTH = 96


def encode(bodies, scene, actions):
    """Each dynamic receiver pools directed messages from every present body.

    Features are independent of absolute XY, slot number and the requested goals.
    The controlled body is marked. The seven force descriptors absent in all
    source examples are retained, with zero-initialized input weights.
    """
    b = np.asarray(bodies, dtype=np.float32)
    n, slots = b.shape[:2]
    s = np.asarray(scene, dtype=np.float32)
    actor = (np.arange(slots) == s[:, 2:3]).astype(np.float32)
    props = np.concatenate([b[..., 2:], actor[..., None]], -1)
    props = props * np.array([1, 1, 1, .1, 4, 4, 1, 1, 1, 1], np.float32)
    attrs = np.concatenate([s[:, :2], s[:, 3:4], s[:, 6:]], -1)
    attrs *= np.array([.25, 1, .2, 1, 1, 1, .05, 1, 1, .25], np.float32)
    shape = (n, slots, slots)
    distance = b[:, None, :, :2]-b[:, :, None, :2]
    edges = np.concatenate([distance*4, np.broadcast_to(props[:, :, None], (*shape, 10)),
                            np.broadcast_to(props[:, None], (*shape, 10)),
                            np.broadcast_to(attrs[:, None, None], (*shape, 10))], -1)
    mask = (b[..., 6] > 0).astype(np.float32)
    dynamic = (b[..., 8] > 0).astype(np.float32)
    return (edges, mask, dynamic, s[:, 3].astype(np.int64), np.asarray(actions, dtype=np.float32))


def training_data(device):
    arrays = []
    for world in SOURCE:
        folder = ROOT/"train"/world
        d = Observations(folder).data
        # All source scenes have at most four occupied slots. Empty padding
        # can be removed during training and added back without changing the model.
        assert not d["bodies"][:, 4:, 6].any()
        b = d["bodies"][:, :4]
        with np.load(archive(folder, "truth")) as f:
            target = f["paths"][:, :, :, :4].copy()
        target -= b[:, None, None, :, :6]
        target *= SCALE
        arrays.append((*encode(b, d["scene"], d["actions"]), target))
    return tuple(torch.as_tensor(np.concatenate(a), device=device) for a in zip(*arrays))


class TransferNet(nn.Module):
    def __init__(self, kind):
        super().__init__()
        if kind not in KINDS:
            raise ValueError(kind)
        self.kind = kind
        self.edge = nn.Sequential(nn.Linear(32, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU())
        # These coefficients are never observed at nonzero values during fitting.
        with torch.no_grad():
            self.edge[0].weight[:, -7:].zero_()
        self.context = nn.Sequential(nn.Linear(64+10, WIDTH), nn.SiLU(), nn.Linear(WIDTH, WIDTH))
        self.prefix_head = nn.Sequential(nn.SiLU(), nn.Linear(WIDTH, PREFIX*6))
        self.command = nn.Sequential(nn.Linear(WIDTH+2, WIDTH), nn.SiLU(), nn.Linear(WIDTH, WIDTH))
        self.phase = nn.Parameter(torch.randn(BLOCKS, WIDTH)*.12)
        self.cell = nn.Sequential(nn.Linear(WIDTH, WIDTH), nn.SiLU(),
                                  nn.Linear(WIDTH, WIDTH), nn.SiLU(),
                                  nn.Linear(WIDTH, LENGTH*6))
        self.register_buffer("ticks", torch.arange(STEPS))

    def scene_code(self, edges, mask, dynamic):
        # Each edge contains the receiver's properties in 2:12.
        messages = self.edge(edges)*mask[:, None, :, None]
        pooled = messages.sum(2)/mask.sum(1)[:, None, None].sqrt()
        code = self.context(torch.cat([pooled, edges[:, :, 0, 2:12]], -1))
        pre = self.prefix_head(code).reshape(*code.shape[:2], PREFIX, 6)
        return code, pre*dynamic[:, :, None, None]

    @staticmethod
    def feedback(last, dynamic):
        # Previous physical displacement/velocity changes, per object and scene.
        change = last*dynamic[..., None]
        others = change.sum(1, keepdim=True)-change
        return F.pad(torch.cat((change, others), -1), (0, WIDTH-12))

    def decode(self, code, pre, dynamic, delay, action, feedback=True):
        n, m, _ = code.shape
        ctx = self.command(torch.cat([code, action[:, None].expand(-1, m, -1)], -1))
        query = ctx[:, None]+self.phase[None, :, None]
        if self.kind == "direct" or not feedback:
            segments = self.cell(query)
        else:
            gather = (delay-1).clamp_min(0)[:, None, None, None].expand(-1, m, 1, 6)
            state = pre.gather(2, gather).squeeze(2)*(delay > 0)[:, None, None]
            segments = []
            for i in range(BLOCKS):
                block = self.cell(query[:, i]+self.feedback(state, dynamic))
                segments.append(block)
                state = block[..., -6:]
            segments = torch.stack(segments, 1)
        future = segments.transpose(1, 2).reshape(n, m, STEPS, 6)*dynamic[:, :, None, None]
        # Only the no-command prefix is visible before the impulse. Query blocks
        # start at the impulse, and samples beyond the one-second horizon are dropped.
        ticks = self.ticks[None, :]-delay[:, None]
        idx = torch.where(ticks < 0, self.ticks[None, :], ticks+PREFIX)
        both = torch.cat([pre, future], 2)
        return both.gather(2, idx[:, None, :, None].expand(-1, m, -1, 6)).transpose(1, 2)

    def forward(self, edges, mask, dynamic, delay, action, feedback=True):
        return self.decode(*self.scene_code(edges, mask, dynamic), dynamic, delay, action, feedback)

    def menus(self, edges, mask, dynamic, delay, actions, feedback=True):
        code, pre = self.scene_code(edges, mask, dynamic)
        n, a, _ = actions.shape
        tiled = [v.repeat_interleave(a, 0) for v in (code, pre, dynamic, delay)]
        paths = self.decode(*tiled, actions.flatten(0, 1), feedback)
        return paths.reshape(n, a, *paths.shape[1:])


def loss_for(model, data, ids):
    edges, mask, dynamic, delay, actions, targets = data
    scene, shot = ids//actions.size(1), ids%actions.size(1)
    x = [t.index_select(0, scene) for t in (edges, mask, dynamic, delay)]
    pred = model(*x, actions[scene, shot])
    errors = F.smooth_l1_loss(pred, targets[scene, shot], beta=.10, reduction="none")
    body_loss = errors.mean((1, 3))
    return ((body_loss.sum(1)/x[2].sum(1)).mean()+body_loss[:, 0].mean())*.5


@torch.inference_mode()
def predict(model, obs, device="cuda", feedback=True):
    d = obs.data
    arrays = [torch.as_tensor(x, device=device) for x in encode(d["bodies"], d["scene"], d["actions"])]
    y = torch.cat([model.menus(*(v[i:i+32] for v in arrays), feedback=feedback)
                   for i in range(0, len(obs), 32)]).cpu().numpy()
    return y/SCALE + d["bodies"][:, None, None, :, :6].astype(np.float32)
