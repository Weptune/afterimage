"""One-push predictor for B1.6. Public inference needs only initial RGB and commands."""
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .score_gate_b15 import AIM, choose

SEEDS = (11, 23, 37, 53, 71)
STEPS = 600
OUT = Path("runs/gate-b16-position-v1")


def initial_xy(frame, home):
    """Same color mask and fixed camera projection as the B1.6 RGB rule, in mm from home."""
    red, green, blue = frame.transpose(2, 0, 1)
    strip = np.abs(np.arange(196)[:, None] - 97.5) < 34
    rows, cols = np.nonzero(strip & (red > 160) & (green < 230) & (blue < 90))
    if len(rows) < 8:
        raise ValueError("Puck not detectable from initial image")
    focal = 98 / np.tan(np.deg2rad(22))
    u, v = (cols.mean() - 97.5)/focal, (97.5 - rows.mean())/focal
    depth = (1.12 - .046) / (.992 - .126*v)
    return 1000 * (np.array([depth*u, -.14 + depth*(.126 + .992*v)]) - home)


def features(frame, home, push):
    # First waypoint x is fixed relative to home. After the strike all commands are home.
    waypoints = 1000 * (np.asarray(push[:2], dtype=float) - home)
    return np.r_[initial_xy(frame, home), waypoints[0, 1], waypoints[1]]


def aim_indices(y_mm):
    """Nearest of the 25 nominal shots. This reads no simulator outcomes."""
    return choose(-abs(np.asarray(y_mm)[..., None] - AIM))


class PuckPredictor(nn.Module):
    """Regress the final (forward, lateral) displacement relative to the bridge in mm."""

    def __init__(self, inputs=5):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(inputs, 32), nn.SiLU(),
                                 nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, 2))
        for name, width in (("x", inputs), ("y", 2)):
            self.register_buffer(name + "_mu", torch.zeros(width))
            self.register_buffer(name + "_sd", torch.ones(width))

    def standardized(self, x):
        return self.net((x - self.x_mu) / self.x_sd)

    def forward(self, x):
        return self.standardized(x) * self.y_sd + self.y_mu

    @torch.inference_mode()
    def recommend(self, frame, home, push):
        x = torch.as_tensor(features(frame, home, push), dtype=torch.float32)
        xy = self(x).numpy()
        return xy, int(AIM[aim_indices(xy[1])])

    @classmethod
    def load(cls, path):
        model = cls()
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        return model.eval()


def fit(x, y, seed):
    """Single CPU fit. Both normalization and gradients use training examples only."""
    torch.manual_seed(seed)
    x, y = (torch.as_tensor(z.reshape(-1, z.shape[-1]), dtype=torch.float32) for z in (x, y))
    model = PuckPredictor(x.shape[-1])
    for name, data in (("x", x), ("y", y)):
        getattr(model, name + "_mu").copy_(data.mean(0))
        getattr(model, name + "_sd").copy_(data.std(0).clamp_min(1e-5))
    target = (y - model.y_mu) / model.y_sd
    opt = torch.optim.AdamW(model.parameters(), lr=.005, weight_decay=.01)
    for _ in range(STEPS):
        opt.zero_grad(set_to_none=True)
        loss = (model.standardized(x) - target).square().mean()
        loss.backward()
        opt.step()
    return model.eval()
