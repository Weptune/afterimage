"""Optional articulated context branch. Does not modify V2 checkpoint keys."""
from dataclasses import dataclass

import torch
from torch import nn

from .model import mlp


@dataclass
class MotorClip:
    # T intervals, D generalized coordinates and N moving links. All xyz in V2 axes.
    actions: torch.Tensor       # T,D,21, see motor_replay.CHANNELS
    owner: torch.Tensor         # D -> N
    parents: torch.Tensor       # N -> N, -1 for root
    dt: torch.Tensor            # T, seconds
    observed: torch.Tensor      # T,N,3
    nominal: torch.Tensor       # T,N,3
    sensitivity: torch.Tensor   # T,N,3 parameters,3 xyz
    prior: torch.Tensor         # N,3 log ratios (mass, gravity, sliding friction)
    support: torch.Tensor       # N,3 identifiable components
    local_mass: bool


@dataclass
class MotorEstimate:
    log_mass: torch.Tensor
    log_gravity: torch.Tensor
    log_friction: torch.Tensor
    code: torch.Tensor
    attention: torch.Tensor


class MotorContextEncoder(nn.Module):
    """Shared weights over DOFs, links and time. The original V2 supplies scene tokens.

    Zero-initialized residuals preserve the analytic estimate on first use. Set
    use_prior=False to test a future learned-only readout with the same features.
    """
    def __init__(self, scene_width=384, width=96):
        super().__init__()
        self.action = mlp(21, width, width)
        self.scene = nn.Linear(scene_width, width)
        # observed displacement, nominal displacement, error, both velocities,
        # error velocity, response derivatives, interval duration and elapsed time
        self.motion = mlp(6 * 3 + 9 + 2, width, width)
        self.interaction = mlp(5 * width, 2 * width, width)
        self.temporal = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(width, 4, 2 * width, batch_first=True,
                                       activation='gelu', dropout=0., norm_first=True),
            1, enable_nested_tensor=False)
        self.score = nn.Linear(width, 1)
        self.fuse = mlp(width * 2 + 8, width, width)
        self.mass = nn.Linear(width, 1)
        self.environment = nn.Linear(width, 2)
        for head in (self.mass, self.environment):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def forward(self, scene, prepared, clip, *, use_prior=True):
        h, _ = prepared
        t, n, _ = clip.observed.shape
        if clip.observed.shape != clip.nominal.shape or h.shape[0] != n:
            raise ValueError('Motor clip and moving links must align.')
        dt = clip.dt[:, None, None]
        start = scene.start[None]
        error = clip.observed - clip.nominal
        velocity = torch.diff(clip.observed, dim=0, prepend=start) / dt
        nominal_v = torch.diff(clip.nominal, dim=0, prepend=start) / dt
        features = torch.cat((clip.observed - start, clip.nominal - start, error,
                              velocity, nominal_v, velocity - nominal_v,
                              clip.sensitivity.flatten(-2), dt.expand(-1, n, -1),
                              dt.cumsum(0).expand(-1, n, -1)), dim=-1)
        # Log-like compression preserves sign and exact zero across actuator scales.
        dof = self.action(torch.asinh(clip.actions))
        routing = (clip.owner[:, None] == torch.arange(n, device=h.device)).to(h.dtype)
        effort = routing.T @ dof
        motion = self.motion(torch.asinh(features))
        scene_token = self.scene(h)[None].expand(t, -1, -1)
        local = scene_token + effort + motion
        parent = (clip.parents[:, None] == torch.arange(n, device=h.device)).to(h.dtype)
        children = parent.T / parent.sum(0)[:, None].clamp_min(1)
        x = self.interaction(torch.cat((scene_token, effort, motion,
                                       parent @ local, children @ local), dim=-1)) + local
        encoded = self.temporal(x.transpose(0, 1))
        weights = self.score(encoded).squeeze(-1).softmax(-1)
        pooled = (weights[..., None] * encoded).sum(1)
        prior = clip.prior if use_prior else torch.zeros_like(clip.prior)
        flags = pooled.new_tensor([use_prior, clip.local_mass]).expand(n, -1)
        code = self.fuse(torch.cat((pooled, pooled.mean(0).expand_as(pooled),
                                    prior, clip.support, flags), dim=-1))
        link = self.mass(code).squeeze(-1)
        # In global mode a shared multiplier preserves inertial ratios.
        if not clip.local_mass:
            link = link.mean().expand(n)
        global_delta = self.environment(code.mean(0))
        mass = (prior[:, 0] + link.tanh()) * clip.support[:, 0]
        env = (prior[0, 1:] + global_delta.tanh()) * clip.support[0, 1:]
        return MotorEstimate(mass.clamp(-1, 1), *env.clamp(-1, 1).unbind(), code, weights)

