"""3D world-model design probe. Inference shapes and symmetries only.

Weights are random. This module has no fitting, checkpoint or action selection.
The graph operates on an unpadded set of N bodies in a single scene. The batch
axis represents alternative futures, never object slots.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

from .profile_scale import Block, HEAD

DT = 0.25
BINS = 4


def read_public(state, device="cpu"):
    if set(state) != {"bodies", "gravity", "floor"}:
        raise ValueError("Only physical state is accepted")
    x = torch.tensor(state["bodies"], dtype=torch.float32, device=device)
    g = torch.tensor(state["gravity"], dtype=torch.float32, device=device)
    if x.ndim != 2 or x.shape[1] != 28 or not len(x) or g.shape != (3,):
        raise ValueError("Invalid body or gravity shape")
    if (not x.isfinite().all() or not g.isfinite().all() or state["floor"] not in (0, 1)
            or (x[:, 13:16] <= 0).any() or not torch.all((x[:, 16] == 0) | (x[:, 16] == 1))
            or not torch.allclose(x[:, 6:10].norm(dim=-1), torch.ones_like(x[:, 0]), atol=1e-4)
            or not torch.all(x[:, 23:].sum(-1) == 1)):
        raise ValueError("Invalid physical state")
    return x, g, float(state["floor"])


def sweep(pos, vel, radius, dt=DT):
    """Relative straight-line approach per directed edge, including fast crossings.

    Radius is a coarse bound, never an assertion of physical contact.
    """
    dp = pos[:, None, :, :] - pos[:, :, None, :]
    dv = vel[:, None, :, :] - vel[:, :, None, :]
    t = (-(dp*dv).sum(-1, keepdim=True) / dv.square().sum(-1, keepdim=True).clamp_min(1e-8)).clamp(0, dt)
    closest = dp + dv*t
    gap = closest.norm(dim=-1, keepdim=True) - (radius[:, None] + radius[None, :])
    return torch.cat([dp/10, dv/16, closest/10, t/dt, gap/10], -1)


def advance_rotation(q, omega, dt=DT):
    """Left multiply XYZW orientation by a world-frame angular displacement."""
    half = omega * (0.5*dt)
    angle = half.norm(dim=-1, keepdim=True)
    u, w = half*torch.sinc(angle/math.pi), angle.cos()
    v, s = q[..., :3], q[..., 3:]
    return F.normalize(torch.cat([w*v + s*u + torch.linalg.cross(u, v),
                                  w*s - (u*v).sum(-1, keepdim=True)], -1), dim=-1)


class RigidProbe(nn.Module):
    """Dense reference for small scenes. No slot IDs, goals, names or scene labels."""
    def __init__(self, width=96, depth=2):
        super().__init__()
        if width % HEAD:
            raise ValueError("Width must divide into attention heads")
        self.body = nn.Sequential(nn.Linear(15, width), nn.SiLU(), nn.Linear(width, width))
        self.motion = nn.Linear(3+4+3+3+2, width)
        self.edge = nn.Linear(11, width)
        self.src = nn.Linear(width, width)
        self.dst = nn.Linear(width, width)
        self.pool = nn.Linear(width, width)
        self.blocks = nn.Sequential(*(Block(width) for _ in range(depth)))
        self.event = nn.Linear(width, BINS)
        self.event_node = nn.Linear(width, BINS)
        self.update = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 12+BINS))

    def forward(self, x, gravity, floor, command, control, steps=8):
        # command[B,N,3] replaces linear velocity wherever control[B,N,1]
        # is true. Uncontrolled bodies retain their measured velocity.
        n, b = x.shape[0], command.shape[0]
        dyn = x[None, :, 16:17].bool()
        pos = x[None, :, :3].expand(b, -1, -1)
        vel = torch.where(control & dyn, command, x[None, :, 3:6])
        return self._rollout(x, gravity, floor, pos, vel, steps, DT)

    def _rollout(self, x, gravity, floor, pos, vel, steps, dt, impulses=None, surface=None,
                 *, angular_state=None):
        b, n = pos.shape[:2]
        dyn = x[None, :, 16:17].bool()
        rot = x[None, :, 6:10].expand(b, -1, -1)
        spin = x[None, :, 10:13].expand(b, -1, -1)
        if angular_state is not None:
            # Batched restarts may differ in orientation and spin as well as pose.
            rot, spin = angular_state.split((4, 3), dim=-1)
        size = x[:, 13:16]
        radius = torch.where(x[:, 23:24].bool(), size[:, :1], size.norm(dim=-1, keepdim=True))/2
        attrs = torch.cat([size.log(), x[:, 16:17], x[:, 17:18].log1p(),
                           x[:, 18:20], x[:, 20:23].log1p(), x[:, 23:]], -1)
        shape = self.body(attrs)
        diagonal = torch.eye(n, device=x.device, dtype=torch.bool)[None, :, :, None]
        g = gravity.expand(b, n, 3)
        history, contacts, ground = [], [], []
        for step in range(steps):
            if impulses is not None:
                # Center-of-mass impulses in N s, applied to the evolving state.
                vel = torch.where(dyn, vel + impulses[:, step] * x[None, :, 17:18], vel)
            # Rebuild interactions after every predicted state transition.
            height = pos[..., 1:2]
            kin = torch.cat([vel/16, rot, spin/20, g/10, height*floor/10,
                             torch.ones_like(height)*floor], -1)
            h = shape + self.motion(kin)
            if surface is not None:
                h = h + self.surface_message(surface, pos, vel, gravity, radius, dt)
            pair = self.edge(sweep(pos, vel, radius, dt))
            pair = F.silu(pair + self.src(h)[:, None] + self.dst(h)[:, :, None])
            pair = pair.masked_fill(diagonal, 0)
            z = self.blocks(h + self.pool(pair.sum(2)/math.sqrt(n)))
            node = self.event_node(z)
            logits = self.event(pair)
            logits = (logits + logits.transpose(1, 2))*.5 + node[:, None] + node[:, :, None]
            contacts.append(logits.masked_fill(diagonal, -1e4))
            # Accumulate the physical state in FP32 even under autocast.
            out = self.update(z).float()
            dp, dv, dr, dw, support = out.split([3, 3, 3, 3, BINS], -1)
            if hasattr(self, "pair_response"):
                # Optional internal impulse. The original residual and gravity
                # still handle the mesh and the rest of the transition.
                ip, iv, ir, iw = self.pair_response(x, pos, vel, spin, logits, dt)
                dp, dv, dr, dw = dp+ip, dv+iv, dr+ir, dw+iw
            ground.append(support if floor or surface is not None else torch.full_like(support, -1e4))
            pos = torch.where(dyn, pos + vel*dt + gravity*(.5*dt**2) + dp, pos)
            vel = torch.where(dyn, vel + gravity*dt + dv, vel)
            rot = torch.where(dyn, advance_rotation(rot, spin+dr, dt), rot)
            spin = torch.where(dyn, spin+dw, spin)
            history.append(torch.cat([pos, vel, rot, spin], -1))
        return torch.stack(history, 1), torch.stack(contacts, 1), torch.stack(ground, 1)

