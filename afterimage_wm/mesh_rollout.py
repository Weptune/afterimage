"""Shared static surface encoding and timed, center-applied impulses.

Physical state only. The caller owns the encoded surface, so it is reusable
across independent action batches and starting poses. Rebuild on a change of
geometry, material, pitch or encoder parameters.
"""
from dataclasses import dataclass, replace
from itertools import product
import math

import torch
from torch import nn
from torch.nn import functional as F

from .rigid_probe import RigidProbe


def pack_plans(plans, bodies, *, actor=0, horizon=144, ticks_per_step=18):
    """Do not round off-grid actions or apply future impulses early."""
    if not plans or not 0 <= actor < bodies or horizon <= 0 or ticks_per_step <= 0 or horizon % ticks_per_step:
        raise ValueError("Bad action dimensions")
    out = torch.zeros(len(plans), horizon // ticks_per_step, bodies, 3)
    for j, plan in enumerate(plans):
        last = -1
        for command in plan:
            if set(command) != {"tick", "impulse"}:
                raise ValueError("Only timed impulses are allowed")
            tick, impulse = command["tick"], command["impulse"]
            if (type(tick) is not int or tick <= last or tick >= horizon or tick % ticks_per_step
                    or len(impulse) != 3 or not all(math.isfinite(v) for v in impulse)):
                raise ValueError("Invalid impulse or time off the integration grid")
            out[j, tick // ticks_per_step, actor] = torch.tensor(impulse)
            last = tick
    return out


def closest(triangles, points):
    """Closest points on nondegenerate triangles, with two-sided normals."""
    a, b, c = triangles.unbind(1)
    n = F.normalize(torch.linalg.cross(b-a, c-a), dim=-1)
    projected = points - ((points-a)*n).sum(-1, keepdim=True)*n
    inside = torch.ones_like(points[:, :1], dtype=torch.bool)
    best = torch.full_like(points[:, :1], torch.inf)
    border = a
    for u, v in ((a,b), (b,c), (c,a)):
        side = v-u
        inside = inside & ((torch.linalg.cross(side, points-u)*n).sum(-1, keepdim=True) >= 0)
        t = ((points-u)*side).sum(-1, keepdim=True) / side.square().sum(-1, keepdim=True).clamp_min(1e-20)
        edge = u + t.clamp(0,1)*side
        d = (points-edge).square().sum(-1, keepdim=True)
        border = torch.where(d < best, edge, border)
        best = torch.minimum(best, d)
    return torch.where(inside, projected, border), n


@dataclass(frozen=True)
class Surface:
    origin: torch.Tensor
    pitch: float
    dims: torch.Tensor
    strides: torch.Tensor
    keys: torch.Tensor
    features: torch.Tensor
    candidates: int
    faces: int

    def translated(self, displacement):
        return replace(self, origin=self.origin + displacement)

    def nbytes(self):
        return sum(t.element_size()*t.numel() for t in vars(self).values() if torch.is_tensor(t))


def reduce_cells(keys, distances, attrs):
    """Deterministic nearest-face reduction within a chunk or across chunks."""
    keys, inverse = torch.unique(keys, sorted=True, return_inverse=True)
    best = distances.new_full(keys.shape, torch.inf)
    best.scatter_reduce_(0, inverse, distances, 'amin')
    ids = torch.arange(len(distances), device=keys.device)
    winners = keys.new_full(keys.shape, len(distances))
    winners.scatter_reduce_(0, inverse, torch.where(distances == best[inverse], ids, len(distances)), 'amin')
    return keys, best, attrs[winners]


# One cell uses the closest candidate face to its center. Retain sub-cell offsets and
# unoriented plane normals. This field is approximate, never a collision oracle.
def rasterize(vertices, indices, pitch, *, chunk=262144, limit=6000000):
    if not math.isfinite(pitch) or pitch <= 0 or vertices.ndim != 2 or vertices.shape[1] != 3:
        raise ValueError("Invalid mesh or cell pitch")
    if (indices.ndim != 2 or indices.shape[1] != 3 or not len(indices)
            or indices.dtype not in (torch.int32, torch.int64) or not vertices.isfinite().all()
            or indices.min() < 0 or indices.max() >= len(vertices)):
        raise ValueError("Invalid triangle indices or vertex coordinates")
    v = vertices.float()
    origin = v.amin(0)
    points = (v-origin)/pitch
    if not points.isfinite().all() or points.amax() >= 1_000_000:
        raise ValueError("World too large at this resolution")
    dims = points.amax(0).floor().long()+1
    strides = torch.stack((dims[1]*dims[2], dims[2], torch.ones_like(dims[0])))
    faces = points[indices.long()]
    n = torch.linalg.cross(faces[:,1]-faces[:,0], faces[:,2]-faces[:,0])
    faces = faces[n.square().sum(-1) > 1e-18]
    if not len(faces):
        raise ValueError("Mesh has no usable triangular surfaces")
    lo = faces.amin(1).floor().long()
    size = faces.amax(1).floor().long()-lo+1
    ends = size.prod(-1).cumsum(0)
    total = int(ends[-1])
    if total > limit:
        raise ValueError(f"{total} face-cell candidates exceed {limit}. Tile the world or increase pitch.")
    keys, features, distances = [], [], []
    for start in range(0, total, chunk):
        ix = torch.arange(start, min(start+chunk, total), device=v.device)
        fi = torch.searchsorted(ends, ix, right=True)
        shape = size[fi]
        local = ix - (ends[fi]-shape.prod(-1))
        yz = shape[:,1]*shape[:,2]
        cell = lo[fi] + torch.stack((local//yz, (local%yz)//shape[:,2], local%shape[:,2]), -1)
        center = cell.float()+.5
        point, normal = closest(faces[fi], center)
        delta = point-center
        d2 = delta.square().sum(-1)
        # Circumscribed sphere covers a whole voxel, including grazing faces.
        keep = d2 <= .75001
        x, y, z = normal.unbind(-1)
        plane = torch.stack((x*x, y*y, z*z, x*y, x*z, y*z), -1)
        k, d, a = reduce_cells((cell[keep]*strides).sum(-1), d2[keep],
                               torch.cat((delta, plane), -1)[keep])
        features.append(a)
        distances.append(d)
        keys.append(k)

    if len(keys) == 1:
        ids, attrs = keys[0], features[0]
    else:
        ids, _, attrs = reduce_cells(torch.cat(keys), torch.cat(distances), torch.cat(features))
    if not len(ids):
        raise ValueError("No surface samples")
    return origin, dims, strides, ids, attrs, total, len(faces)


class MeshRollout(RigidProbe):
    """Shared geometry, dense moving-body graph, ballistic residual decoder."""
    def __init__(self, width=96, depth=2, channels=16, dt=.15):
        super().__init__(width, depth)
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("Invalid integration interval")
        self.dt = dt
        self.encoder = nn.Sequential(nn.Linear(11, 48), nn.SiLU(), nn.Linear(48, channels))
        self.readout = nn.Linear(3*7*channels, width, bias=False)
        self.register_buffer("corners", torch.tensor(list(product((0,1), repeat=3))))
        self.register_buffer("probes", torch.cat((torch.zeros(1,3), torch.eye(3), -torch.eye(3))))
        self.register_buffer("times", torch.tensor([0., dt/2, dt]).view(1,1,3,1))

    def encode(self, vertices, indices, position, friction, bounce, pitch=.125):
        if not (0 <= friction <= 1 and 0 <= bounce <= 1):
            raise ValueError("Invalid collider material")
        origin, dims, strides, keys, attrs, total, faces = rasterize(vertices, indices, pitch)
        offset = torch.as_tensor(position, device=vertices.device, dtype=torch.float32)
        if offset.shape != (3,) or not offset.isfinite().all():
            raise ValueError("Invalid translation")
        materials = attrs.new_tensor((friction,bounce)).expand(len(keys),2)
        codes = self.encoder(torch.cat((attrs, materials), -1))
        # The last row is the empty-space value for all out-of-range queries.
        return Surface(origin+offset, pitch, dims, strides,
                       torch.cat((keys, keys.new_tensor([2**62]))),
                       F.pad(codes, (0,0,0,1)), total, faces)

    def sample(self, field, points):
        coords = (points-field.origin)/field.pitch-.5
        base = coords.floor()
        frac = (coords-base).unsqueeze(-2)
        grid = base.long().unsqueeze(-2)+self.corners
        valid = ((grid>=0) & (grid<field.dims)).all(-1)
        keys = (grid*field.strides).sum(-1)
        keys = torch.where(valid, keys, -1)
        rows = torch.searchsorted(field.keys, keys)
        rows = torch.where(field.keys[rows]==keys, rows, len(field.keys)-1)
        # Explicit trilinear product avoids a device-to-host zero check in
        # PyTorch's ProdBackward, which would break CUDA graph training.
        wx, wy, wz = torch.where(self.corners.bool(), frac, 1-frac).unbind(-1)
        weights = wx*wy*wz
        return (field.features[rows]*weights.unsqueeze(-1)).sum(-2)

    def surface_message(self, surface, pos, vel, gravity, radius, dt):
        # Probe the start, midpoint and end of the post-command ballistic arc.
        # No actual future simulator states are used.
        t = self.times
        center = pos.unsqueeze(-2)+vel.unsqueeze(-2)*t+gravity*(.5*t.square())
        probes = center.unsqueeze(-2)+radius.view(1,-1,1,1,1)*self.probes
        return self.readout(self.sample(surface, probes).flatten(2))

    def forward(self, x, gravity, floor, impulses, surface):
        # impulses: [alternative, step, body, xyz]. Time never mixes across alternatives.
        if (impulses.ndim != 4 or impulses.shape[2:] != (len(x),3)
                or impulses.size(1) == 0 or impulses.size(0) == 0):
            raise ValueError("Invalid impulse sequence")
        pos = x[None,:,:3].expand(len(impulses),-1,-1)
        vel = x[None,:,3:6].expand_as(pos)
        return self._rollout(x, gravity, floor, pos, vel, impulses.size(1), self.dt, impulses, surface)

