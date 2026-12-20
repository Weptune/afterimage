"""Public adapter for sandbox/pilot/unfamiliar/mesh-inputs.mjs."""
from pathlib import Path
import json

import numpy as np
import torch

from .mesh_rollout import pack_plans
from .rigid_probe import read_public

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "sandbox/test-output/unfamiliar/mesh-inputs"
OUTPUT = ROOT / "docs/evidence/afterimage-mesh-rollout"


def schedules(bodies=2, step=18):
    meta = json.loads((INPUT / "actions.json").read_text())
    if set(meta) != {"hz", "horizon", "body", "plans"} or meta["hz"] != 120 or meta["horizon"] != 144:
        raise ValueError("Expected the Delivery v2 action contract")
    return pack_plans(meta["plans"], bodies, actor=meta["body"], horizon=meta["horizon"], ticks_per_step=step)


def scene(name, start=0):
    meta = json.loads((INPUT / (name+".json")).read_text())
    if set(meta) != {"position", "friction", "bounce", "states"}:
        raise ValueError("Unexpected scene metadata")
    v = torch.from_numpy(np.fromfile(INPUT / (name+".vertices"), dtype="<f4").reshape(-1,3))
    i = torch.from_numpy(np.fromfile(INPUT / (name+".indices"), dtype="<i4").reshape(-1,3))
    return read_public(meta["states"][start]), (v, i, meta["position"], meta["friction"], meta["bounce"])


def variant(mesh, copies=1, subdivisions=0):
    """Controlled geometry stress tests. Copies retain the original scene at the origin."""
    v, i, *props = mesh
    if subdivisions:
        tri = v[i]
        for _ in range(subdivisions):
            a, b, c = tri.unbind(1)
            ab, bc, ac = (a+b)/2, (b+c)/2, (a+c)/2
            tri = torch.cat([torch.stack(t, 1) for t in
                             ((a, ab, ac), (ab, b, bc), (ac, bc, c), (ab, bc, ac))])
        v = tri.reshape(-1,3)
        i = torch.arange(len(v),dtype=torch.int32).reshape(-1,3)
    if copies > 1:
        i = torch.cat([i+j*len(v) for j in range(copies**2)])
        v = torch.cat([v+v.new_tensor([12*x,0,12*z]) for x in range(copies) for z in range(copies)])
    return (v, i, *props)

