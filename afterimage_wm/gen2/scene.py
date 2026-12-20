"""Forward-only public observations. No benchmark split, law or target labels."""
from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class Graph:
    nodes: torch.Tensor
    edges: torch.Tensor
    surface: torch.Tensor
    moving: torch.Tensor
    properties: torch.Tensor
    start: torch.Tensor
    velocity: torch.Tensor
    spin: torch.Tensor
    gravity: torch.Tensor


def mesh_tokens(world, budget=512):
    """Bound neural memory by sampling triangle centers by area. The exact
    solver always receives every triangle. Test meshes have zero rotation.
    """
    patches = []
    for b in world['bodies']:
        if not b.get('asset'):
            continue
        if any(b['rot']):
            raise ValueError('Bake mesh rotation into vertices first')
        a = world['meshes'][b['asset']]
        v = np.asarray(a['vertices']).reshape(-1, 3)*np.divide(b['size'], a['size']) + b['pos']
        tri = v[np.asarray(a['indices']).reshape(-1, 3)]
        n = np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0])
        area = np.linalg.norm(n, axis=1, keepdims=True)
        props = np.broadcast_to([b['friction'], b['bounce']], (len(n), 2))
        patches.append(np.hstack([tri.mean(1), n/np.maximum(area, 1e-12), area/2, props])[area[:, 0]>1e-10])
    p = np.vstack(patches)
    if not len(p):
        raise ValueError('Empty surface')
    if len(p) > budget:
        cdf = np.cumsum(p[:, 6])
        p = p[np.searchsorted(cdf, (np.arange(budget)+.5)*cdf[-1]/budget)]
    return p


def encode_world(world, device):
    if 'systems' not in world or world.get('floor') or 'meshes' not in world:
        raise ValueError('Expected a rigid diverse-v1 world with explicit geometry')
    sys = world['systems']
    bodies = world['bodies']
    ids = {('ground' if o.get('asset') else str(i)):i for i, o in enumerate(bodies)}
    moving = [i for i, b in enumerate(bodies) if b['dynamic']]
    nodes = []
    kinds = ['Ball','Box','Cylinder','Mesh','Field']
    for b in bodies:
        kind = kinds.index(b['kind'])
        rot = np.radians(b['rot'])
        nodes.append([*np.eye(5)[kind], b['dynamic'], *b['pos'], *b['size'], *np.sin(rot), *np.cos(rot),
                      *b['vel'], *b['spin'], np.log(b['mass']), b['friction'], b['bounce'], world['gravity']/10])
    for f in sys['fields']:
        if f['type'] != 'acceleration':
            raise ValueError('Unsupported field')
        nodes.append([*np.eye(5)[4], f['enabled'], *f['center'], *f['size'], *([0]*6),
                      *f['acceleration'], *([0]*6), world['gravity']/10])
    # Rows receive, columns send. Keep both joint endpoints in local meters.
    e = np.zeros((len(nodes), len(nodes), 16))
    for j in sys['joints']:
        a, b = ids[j['a']], ids[j['b']]
        for i,k,x,y in [(a,b,'anchorA','anchorB'),(b,a,'anchorB','anchorA')]:
            if e[i,k,:2].any() or j['type'] not in ('hinge','spherical'):
                raise ValueError('Unsupported joint configuration')
            e[i,k,:11] = [j['type']=='hinge',j['type']=='spherical',*j[x],*j[y],*j.get('axis',[0]*3)]
    for c in sys['agents']:
        if c['type'] != 'follow':
            raise ValueError('Unsupported controller')
        e[ids[c['body']], ids[c['target']], 11:] = [1,*np.eye(3)[c['axis']],c['limit']/10]
    tensor = lambda a: torch.as_tensor(np.asarray(a),device=device,dtype=torch.float32)
    b = [bodies[i] for i in moving]
    return Graph(tensor(nodes),tensor(e),tensor(mesh_tokens(world)),torch.tensor(moving,device=device),
                 tensor([[o['mass'],o['friction'],o['bounce']] for o in b]),
                 tensor([o['pos'] for o in b]),tensor([o['vel'] for o in b]),tensor([o['spin'] for o in b]),
                 tensor(world['gravity']))


def impulses(plans, graph, frames=18, fps=12):
    if fps < 1 or 120 % fps:
        raise ValueError('Inexact observation clock')
    u = np.zeros((len(plans),frames,len(graph.moving),3), dtype=np.float32)
    for i, plan in enumerate(plans):
        for cmd in plan:
            if ('tick' in cmd) == ('frame' in cmd):
                raise ValueError('One timestamp per action')
            step = 120//fps
            tick = cmd['tick'] if 'tick' in cmd else cmd['frame']*step
            body = cmd.get('body',0)
            vec = np.asarray(cmd['impulse'])
            if (not isinstance(tick,int) or tick%step or not 0<=tick<frames*step or
                    not 0<=body<len(graph.moving) or vec.shape!=(3,) or not np.isfinite(vec).all()):
                raise ValueError('Action off the draft time grid or malformed')
            u[i,tick//step,body] += vec
    return torch.as_tensor(u, device=graph.start.device)
