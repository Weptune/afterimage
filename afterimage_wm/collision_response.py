"""Explicit two-sphere response for the 5M Delivery ablation.

The four existing event logits control the onset time and effective impulse.
No solver query, goal or reference contact is provided to the forward pass.
"""
import torch
from torch.nn import functional as F

from .mesh_rollout import MeshRollout


class ResponseRollout(MeshRollout):
    """Two dynamic homogeneous spheres. The experiment uses no other body types."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.register_buffer("bin_centers", (torch.arange(4)+.5)/4, persistent=False)
        self.register_buffer("signs", torch.tensor([-1.,1.]).view(1,2,1), persistent=False)

    def pair_response(self, x, pos, vel, spin, logits, dt):
        if x.shape[0] != 2:
            raise ValueError("Response ablation requires a pair of spheres")
        # Use FP32 for contact arithmetic under both training and evaluation AMP.
        score = logits[:,0,1].float()
        confidence = score.amax(-1,keepdim=True).sigmoid()
        event_time = (score.softmax(-1)*self.bin_centers).sum(-1,keepdim=True)*dt
        r = x[:,13:14]*.5
        inv_mass = x[:,16:17]*x[:,17:18]
        inv_inertia = x[:,16:17]/x[:,20:21].clamp_min(1.e-8)
        delta = pos[:,1]-pos[:,0]
        rel = vel[:,1]-vel[:,0]
        # Swept center path provides an onset prior and a normal. A smooth
        # distance gate admits small state errors around grazing contacts.
        speed2 = rel.square().sum(-1,keepdim=True).clamp_min(1.e-6)
        closest = -(rel*delta).sum(-1,keepdim=True)/speed2
        miss = (delta+rel*closest).square().sum(-1,keepdim=True)
        entry = (closest-((r.sum().square()-miss).clamp_min(1.e-6)/speed2).sqrt()).clamp(0,dt)
        time = .75*entry+.25*event_time
        normal = F.normalize(delta+time*rel,dim=-1,eps=1.e-4)
        gap = (delta+closest.clamp(0,dt)*rel).norm(dim=-1,keepdim=True)-r.sum()
        gate = confidence*((.08-gap)/.04).sigmoid()
        # Relative contact point speed includes both lever arms. Normals follow
        # the center line from body 0 to body 1. J acts on body 1.
        slip = rel-torch.linalg.cross((r*spin).sum(1),normal)
        speed_n = (rel*normal).sum(-1,keepdim=True)
        tangential = slip-speed_n*normal
        normal_mass = inv_mass.sum().clamp_min(1.e-6)
        tangent_mass = normal_mass+(r.square()*inv_inertia).sum()
        jn = gate*(1+x[:,19].mean())*(-speed_n).relu()/normal_mass
        # Bound the tangential impulse by Coulomb friction, including the
        # confidence factor on both limits.
        scale = torch.minimum(gate/tangent_mass, x[:,18].mean()*jn/tangential.norm(
            dim=-1,keepdim=True).clamp_min(1.e-6))
        impulse = jn*normal-scale*tangential
        dv = self.signs*impulse[:,None]*inv_mass
        dw = -r*inv_inertia*torch.linalg.cross(normal,impulse)[:,None]
        remaining = (dt-time)[:,None]
        return dv*remaining, dv, dw*(remaining/dt), dw

