"""Mesh-conditioned N-sphere rollouts with a chronological impulse decoder.

The 2-body path remains the frozen ResponseRollout. Additional bodies use the
same node/edge networks and weights, with a bounded sequence of contact updates
inside each 150 ms transition. No planner goals or reference traces enter here.
"""
from copy import copy
import torch
from torch.nn import functional as F

from .collision_response import ResponseRollout
from .mesh_session import _capture_stream
from .scene_session import SceneLookup


class MultiBodyRollout(ResponseRollout):
    def forward(self,x,gravity,floor,impulses,surface):
        validate((x,gravity,floor))
        return super().forward(x,gravity,floor,impulses,surface)

    def pair_response(self, x, pos, vel, spin, logits, dt):
        n = len(x)
        if n == 2:
            return super().pair_response(x,pos,vel,spin,logits,dt)
        # Directed edges i -> j. Calculate both signs of each physical impulse
        # from the same symmetric event confidence and pair material.
        r = x[:,13]*.5
        inv = x[:,17]
        inertia = x[:,20].clamp_min(1.e-8).reciprocal()
        radii = r[:,None]+r
        mass = inv[:,None]+inv
        angular = r.square()*inertia
        tangent_mass = mass+angular[:,None]+angular
        mu = (x[:,None,18]+x[:,18])*.5
        bounce = (x[:,None,19]+x[:,19])*.5
        confidence = logits.float().amax(-1).sigmoid()
        # A low score reduces restitution but cannot switch off an impending
        # impact. Earlier impacts can create new contacts within this step.
        restitution = bounce*confidence
        time_left = pos.new_full((len(pos),1,1),dt)
        dp,dv,dr,dw = (torch.zeros_like(pos) for _ in range(4))
        # Fixed upper bound so the same step can be captured on CUDA.
        for _ in range(min(8,n)):
            delta = pos[:,None]-pos[:,:,None]
            rel = vel[:,None]-vel[:,:,None]
            a = rel.square().sum(-1)
            b = (rel*delta).sum(-1)
            c = delta.square().sum(-1)-radii.square()
            disc = b.square()-a*c
            entry = ((-b-disc.clamp_min(1.e-16).sqrt())/a.clamp_min(1.e-10)).clamp_min(0)
            valid = (b < -1.e-7)&(disc>=0)&(entry<=time_left)
            times = torch.where(valid,entry,dt+1.)
            earliest = times.amin((1,2),keepdim=True)
            move = torch.minimum(earliest,time_left)
            pos = pos+vel*move
            time_left = time_left-move
            active = valid & (times <= earliest+1.e-7)
            normal = F.normalize(delta+rel*move.unsqueeze(-1),dim=-1,eps=1.e-6)
            vn = (rel*normal).sum(-1)
            arm = spin*r[:,None]
            slip = rel-torch.linalg.cross(arm[:,None]+arm[:,:,None],normal)
            tangent = slip-vn.unsqueeze(-1)*normal
            # Share the impulse budget for simultaneous contacts on one body.
            degree = active.float().sum(-1).clamp_min(1)
            divisor = torch.maximum(degree[:,None],degree[:,:,None])
            jn = active*(1+restitution)*(-vn).relu()/(mass*divisor)
            limit = mu*jn/tangent.norm(dim=-1).clamp_min(1.e-7)
            jt = torch.minimum(1/(tangent_mass*divisor),limit)
            impulse = jn.unsqueeze(-1)*normal-jt.unsqueeze(-1)*tangent
            kick = -impulse.sum(2)*inv[:,None]
            torque = -torch.linalg.cross(normal,impulse).sum(2)*(r*inertia)[:,None]
            vel,spin = vel+kick,spin+torque
            dv,dw = dv+kick,dw+torque
            dp,dr = dp+kick*time_left,dr+torque*(time_left/dt)
        return dp,dv,dr,dw


def validate(state):
    x,g,floor = state
    if (x.ndim!=2 or x.shape[1]!=28 or not 2<=len(x)<=8 or x.dtype!=torch.float32
            or g.shape!=(3,) or g.dtype!=torch.float32 or floor not in (0,1)
            or not x.isfinite().all() or not g.isfinite().all()
            or not (x[:,23]==1).all() or not (x[:,16]==1).all()
            or not (x[:,17]>0).all() or not (x[:,20:23]>0).all()
            or not (x[:,13]>0).all() or not (x[:,13:16]==x[:,13:14]).all()):
        raise ValueError("Expected two to eight dynamic spheres with finite states")
    return state


class MultiSession:
    """One replaceable surface and one lazily captured transition per body count."""
    @torch.inference_mode()
    def __init__(self, model, mesh, *, batch=64, pitch=.125, capacity=(96,96,96)):
        if model.training or any(p.requires_grad for p in model.parameters()) or batch<1:
            raise ValueError("Expected a frozen model and positive batch size")
        self.device = next(model.parameters()).device
        self.model = copy(model)
        self.batch = batch
        self.steps = {}
        with torch.cuda.device(self.device):
            self.lookup = SceneLookup(self.device,capacity,pitch)
            self.model.sample = self.lookup
            self.replace_scene(mesh)

    @torch.inference_mode()
    def replace_scene(self,mesh):
        self.ready = False
        v,i,*props = mesh
        with torch.cuda.device(self.device), torch.autocast("cuda",dtype=torch.float16):
            field = self.model.encode(v.to(self.device),i.to(self.device),*props,pitch=self.lookup.surface.pitch)
            self.lookup.install(field)
            torch.cuda.current_stream().synchronize()
        self.ready = True

    @torch.inference_mode()
    def prepare(self,public):
        if not self.ready:
            raise RuntimeError("No valid scene")
        x,g,floor = validate(public)
        key = (len(x),floor)
        if key in self.steps:
            return
        with torch.cuda.device(self.device):
            x,g = x.to(self.device,copy=True),g.to(self.device,copy=True)
            state = x[:,:13].expand(self.batch,-1,-1).contiguous()
            action = x.new_zeros((self.batch,1,len(x),3))
            def step():
                path = self.model._rollout(x,g,floor,state[:,:,:3].contiguous(),
                    state[:,:,3:6].contiguous(),1,self.model.dt,action,self.lookup.surface,
                    angular_state=state[:,:,6:].contiguous())
                return path[0][:,0]
            stream = _capture_stream(self.device)
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream),torch.autocast("cuda",dtype=torch.float16):
                for _ in range(2):
                    step()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph,stream=stream):
                    output = step()
                stream.synchronize()
            self.steps[key] = x,g,state,action,graph,output

    @torch.inference_mode()
    def predict(self, public, commands):
        self.prepare(public)
        x,g,floor = public
        if (commands.ndim!=4 or commands.shape[2:]!=(len(x),3) or not len(commands)
                or not commands.size(1) or commands.dtype!=torch.float32):
            raise ValueError("Bad command tensor")
        sx,sg,state,action,graph,output = self.steps[(len(x),floor)]
        sx.copy_(x)
        sg.copy_(g)
        final = sx.new_empty((len(commands),len(x),13))
        for j,chunk in enumerate(commands.to(self.device).split(self.batch)):
            state.copy_(sx[:,:13])
            for t in range(chunk.size(1)):
                action[:len(chunk)].copy_(chunk[:,t:t+1])
                graph.replay()
                state.copy_(output)
            final[j*self.batch:j*self.batch+len(chunk)].copy_(output[:len(chunk)])
        return final.cpu()

