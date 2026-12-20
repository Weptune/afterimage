"""A clip-conditioned dynamics program and a parallel proposal head.

No optimizer, parameter updates or trained weights. The deployment heads start at
zero correction. Nonzero random outputs are for wiring tests only.
"""
from dataclasses import dataclass
import torch
from torch import nn


def mlp(d, hidden, out):
    return nn.Sequential(nn.Linear(d,hidden), nn.SiLU(), nn.Linear(hidden,out))


@dataclass
class Program:
    gravity: torch.Tensor
    properties: torch.Tensor
    bias: torch.Tensor
    left: torch.Tensor
    right: torch.Tensor
    code: torch.Tensor

    def export(self):
        rows = torch.cat((self.properties,self.bias,self.left.flatten(1),self.right.flatten(1)),1)
        rules = []
        for row in rows.detach().cpu().tolist():
            rules.append(dict(mass=row[0],friction=row[1],bounce=row[2],bias=row[3:9],
                              left=[row[i:i+14] for i in range(9,233,14)],
                              right=[row[i:i+16] for i in range(233,329,16)]))
        return dict(gravity=self.gravity.item(),rules=rules)


def field(prog,start,p,v,w):
    """Batched state-dependent accelerations (m/s²) and torques (N·m)."""
    speed = torch.linalg.vector_norm(v,dim=-1,keepdim=True)
    x = torch.cat([torch.ones_like(speed),p/4,(p-start)/4,v/6,w/20,speed/6],-1)
    h = torch.einsum('bni,nhi->bnh',x,prog.left).tanh()
    z = torch.einsum('bnh,noh->bno',h,prog.right).float()+prog.bias
    return z[...,:3].clamp(-32,32),z[...,3:].clamp(-10,10)


def ballistic_prior(scene, error, u, dt):
    """Two-sample, no-fit baseline for a center impulse followed by free flight.
    Compare observed and nominal trajectories, never read query outcomes.
    """
    a = (error[1]-2*error[0])/(dt*dt)
    dv = (error[0]-.5*dt*(dt+1/120)*a)/dt
    impulse = u[0]
    mag = impulse.square().sum(-1)
    gain = (dv*impulse).sum(-1)/mag.clamp_min(1e-6)
    mass = scene.properties[:,0]
    ratio = 1+gain*mass
    valid = ((mag>1e-6)&(u[1].abs().sum(-1)==0)&(a.abs().amax(-1)<16)&
             (ratio>.4)&(ratio<2.5)&((dv-impulse*gain[:,None]).norm(dim=-1)<.3))
    a = torch.where(valid[:,None],a,0.)
    return torch.where(valid,ratio,1.),a


class WorldModelV2(nn.Module):
    def __init__(self,width=128,*,probe=False):
        super().__init__()
        d = width
        self.node = mlp(28,d,d)
        self.triangle = mlp(9,64,32)
        self.surface = mlp(32,d,d)
        self.relation = mlp(16+3+2*d,d,d)
        self.norm = nn.LayerNorm(d)
        self.clip = mlp(19,d,d)
        self.temporal = nn.TransformerEncoder(nn.TransformerEncoderLayer(
            d,4,2*d,dropout=0,batch_first=True,norm_first=True,activation='gelu'),
            num_layers=2,enable_nested_tensor=False)
        # Break the identical initialization of PyTorch's cloned blocks.
        for module in self.temporal.layers[1].modules():
            if isinstance(module,nn.Linear):
                module.reset_parameters()
        self.mix = mlp(3*d,2*d,d)
        self.global_head = nn.Linear(d,1)
        self.body_head = mlp(d,2*d,3+6+16*14+6*16)
        # Proposal-only latent contact messages. The exact solver owns rotation,
        # torque, joint enforcement and collision certification.
        self.draft_node = mlp(d+12+32,d,64)
        self.draft_edge = mlp(16+6+128,64,32)
        self.draft_delta = mlp(96,128,6)
        if not probe:
            for head in (self.global_head,self.body_head[-1],self.draft_delta[-1]):
                nn.init.zeros_(head.weight)
                nn.init.zeros_(head.bias)
            # Keep one factor live so the factored nonlinear field has a
            # nonzero learning signal at initialization.
            nn.init.normal_(self.body_head[-1].weight[9:233],std=.03)

    def prepare(self,s):
        """One scene, shared by every demonstration and query plan."""
        h = self.node(s.nodes)
        n = len(h)
        centers = s.nodes[:,6:9]
        edge = torch.cat([s.edges,centers[:,None]-centers[None],
                          h[:,None].expand(n,n,-1),h[None].expand(n,n,-1)],-1)
        messages = self.relation(edge)
        tokens = self.triangle(s.surface)
        h = self.norm(h+messages.mean(1)+self.surface(tokens.mean(0)))
        return h.index_select(0,s.moving),tokens

    def condition(self,s,prepared,observed,reference,u,fps=12,prior=True):
        """Observe T×N×3 linked positions. Compile a program once, without
        receiving query actions, goals, split labels or a hidden law code.
        """
        h,_ = prepared
        if observed.ndim!=3 or observed.shape[1:]!=s.start.shape or len(observed)<2 or not (
                observed.shape==reference.shape==u.shape):
            raise ValueError('Expected aligned T by N by 3 observations and commands')
        dt = 1/fps
        err = observed-reference
        speed = torch.diff(observed,dim=0,prepend=s.start[None])/dt
        innovation = torch.diff(err,dim=0,prepend=torch.zeros_like(err[:1]))/dt
        times = torch.arange(1,len(err)+1,device=h.device)[:,None,None]*dt
        features = torch.cat([observed/4,(observed-s.start)/4,err,speed/6,innovation/6,u/5,
                              times.expand(*err.shape[:2],1)],-1)
        temporal = self.temporal(self.clip(features).transpose(0,1)+h[:,None]).mean(1)
        code = self.mix(torch.cat([h,temporal,temporal.mean(0,keepdim=True).expand_as(h)],-1))
        raw = self.body_head(code).float()
        g = s.gravity+12*self.global_head(code.mean(0)).float().squeeze(-1).tanh()
        ratio,acc = ballistic_prior(s,err,u,dt) if prior else (1.,torch.zeros_like(s.start))
        mass = s.properties[:,:1]*raw[:,:1].clamp(-1.6,1.6).exp()
        if prior:
            mass = mass/ratio[:,None]
        material = (s.properties[:,1:]+raw[:,1:3].tanh()).clamp(0,1)
        bias = raw[:,3:9].tanh()*10+torch.cat([acc,torch.zeros_like(acc)],-1)
        left = raw[:,9:233].reshape(-1,16,14).tanh()
        right = raw[:,233:].reshape(-1,6,16).tanh()*2
        return Program(g,torch.cat([mass,material],1),bias,left,right,code)

    def propose(self,s,prepared,prog,commands,fps=12):
        """Differentiable center-trajectory draft. Never use as a certificate."""
        _,tokens = prepared
        batch,steps,n,_ = commands.shape
        dt = 1/fps
        p,v,w = [x.unsqueeze(0).expand(batch,n,3) for x in (s.start,s.velocity,s.spin)]
        edges = s.edges.index_select(0,s.moving).index_select(1,s.moving)
        rel = edges.expand(batch,n,n,16)
        code = prog.code.expand(batch,n,-1)
        gravity = torch.stack([prog.gravity*0,-prog.gravity,prog.gravity*0])
        centers = s.surface[:,:3]
        # Compress large static scenes once. For each moving center use a soft
        # geometric query, shared across all branches. No B × triangles × N × D cache.
        history = []
        for t in range(steps):
            u = commands[:,t]
            v = v+u/prog.properties[:,0:1]
            acc,torque = field(prog,s.start,p,v,w)
            weights = ((p.reshape(-1,3)*2)@centers.T-centers.square().sum(1)).softmax(-1)
            near = (weights@tokens).reshape(batch,n,-1)
            nodes = self.draft_node(torch.cat([code,p/4,v/6,w/20,u/5,near],-1))
            pv = torch.cat([p,v],-1)
            pair = torch.cat([rel,pv[:,:,None]-pv[:,None],
                              nodes[:,:,None].expand(-1,-1,n,-1),nodes[:,None].expand(-1,n,-1,-1)],-1)
            message = self.draft_edge(pair).mean(2)
            dv,dw = self.draft_delta(torch.cat([nodes,message],-1)).float().chunk(2,-1)
            # First-order spin proxy only. The verifier uses the full inertia tensor.
            inertia = prog.properties[:,:1]*s.nodes.index_select(0,s.moving)[:,9:12].square().sum(-1,keepdim=True)/18
            w = w+dw+dt*torque/inertia.clamp_min(1e-4)
            p = p+dt*(v+.5*dt*(gravity+acc))
            v = v+dt*(gravity+acc)+dv
            history.append(p)
        return torch.stack(history,1)
