"""Opt-in frozen event network with a continuous triangle contact integrator.

Session buffers have fixed addresses for one-step CUDA graphs. Geometry and
material can be replaced between queries. No solver states enter prediction.
"""
import ctypes as ct
import math
from types import MethodType
import numpy as np
import torch
import torch.nn.functional as F

from .fast_surface import kernel, check, P, I
from .multibody import MultiSession, validate
from .rigid_probe import sweep


def tree_data(mesh):
    v,i,offset,friction,bounce = mesh
    if (v.ndim!=2 or v.shape[1]!=3 or i.ndim!=2 or i.shape[1]!=3 or not len(i)
            or i.dtype not in (torch.int32,torch.int64) or not 0<=friction<=1 or not 0<=bounce<=1):
        raise ValueError("Expected a nonempty triangle mesh and bounded material")
    vertices = v.detach().cpu().numpy().astype(np.float32,copy=False)
    index = i.cpu().numpy()
    translation = np.asarray(offset,dtype=np.float32)
    if (translation.shape!=(3,) or not np.isfinite(translation).all() or
            not np.isfinite(vertices).all() or index.min()<0 or index.max()>=len(vertices)):
        raise ValueError("Bad mesh coordinates or triangle indices")
    # Only referenced vertices participate, including in the sort domain.
    tri = vertices[index]+translation
    normal = np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    length = np.linalg.norm(normal,axis=1)
    valid = length>1.e-10
    tri,normal = tri[valid],normal[valid]/length[valid,None]
    if not len(tri):
        raise ValueError("Degenerate mesh")
    center = tri.mean(1)
    xyz = ((center-center.min(0))*(1023/np.maximum(np.ptp(center,axis=0),1.e-7))).astype(np.uint32)
    def spread(x):
        x = x&1023
        x = (x|x<<16)&0x030000ff
        x = (x|x<<8)&0x0300f00f
        x = (x|x<<4)&0x030c30c3
        return (x|x<<2)&0x09249249
    key = spread(xyz[:,0])|(spread(xyz[:,1])<<1)|(spread(xyz[:,2])<<2)
    order = np.argsort(key,kind="stable")
    packed = np.concatenate((tri.reshape(-1,9),normal),1)[order]
    leaves = 1<<(((len(tri)+3)//4-1).bit_length())
    tree = np.empty((leaves*2,6),dtype=np.float32)
    tree[:,:3],tree[:,3:] = np.inf,-np.inf
    first = np.arange(0,len(tri),4)
    points = packed[:,:9].reshape(-1,3,3)
    tree[leaves:leaves+len(first),:3] = np.minimum.reduceat(points.min(1),first)
    tree[leaves:leaves+len(first),3:] = np.maximum.reduceat(points.max(1),first)
    m = leaves
    while m>1:
        tree[m//2:m,:3] = np.minimum(tree[m:2*m:2,:3],tree[m+1:2*m:2,:3])
        tree[m//2:m,3:] = np.maximum(tree[m:2*m:2,3:],tree[m+1:2*m:2,3:])
        m//=2
    return tree,packed


class TriangleContact:
    def __init__(self,device,capacity=131072):
        self.device = device
        self.driver,self.module,self.fn = kernel(device,"triangle_contact.cu","contacts")
        nodes = 2<<(((capacity+3)//4-1).bit_length())
        self.tree = torch.empty((nodes,6),device=device,dtype=torch.float32)
        self.tri = torch.empty((capacity,12),device=device,dtype=torch.float32)
        self.sizes = torch.empty(2,device=device,dtype=torch.int32)
        self.material = torch.empty(2,device=device,dtype=torch.float32)
        self.ready = False

    def install(self,mesh):
        self.ready = False
        tree,tri = tree_data(mesh)
        if len(tri)>len(self.tri):
            raise ValueError("Increase triangle capacity for this scene")
        self.tree[:len(tree)].copy_(torch.from_numpy(tree))
        self.tri[:len(tri)].copy_(torch.from_numpy(tri))
        self.sizes.copy_(torch.tensor([len(tree)//2,len(tri)],dtype=torch.int32))
        self.material.copy_(torch.tensor(mesh[-2:],dtype=torch.float32))
        self.ready = True

    def step(self,x,g,state,action,confidence=None,*,record=False,ticks=18):
        batch,n = state.shape[:2]
        shape = (batch,n,3) if ticks<=18 else ((ticks+17)//18,batch,n,3)
        if (not self.ready or not torch.is_inference_mode_enabled() or not 2<=n<=8
                or state.shape!=(batch,n,13) or action.shape!=shape or not batch
                or g.shape!=(3,) or x.shape!=(n,28) or not isinstance(ticks,int) or not 1<=ticks<=144
                or (ticks>18 and confidence is not None)
                or (confidence is not None and confidence.shape!=(batch,n,n))):
            raise ValueError("Expected an installed mesh and a batch of 2–8 sphere states")
        out = torch.empty_like(state,memory_format=torch.contiguous_format)
        events = state.new_zeros(batch,n,n,ticks,5) if record else None
        buffers = (x,g,state,action,confidence,self.tree,self.tri,self.sizes,self.material,out,events)
        if any(t is not None and (t.device!=self.tri.device or not t.is_contiguous()
               or (t is not self.sizes and t.dtype!=torch.float32)) for t in buffers):
            raise ValueError("Expected contiguous FP32 CUDA data on the session device")
        args = [P(t.data_ptr() if t is not None else 0) for t in buffers]+[I(n),I(batch),I(ticks)]
        params = (P*len(args))(*(ct.addressof(a) for a in args))
        stream = P(torch.cuda.current_stream(self.device).cuda_stream)
        check(self.driver.cuLaunchKernel(self.fn,(batch+3)//4,1,1,32,1,1,0,stream,params,None))
        return out,events


def frozen_logits(model,x,g,pos,vel,rot,spin,surface):
    # Same weights, features and pooling as RigidProbe._rollout with floor=0.
    n = len(x)
    size = x[:,13:16]
    radius = size[:,:1]/2
    attrs = torch.cat([size.log(),x[:,16:17],x[:,17:18].log1p(),
                       x[:,18:20],x[:,20:23].log1p(),x[:,23:]],-1)
    kin = torch.cat([vel/16,rot,spin/20,g.expand_as(vel)/10,torch.zeros_like(pos[:,:,:2])],-1)
    h = model.body(attrs)+model.motion(kin)
    h = h+model.surface_message(surface,pos,vel,g,radius,model.dt)
    pair = model.edge(sweep(pos,vel,radius,model.dt))
    pair = F.silu(pair+model.src(h)[:,None]+model.dst(h)[:,:,None])
    diagonal = torch.eye(n,device=x.device,dtype=torch.bool)[None,:,:,None]
    pair = pair.masked_fill(diagonal,0)
    z = model.blocks(h+model.pool(pair.sum(2)/math.sqrt(n)))
    node = model.event_node(z)
    logits = model.event(pair)
    logits = (logits+logits.transpose(1,2))*.5+node[:,None]+node[:,:,None]
    return logits.masked_fill(diagonal,-1.e4)


def _contact_step(model,x,gravity,floor,pos,vel,steps,dt,impulses,surface,*,angular_state):
    if floor or steps!=1 or dt!=.15:
        raise ValueError("Contact session requires a mesh without an implicit plane, 150 ms steps")
    state = torch.cat((pos,vel,angular_state),-1)
    out,_,_ = model.contact_session.transition(x,gravity,state,impulses[:,0].contiguous())
    return out[:,None],None,None


class ContactSession(MultiSession):
    """Frozen event confidence or the matching material-only control."""
    def __init__(self,model,mesh,*,learned=True,batch=128,capacity=(96,96,96),triangles=131072):
        self.learned = learned
        self.contact = TriangleContact(next(model.parameters()).device,triangles)
        super().__init__(model,mesh,batch=batch,capacity=capacity)
        self.model.contact_session = self
        self.model._rollout = MethodType(_contact_step,self.model)

    @torch.inference_mode()
    def replace_scene(self,mesh):
        self.ready = False
        self.contact.install(mesh)
        if self.learned:
            super().replace_scene(mesh)
        else:
            torch.cuda.current_stream(self.device).synchronize()
            self.ready = True

    def transition(self,x,g,state,action,*,record=False):
        if not self.ready:
            raise RuntimeError("Scene is unavailable")
        score = None
        if self.learned:
            pos,vel,rot,spin = state.split((3,3,4,3),-1)
            logits = frozen_logits(self.model,x,g,pos,vel+action*x[None,:,17:18],rot,spin,self.lookup.surface)
            score = logits.float().amax(-1).sigmoid().contiguous()
        out,events = self.contact.step(x,g,state,action,score,record=record)
        return out,events,score

    def prepare(self,public):
        if validate(public)[2]:
            raise ValueError("Supply the actual floor geometry in the mesh")
        super().prepare(public)

