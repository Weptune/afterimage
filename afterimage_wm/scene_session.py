"""Reusable single-step CUDA graph for the frozen, two-sphere delivery planner."""
import math
from types import SimpleNamespace

import torch

from .fast_surface import Lookup, kernel
from .mesh_session import _capture_stream
from .pair_attention import PairAttention
from .prefix_session import PrefixSession


class SceneLookup(Lookup):
    """Stable graph addresses. Cell zero in the feature table represents empty space."""
    def __init__(self, device, capacity, pitch):
        self.device = device
        self.shape = tuple(capacity)
        if (len(self.shape)!=3 or any(type(x)!=int or x<1 for x in self.shape)
                or math.prod(self.shape)>4_000_000):
            raise ValueError("Expected a positive 3D capacity up to four million cells")
        self.driver,self.module,self.fn = kernel(device)
        self.empty = 0
        size = math.prod(self.shape)
        self.index = torch.zeros(self.shape,device=device,dtype=torch.int32)
        features = torch.empty((size+1,16),device=device,dtype=torch.float16)
        features[0].zero_()
        self.surface = SimpleNamespace(origin=torch.zeros(3,device=device,dtype=torch.float32),
                                       pitch=pitch,features=features)

    def install(self,field):
        dims = field.dims.tolist()
        if any(a>b for a,b in zip(dims,self.shape)):
            raise ValueError(f"Grid {dims} exceeds capacity {self.shape}. Rebuild with a larger capacity.")
        keys = field.keys[:-1]
        n = len(keys)
        if (field.features.shape!=(n+1,16) or field.features.dtype!=torch.float16
                or field.pitch!=self.surface.pitch or n>math.prod(dims)):
            raise ValueError("Incompatible surface encoding")
        # Convert sparse keys with original strides into padded grid coordinates.
        _,ny,nz = dims
        x = keys//(ny*nz)
        y = (keys//nz)%ny
        z = keys%nz
        ids = torch.arange(1,n+1,device=self.device,dtype=torch.int32)
        self.index.zero_()
        self.surface.features[1:n+1].copy_(field.features[:-1])
        self.surface.origin.copy_(field.origin)
        self.index[x,y,z] = ids


class SceneSession(PrefixSession):
    """Serial use only. Reuse for changed static meshes, starts, gravity and materials.

    Use a fresh session when the model, floor, menu, pitch or capacity changes.
    The default capacity covers the sandbox's fitted worlds at the frozen pitch.
    """
    @torch.inference_mode()
    def __init__(self, model, public, mesh, commands, *, pitch=.125, capacity=(96,96,96)):
        device = self._prepare(model,public,commands,True)
        self.ready = False
        with torch.cuda.device(device):
            self.lookup = SceneLookup(device,capacity,pitch)
            self.model.sample = self.lookup
            self.surface = self.lookup.surface
            self.replace_scene(mesh)
            self.state = self.x[:,:13].expand(self.chunk,-1,-1).contiguous()
            self.action = self.x.new_zeros((self.chunk,1,2,3))
            self.buffers = [self.x.new_empty((len(a),2,13)) for _,_,a in self.tree]
            dispatch = PairAttention(device)
            stream = _capture_stream(device)
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream),torch.autocast("cuda",dtype=torch.float16),dispatch:
                for _ in range(2):
                    self._step()
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph,stream=stream):
                    self.output = self._step()
                stream.synchronize()

    @torch.inference_mode()
    def replace_scene(self, mesh):
        self.ready = False
        v,i,*props = mesh
        device = self.x.device
        with torch.cuda.device(device),torch.autocast("cuda",dtype=torch.float16):
            field = self.model.encode(v.to(device),i.to(device),*props,pitch=self.surface.pitch)
            self.lookup.install(field)
            torch.cuda.current_stream(device).synchronize()
        self.ready = True

    def _step(self):
        state = self.state
        path = self.model._rollout(self.x,self.gravity,self.floor,state[:,:,:3].contiguous(),
                state[:,:,3:6].contiguous(),1,self.model.dt,self.action,self.surface,
                angular_state=state[:,:,6:].contiguous())
        return path[0][:,0]

    def _predict(self):
        if not self.ready:
            raise RuntimeError("Install a valid scene before predicting")
        previous = None
        for (_,parents,actions),buf in zip(self.tree,self.buffers):
            if parents is not None:
                torch.index_select(previous,0,parents,out=buf)
            for start in range(0,len(actions),self.chunk):
                end = start+self.chunk
                self.state.copy_(self.x[:,:13] if parents is None else buf[start:end])
                for t in range(actions.size(1)):
                    self.action.copy_(actions[start:end,t:t+1])
                    self.graph.replay()
                    if t+1<actions.size(1):
                        self.state.copy_(self.output)
                buf[start:end].copy_(self.output)
            previous = buf
        return previous.index_select(0,self.restore).cpu()

