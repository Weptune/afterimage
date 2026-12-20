"""Forward-only delivery session sharing identical action histories within one query."""
from copy import copy
from contextlib import nullcontext
import numpy as np
import torch
from .mesh_session import _capture_stream


def layers(commands, block):
    """Return unique prefixes, parent indices, padded commands and the inverse map."""
    if commands.shape[1:] != (8,2,3) or commands.dtype != torch.float32 or not len(commands):
        raise ValueError("Expected nonempty 8-step two-body float32 commands")
    data = commands.detach().cpu().contiguous().numpy()
    if not np.isfinite(data).all():
        raise ValueError("Nonfinite command")
    # Never merge two histories using approximate equality. Include signed zero.
    bits = data.view(np.uint32)
    result = []
    previous = None
    for t in range(8):
        _, representatives, inverse = np.unique(bits[:,:t+1].reshape(len(data),-1),
                                                axis=0, return_index=True, return_inverse=True)
        inverse = inverse.reshape(-1)
        n = len(representatives)
        # Finish the tail in one invocation once all remaining actions are identical
        # inside each prefix group.
        stop = 8 if np.array_equal(bits[representatives][inverse],bits) else t+1
        padded = ((n+block-1)//block)*block
        indices = np.pad(representatives,(0,padded-n),mode="edge")
        parent = None if previous is None else torch.from_numpy(previous[indices])
        result.append((n,parent,torch.from_numpy(data[indices,t:stop].copy())))
        previous = inverse
        if stop == 8:
            break
    return result,torch.from_numpy(previous)


class PrefixSession:
    """One static scene and command tensor. No prediction cache across calls."""
    def _prepare(self, model, public, commands, attention):
        if model.training or any(p.requires_grad for p in model.parameters()):
            raise ValueError("Frozen inference only")
        # Changing GEMM shapes changed rounding in the batch-size sweep.
        # Keep the exact shape used by the original frozen session.
        self.model = copy(model)
        self.chunk = 512
        if commands.device.type != "cpu":
            raise ValueError("Expected host action menu")
        self.menu = commands.contiguous().view(torch.int32).clone()
        device = next(model.parameters()).device
        if device.type != "cuda" or (attention and torch.cuda.get_device_capability(device)<(8,0)):
            raise ValueError("Use MeshSession on unsupported devices")
        x,g,self.floor = public
        if x.shape != (2,28) or g.shape != (3,) or x.dtype != torch.float32 or g.dtype != torch.float32:
            raise ValueError("Expected the original two-body public state")
        self.x = x.to(device=device,copy=True)
        self.gravity = g.to(device=device,copy=True)
        branches,restore = layers(commands,self.chunk)
        self.restore = restore.to(device)
        self.tree = [(n,None if p is None else p.to(device),a.to(device)) for n,p,a in branches]
        return device

    @torch.inference_mode()
    def __init__(self, model, public, mesh, commands, *, pitch=.125, fused=True, attention=True):
        device = self._prepare(model,public,commands,attention)
        v,i,*props = mesh
        with torch.cuda.device(device), torch.autocast("cuda",dtype=torch.float16):
            self.surface = model.encode(v.to(device),i.to(device),*props,pitch=pitch)
            if fused:
                from .fast_surface import Lookup
                self.model.sample = Lookup(self.surface)
            stream = _capture_stream(device)
            stream.wait_stream(torch.cuda.current_stream())
            dispatch = nullcontext()
            if attention:
                from .pair_attention import PairAttention
                dispatch = PairAttention(device)
            with torch.cuda.stream(stream), dispatch:
                for _ in range(2):
                    self._forward()
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph,stream=stream):
                    self.output = self._forward()
                stream.synchronize()

    def _forward(self):
        state = None
        for _,parents,actions in self.tree:
            if parents is not None:
                state = state.index_select(0,parents)
            outputs = []
            for j,cmd in enumerate(actions.split(self.chunk)):
                if parents is None:
                    path = self.model(self.x,self.gravity,self.floor,cmd,self.surface)
                else:
                    first = j*self.chunk
                    prev = state[first:first+len(cmd)]
                    path = self.model._rollout(self.x,self.gravity,self.floor,
                            prev[:,:,:3].contiguous(),prev[:,:,3:6].contiguous(),cmd.size(1),
                            self.model.dt,cmd,self.surface,angular_state=prev[:,:,6:].contiguous())
                outputs.append(path[0][:,-1])
            state = torch.cat(outputs) if len(outputs)>1 else outputs[0]
        return state.index_select(0,self.restore)

    @torch.inference_mode()
    def predict(self, public, commands):
        x,g,floor = public
        if x.shape!=self.x.shape or g.shape!=(3,) or floor!=self.floor:
            raise ValueError("State shape or floor changed")
        if (commands.device.type!="cpu" or commands.dtype!=torch.float32 or
                not torch.equal(commands.contiguous().view(torch.int32),self.menu)):
            raise ValueError("Rebuild for changed action menu")
        self.x.copy_(x)
        self.gravity.copy_(g)
        return self._predict()

    def _predict(self):
        self.graph.replay()
        return self.output.cpu()

