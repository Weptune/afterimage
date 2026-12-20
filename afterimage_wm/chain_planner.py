"""Public-input ranking for the frozen multi-object delivery experiment."""
import ctypes as ct
import numpy as np
import torch

from .fast_surface import kernel,check,P,I,F
from .multibody import MultiSession,validate


class ChainPlanner:
    """Model-only, planar-only or mixed planning. Input actions control body 0."""
    def __init__(self,model,mesh,menu,method):
        if method not in ("planar","hybrid","neural","guarded"):
            raise ValueError("Unknown planner")
        self.method = method
        self.device = menu.device
        if (menu.ndim!=3 or menu.shape[1:]!=(8,3) or not len(menu) or not menu.is_cuda
                or menu.dtype!=torch.float32 or not menu.isfinite().all()):
            raise ValueError("Expected finite CUDA impulse menu [plans,8,3]")
        self.menu = menu.contiguous()
        self.friction = mesh[-2]
        if method!="neural":
            self.driver,self.module,self.fn = kernel(self.device,"chain_screen.cu","screen")
        if method!="planar":
            self.session = MultiSession(model,mesh,batch=64 if method=="guarded" else 128)

    def replace_scene(self,mesh):
        if self.method!="planar":
            self.session.replace_scene(mesh)
        self.friction = mesh[-2]

    def _screen(self,x):
        # The CUDA kernel has eight local slots and reads contiguous FP32 rows.
        if x.ndim!=2 or x.shape[1]!=28 or not 2<=len(x)<=8 or x.dtype!=torch.float32:
            raise ValueError("Unsupported body table")
        x = x.to(self.device).contiguous()
        count,n = len(self.menu),len(x)
        out = x.new_empty(count,n,3)
        args = [P(t.data_ptr()) for t in (x,self.menu,out)]+[I(n),I(count),F(self.friction)]
        params = (P*len(args))(*(ct.addressof(a) for a in args))
        stream = P(torch.cuda.current_stream(self.device).cuda_stream)
        check(self.driver.cuLaunchKernel(self.fn,(count+63)//64,1,1,64,1,1,0,stream,params,None))
        return out.cpu()

    @torch.inference_mode()
    def rank(self,public,goal,*,refine=None):
        x,_,_ = validate(public)
        n = len(x)
        target = goal["body"]
        center = np.array(goal["center"])
        def order(positions):
            if not torch.isfinite(positions).all():
                raise ValueError("Nonfinite predicted position")
            return np.argsort(np.linalg.norm(positions[:,target].numpy()-center,axis=1),kind="stable")
        if refine is not None:
            if self.method!="guarded" or len(refine)!=len(self.menu):
                raise ValueError("Unexpected prior ranking")
            # The verifier already ran four. Never drop or repeat any remaining
            # candidate inside the original budget.
            ids = np.asarray(refine[4:64],dtype=np.int64)
        elif self.method!="neural":
            coarse = order(self._screen(x))
            if self.method in ("planar","guarded"):
                return coarse.tolist()
            ids = coarse[:128]
        else:
            ids = np.arange(len(self.menu))
        u = self.menu.new_zeros(len(ids),8,n,3)
        u[:,:,0] = self.menu.index_select(0,torch.as_tensor(ids,device=self.device))
        pred = self.session.predict(public,u)
        ranked = ids[order(pred[:,:,:3])]
        if self.method=="neural":
            return ranked.tolist()
        # Alternate proposals so either source can recover the other's misses.
        merged = np.stack((ids,ranked),axis=1).ravel().tolist()
        if refine is not None:
            return refine[:4]+list(dict.fromkeys(merged))+refine[64:]
        return list(dict.fromkeys(merged))+coarse[len(ids):].tolist()

