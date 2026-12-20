"""Scoped kernel dispatch for the frozen model's FP16 two-token SDPA."""
import ctypes as ct
import torch
from .fast_surface import kernel, check, P


class PairAttention(torch.overrides.TorchFunctionMode):
    def __init__(self,device):
        self.device = device
        self.driver,self.module,self.fn = kernel(device,"two_body_attention.cu","pair_attention")

    def __torch_function__(self,func,types,args=(),kwargs=None):
        if func is torch.nn.functional.scaled_dot_product_attention and len(args)==3 and not kwargs:
            return self.run(*args)
        return func(*args,**(kwargs or {}))

    def run(self,q,k,v):
        if (not torch.is_inference_mode_enabled() or any(
                a.shape!=(512,13,2,32) or a.stride()!=(2496,32,1248,1)
                or a.device!=self.device or a.dtype!=torch.float16 or a.data_ptr()%4 for a in (q,k,v))):
            raise ValueError("Unsupported QKV input")
        out = torch.empty((512,2,13,32),device=self.device,dtype=torch.float16)
        args = [P(t.data_ptr()) for t in (q,k,v,out)]
        params = (P*len(args))(*(ct.addressof(a) for a in args))
        stream = P(torch.cuda.current_stream(self.device).cuda_stream)
        check(self.driver.cuLaunchKernel(self.fn,416,1,1,128,1,1,0,stream,params,None))
        return out.transpose(1,2)

