"""Optional CUDA 12 / Windows fused trilinear sampler for the frozen 16-channel field."""
import ctypes as ct
from functools import lru_cache
import math
from pathlib import Path

import torch

P, I, F = ct.c_void_p, ct.c_int, ct.c_float


def check(code):
    if code:
        raise RuntimeError(f"CUDA API error {code}")


@lru_cache(maxsize=4)
def kernel(device, filename="surface_lookup.cu", entry="interpolate", *, prelude=None):
    src = Path(__file__).with_name(filename).read_bytes()
    if prelude is not None:
        names = (prelude,) if isinstance(prelude, str) else prelude
        src = b"\n".join([Path(__file__).with_name(name).read_bytes() for name in names] + [src])
    nv = ct.CDLL(str(Path(torch.__file__).parent/"lib"/"nvrtc64_120_0.dll"))
    driver = ct.CDLL("nvcuda.dll")
    program = P()
    check(nv.nvrtcCreateProgram(ct.byref(program),src,filename.encode(),0,None,None))
    try:
        major,minor = torch.cuda.get_device_capability(device)
        opts = (ct.c_char_p*2)(f"--gpu-architecture=sm_{major}{minor}".encode(),b"--fmad=false")
        status = nv.nvrtcCompileProgram(program,len(opts),opts)
        size = ct.c_size_t()
        if status:
            check(nv.nvrtcGetProgramLogSize(program,ct.byref(size)))
            log = ct.create_string_buffer(size.value)
            check(nv.nvrtcGetProgramLog(program,log))
            raise RuntimeError(log.value.decode())
        check(nv.nvrtcGetCUBINSize(program,ct.byref(size)))
        binary = ct.create_string_buffer(size.value)
        check(nv.nvrtcGetCUBIN(program,binary))
    finally:
        check(nv.nvrtcDestroyProgram(ct.byref(program)))
    module,fn = P(),P()
    check(driver.cuModuleLoadData(ct.byref(module),binary))
    check(driver.cuModuleGetFunction(ct.byref(fn),module,entry.encode()))
    return driver, module, fn


class Lookup:
    def __init__(self,surface):
        self.device = surface.features.device
        self.driver,self.module,self.fn = kernel(self.device)
        self.surface = surface
        self.shape = surface.dims.tolist()
        cells = math.prod(self.shape)
        self.empty = len(surface.keys)-1
        if (cells > 4_000_000 or surface.features.shape != (self.empty+1,16)
                or surface.features.dtype != torch.float16 or not surface.features.is_contiguous()
                or surface.origin.dtype != torch.float32 or not surface.origin.is_contiguous()
                or surface.origin.numel() != 3):
            raise ValueError("Unsupported surface layout or dense index over 16 MB")
        self.index = torch.full((cells,),self.empty,device=self.device,dtype=torch.int32)
        self.index[surface.keys[:-1]] = torch.arange(self.empty,device=self.device,dtype=torch.int32)

    def __call__(self,surface,points):
        if (surface is not self.surface or points.device != self.device or points.dtype != torch.float32
                or points.shape[-1] != 3 or not torch.is_inference_mode_enabled()):
            raise ValueError("Invalid inference field or query")
        points = points.contiguous()
        out = points.new_empty((*points.shape[:-1],16))
        count = out.numel()
        args = [P(t.data_ptr()) for t in (points,surface.origin,self.index,surface.features,out)]
        args.extend(I(x) for x in (*self.shape,self.empty,count))
        args.append(F(surface.pitch))
        params = (P*len(args))(*(ct.addressof(v) for v in args))
        stream = P(torch.cuda.current_stream(self.device).cuda_stream)
        check(self.driver.cuLaunchKernel(self.fn,(count+255)//256,1,1,256,1,1,0,stream,params,None))
        return out

