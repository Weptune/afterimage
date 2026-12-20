"""Instrument the existing CUDA screen in memory, without changing the ranker."""
from pathlib import Path
from unittest.mock import patch
import ctypes as ct

import torch
from .fast_surface import P, I, F, kernel, check


class ScreenTrace:
    def __init__(self, device):
        self.device = device
        file = Path(__file__).with_name("chain_screen.cu")
        source = file.read_text()
        # Store each tick after resolution and every nonzero pair impulse.
        source = source.replace("void screen(", "void screen_trace(float *trace, float *pairs, ")
        source = source.replace("vx[i]-=jx", """
            int edge = (((k*144+t)*n+i)*n+j)*3;
            pairs[edge]=jn; pairs[edge+1]=dx; pairs[edge+2]=dz;
            vx[i]-=jx""")
        marker = "    }\n    for(int i=0;i<n;i++){\n        int p="
        assert source.count(marker)==1
        source = source.replace(marker, """        for(int i=0;i<n;i++){
            int row=((k*144+t)*n+i)*6;
            trace[row]=x[i]; trace[row+1]=b[i*28+1]; trace[row+2]=z[i];
            trace[row+3]=vx[i]; trace[row+4]=0; trace[row+5]=vz[i];
        }
""" + marker)
        # The standard NVRTC loader expects a filename. Supply this one virtual
        # source only, and keep it distinct from the cached production kernel.
        read_bytes = Path.read_bytes
        def read(path):
            return source.encode() if path.name=="diagnostic_screen.cu" else read_bytes(path)
        with patch.object(Path,"read_bytes",read):
            self.driver,self.module,self.fn = kernel(device,"diagnostic_screen.cu","screen_trace")

    def run(self, x, menu, friction):
        x = x.to(self.device).contiguous()
        menu = menu.to(self.device).contiguous()
        n,count = len(x),len(menu)
        assert x.shape==(n,28) and 2<=n<=8 and menu.shape==(count,8,3)
        assert menu.dtype==x.dtype==torch.float32
        out = x.new_empty(count,n,3)
        trace = x.new_empty(count,144,n,6)
        pairs = x.new_zeros(count,144,n,n,3)
        args = [P(t.data_ptr()) for t in (trace,pairs,x,menu,out)]+[I(n),I(count),F(friction)]
        params = (P*len(args))(*(ct.addressof(a) for a in args))
        stream = P(torch.cuda.current_stream(self.device).cuda_stream)
        check(self.driver.cuLaunchKernel(self.fn,(count+63)//64,1,1,64,1,1,0,stream,params,None))
        assert torch.equal(out,trace[:,-1,:,:3])
        return trace.cpu().numpy(),pairs.cpu().numpy()

