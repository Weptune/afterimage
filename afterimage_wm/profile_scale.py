"""Forward-only sizing for the proposed width sweep. No optimizer or dataset."""
import gc
import json
import math
from pathlib import Path
import statistics
import time

import torch
from torch import nn
from torch.nn import functional as F

WIDTHS = (32,96,224,448,736)
DEPTH, HEAD, TOKENS, FEATURES = 8,32,72,16
DOC = Path("docs/evidence/afterimage-wm-scaling")


class Block(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width,3*width)
        self.project = nn.Linear(width,width)
        self.ff = nn.Sequential(nn.LayerNorm(width),nn.Linear(width,width*4),
                                nn.GELU(),nn.Linear(width*4,width))

    def forward(self,x):
        b,t,w = x.shape
        q,k,v = self.qkv(self.norm(x)).reshape(b,t,3,w//HEAD,HEAD).permute(2,0,3,1,4).unbind()
        y = F.scaled_dot_product_attention(q,k,v).transpose(1,2).reshape(b,t,w)
        x = x+self.project(y)
        return x+self.ff(x)


class ShapeModel(nn.Module):
    """One scene and candidate per example. Last five tokens emit four XYs each."""
    def __init__(self,width):
        super().__init__()
        self.input = nn.Linear(FEATURES,width)
        self.position = nn.Parameter(torch.randn(TOKENS,width)*.02)
        self.blocks = nn.Sequential(*(Block(width) for _ in range(DEPTH)))
        self.output = nn.Sequential(nn.LayerNorm(width),nn.Linear(width,8))

    def forward(self,x):
        return self.output(self.blocks(self.input(x)+self.position)[:,-5:]).reshape(-1,20,2)


@torch.inference_mode()
def profile():
    torch.set_num_threads(2)
    torch.manual_seed(17)
    device = "cuda"
    free,total = torch.cuda.mem_get_info()
    report = dict(device=torch.cuda.get_device_name(),torch=str(torch.__version__),
                  cuda=torch.version.cuda,free_mib=free/2**20,total_mib=total/2**20,
                  tokens=TOKENS,features=FEATURES,depth=DEPTH,head_width=HEAD,
                  dtype="float16",warmup=10,iterations=50,widths={})
    if free<1600*2**20:
        raise RuntimeError("Insufficient idle memory for the sizing run")
    # Allocate directly on GPU. No optimizer, gradient graph, training data or checkpoints.
    for width in WIDTHS:
        gc.collect()
        torch.cuda.empty_cache()
        with torch.device(device):
            model = ShapeModel(width).half().eval().requires_grad_(False)
        stats = dict(params=sum(p.numel() for p in model.parameters()),batches={})
        for batch in (25,32,128):
            x = torch.randn(batch,TOKENS,FEATURES,device=device,dtype=torch.float16)
            for _ in range(report["warmup"]):
                y = model(x)
            assert y.shape==(batch,20,2) and torch.isfinite(y).all() and not y.requires_grad
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            times = []
            for _ in range(report["iterations"]):
                tic = time.perf_counter()
                y = model(x)
                torch.cuda.synchronize()
                times.append((time.perf_counter()-tic)*1000)
            stats["batches"][batch] = dict(median_ms=statistics.median(times),
                p95_ms=sorted(times)[math.ceil(.95*len(times))-1],
                peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
            del x,y
        del model
        print(width,stats,flush=True)
        report["widths"][width] = stats
    DOC.mkdir(exist_ok=True,parents=True)
    (DOC/"local-forward.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    profile()
