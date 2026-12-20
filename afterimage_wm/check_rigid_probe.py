"""No training: input/forward checks and GPU sizing for the 3D design."""
import argparse
import gc
import json
from pathlib import Path
import statistics
import time

import torch

from .rigid_probe import RigidProbe, read_public, sweep, DT, BINS

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "sandbox/test-output/world-model-states.json"
OUT = ROOT / "docs/evidence/afterimage-rigid-design"


def commands(x, batch):
    b = x.shape[0]
    v = torch.zeros(batch, b, 3, device=x.device)
    mask = torch.zeros(batch, b, 1, device=x.device, dtype=torch.bool)
    mask[:, 0] = True
    v[:, 0, 0] = torch.linspace(4, 14, batch, device=x.device)
    return v, mask


def check(rows):
    model = RigidProbe().eval().requires_grad_(False)
    assert len(rows) == 512
    states = {r["seed"]: read_public(r["state"]) for r in rows}
    assert len(states) == len(rows)
    groups = {}
    for r in rows:
        if r["family"] in {"crossing","movingGoal","freeFlight"} and r["seed"] % 2 == 0:
            groups.setdefault(r["family"], []).append((states[r["seed"]], states[r["seed"]+1]))
    stats = {}
    for family, twins in groups.items():
        assert len(twins) == 32
        changed = 0
        for (a,g,h),(b,g2,h2) in twins:
            torch.testing.assert_close(a[:,:3], b[:,:3])
            torch.testing.assert_close(a[:,6:], b[:,6:])
            torch.testing.assert_close(g,g2)
            assert h == h2 and not torch.equal(a[2,3:6], b[2,3:6])
            c,m = commands(a, 3)
            def edges(x):
                return sweep(x[None,:,:3].expand(3,-1,-1),torch.where(m,c,x[None,:,3:6]),x[:,13:14]/2)
            assert not torch.equal(edges(a)[:,0,2], edges(b)[:,0,2])
            # Compare the cue–relay contact head, not simply the relay's copied velocity.
            evt = model(a,g,h,c,m,steps=2)[1][:,:,0,2]
            evt2 = model(b,g,h,c,m,steps=2)[1][:,:,0,2]
            changed += int((evt-evt2).abs().max() > 1e-6)
        stats[family] = changed
        assert changed == len(twins)
    assert len(groups) == 3
    # Explicitly reject metadata and non-physical labels.
    try:
        read_public(dict(rows[0]["state"], family="secret"))
    except ValueError:
        pass
    else:
        raise AssertionError("Input leakage")
    # In one coarse step these two centers pass through each other.
    edge = sweep(torch.tensor([[[0.,0.,0.],[2.,0.,0.]]]),
                 torch.tensor([[[16.,0.,0.],[0.,0.,0.]]]),torch.full((2,1),.25))
    assert edge[0,0,1,-1]<0 and edge[0,0,1,-2]==.5
    x,g,h = states[81300]
    c,m = commands(x, 4)
    y,evt,floor = model(x,g,h,c,m)
    assert all(t.isfinite().all() and not t.requires_grad for t in (y,evt,floor))
    assert evt.shape == (4,8,len(x),len(x),BINS)
    torch.testing.assert_close(evt,evt.transpose(2,3))
    torch.testing.assert_close(y[...,6:10].norm(dim=-1),torch.ones_like(y[...,0]))
    fixed = x[:,16] == 0
    torch.testing.assert_close(y[:,:,fixed], x[fixed,:13].expand(4,8,-1,-1))
    def close(a,b):
        torch.testing.assert_close(a,b,atol=3e-5,rtol=2e-5)
    order = torch.arange(len(x)-1,-1,-1)
    z,e,_ = model(x[order],g,h,c[:,order],m[:,order])
    close(y[:,:,order],z)
    close(evt[:,:,order][:,:,:,order],e)
    move = torch.tensor([3.,0.,-1.5])
    shifted = x.clone()
    shifted[:,:3] += move
    z,e,_ = model(shifted,g,h,c,m)
    close(z[...,:3],y[...,:3]+move)
    close(evt,e)
    close(model(x,g,h,c[:1],m[:1])[0],y[:1])
    assert not torch.equal(y[0,:,0,:3],y[-1,:,0,:3])
    floating,g,h = states[88300]
    c,m = commands(floating, 1)
    z,_,support = model(floating,g,h,c,m)
    assert (support == -1e4).all()
    # No learned residuals gives exact constant gravity between contacts.
    for param in model.update.parameters():
        param.zero_()
    z = model(floating,g,h,c,m)[0]
    t = 8*DT
    close(z[0,-1,:,:3], floating[:,:3]+torch.where(m[0],c[0],floating[:,3:6])*t+g*(.5*t*t))
    return dict(states=len(states),velocity_twins_with_changed_logits=stats,
                passed=["public input boundary","live motion sensitivity","swept crossing",
                        "permutation","horizontal translation","static lock","symmetric events",
                        "unit rotations","independent branches","floor-free gravity","action dependence"])


def benchmark(template,width,depth,n,batch,graph):
    gc.collect()
    torch.cuda.empty_cache()
    model = RigidProbe(width,depth).eval().requires_grad_(False).cuda()
    x,g,floor = read_public(template, "cuda")
    x = x.repeat((n+len(x)-1)//len(x),1)[:n].contiguous()
    x[:,0] += torch.arange(n,device=x.device)*.7
    c,m = commands(x,batch)
    result = dict(width=width,depth=depth,params=sum(p.numel() for p in model.parameters()),
                  bodies=n,branches=batch,steps=8)
    with torch.autocast(device_type="cuda",dtype=torch.float16):
        for _ in range(5):
            out = model(x,g,floor,c,m)
        torch.cuda.synchronize()
        assert all(t.isfinite().all() and not t.requires_grad for t in out)
        del out
        torch.cuda.reset_peak_memory_stats()
        def measure(fn):
            samples = []
            for _ in range(20):
                tic = time.perf_counter()
                fn()
                torch.cuda.synchronize()
                samples.append((time.perf_counter()-tic)*1e3)
            return [round(statistics.median(samples),3),round(sorted(samples)[18],3)]
        result["eager_ms_median_p95"] = measure(lambda:model(x,g,floor,c,m))
        if graph:
            captured = torch.cuda.CUDAGraph()
            with torch.cuda.graph(captured):
                out = model(x,g,floor,c,m)
            captured.replay()
            torch.cuda.synchronize()
            assert all(t.isfinite().all() for t in out)
            result["graph_ms_median_p95"] = measure(captured.replay)
            # A graph must use the new command buffers on every replay.
            prior = out[0][0,0,0].clone()
            c[0,0,0].add_(2)
            captured.replay()
            eager = model(x,g,floor,c,m)
            for a,b in zip(out,eager):
                torch.testing.assert_close(a,b,atol=.005,rtol=.005)
            assert not torch.equal(prior,out[0][0,0,0])
            result["changed_command_matches_eager"] = True
        result["peak_allocated_mib"] = round(torch.cuda.max_memory_allocated()/2**20,2)
        result["peak_reserved_mib"] = round(torch.cuda.max_memory_reserved()/2**20,2)
    return result


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checks-only",action="store_true")
    parser.add_argument("--no-graph",action="store_true")
    args = parser.parse_args()
    torch.manual_seed(37)
    torch.set_num_threads(2)
    rows = json.loads(SRC.read_text())
    result = {"checks":check(rows),"weights":"random, no training","torch":str(torch.__version__)}
    print(result,flush=True)
    if args.checks_only:
        return
    free,total = torch.cuda.mem_get_info()
    if free < 1500*2**20:
        raise RuntimeError("Insufficient free GPU memory for sizing")
    result.update(gpu=torch.cuda.get_device_name(),total_mib=total/2**20,free_mib=free/2**20,
                  precision="FP16 autocast + FP32 state",repeats=20,profiles=[])
    with torch.cuda.stream(torch.cuda.Stream()):
        for spec in [(96,2,5,128),(96,2,8,128),(96,2,16,128),(96,2,32,128),
                     (96,2,64,32),(96,2,8,512),(192,4,8,128)]:
            row = benchmark(rows[0]["state"],*spec,graph=not args.no_graph)
            print(row,flush=True)
            result["profiles"].append(row)
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/"preflight.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__ == "__main__":
    main()

