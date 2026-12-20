"""Forward-only GPU measurements on real imported worlds and controlled variants."""
import gc
import json
import math
import statistics
import time

import torch

from .check_mesh_rollout import check
from .mesh_inputs import OUTPUT, scene, schedules, variant
from .mesh_rollout import MeshRollout

MIB=2**20
REPS=20
NAMES=("terraces","house","ruins","courtyard","valley","lounge","town","city","hall","quarters")


def now():
    torch.cuda.synchronize()
    return time.perf_counter()


def measure(fn, repeats=REPS):
    samples=[]
    for _ in range(repeats):
        start=now()
        fn()
        samples.append((now()-start)*1000)
    return [round(statistics.median(samples),3),round(sorted(samples)[math.ceil(.95*repeats)-1],3)]


def transfer(mesh):
    v,i,position,mu,e=mesh
    return v.cuda(),i.cuda(),torch.tensor(position,device="cuda"),mu,e


def states(public, count):
    x,g,f=public
    n=len(x)
    x=x.repeat((count+n-1)//n,1)[:count].clone()
    # Computational stress only. Extra moving bodies are translated copies.
    j=torch.arange(count)//n
    x[:,0]+=(j%4)*.65
    x[:,2]+=(j//4)*.65
    return x.cuda(),g.cuda(),f


def replay(model, public, commands, surface, batch, n, menu=False):
    gc.collect()
    torch.cuda.empty_cache()
    x,g,f=states(public,n)
    # Distribute the sample over the menu instead of using a long prefix of singles.
    ids=torch.linspace(0,len(commands)-1,batch).round().long()
    sample=commands[ids]
    if n!=2:
        sample=torch.nn.functional.pad(sample,(0,0,0,n-2))
    cmd=sample.cuda()
    def run():
        return model(x,g,f,cmd,surface)
    for _ in range(3):
        out=run()
    assert all(t.isfinite().all() and not t.requires_grad for t in out)
    del out
    eager=measure(run,5)
    torch.cuda.reset_peak_memory_stats()
    t=now()
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out=run()
    graph.replay()
    capture=round(1000*(now()-t),3)
    for _ in range(2):
        graph.replay()
    measured=measure(graph.replay)
    row=dict(bodies=n,branches=batch,mesh=surface is not None,steps=cmd.size(1),
             eager_ms=eager,capture_first_ms=capture,graph_ms=measured,
             allocated_mib=round(torch.cuda.max_memory_allocated()/MIB,2),
             reserved_mib=round(torch.cuda.max_memory_reserved()/MIB,2))
    # Modify only a later command. Captured operators must see the modified input
    # and agree with eager evaluation without leaking the change into prefix states.
    prefix=out[0][0,:3].clone()
    prior=out[0][0,3,0].clone()
    cmd[0,3,0,0].add_(2.5)
    graph.replay()
    torch.testing.assert_close(out[0][0,:3],prefix)
    assert not torch.equal(prior,out[0][0,3,0])
    eager_out=run()
    for a,b in zip(out,eager_out):
        torch.testing.assert_close(a,b,atol=.005,rtol=.005)
    del eager_out
    if menu:
        # Persistent scene and command buffer. Only final body poses are copied
        # to host, not pair logits or intermediate trajectories.
        chunks=commands.pin_memory().split(batch)
        final=torch.empty(len(commands),n,13,dtype=torch.float32,device="cuda")
        def all_plans():
            for j,group in enumerate(chunks):
                cmd[:len(group)].copy_(group,non_blocking=True)
                graph.replay()
                final[j*batch:j*batch+len(group)].copy_(out[0][:len(group),-1])
            return final.cpu()
        all_plans()
        timing=measure(all_plans,10)
        poses=all_plans()
        assert torch.isfinite(poses).all()
        # Include a last, partial chunk and verify chunk boundaries.
        sample_ids=[0,batch-1,batch,len(commands)-1]
        reference=model(x,g,f,commands[sample_ids].cuda(),surface)[0][:,-1].cpu()
        torch.testing.assert_close(poses[sample_ids],reference,atol=.01,rtol=.01)
        row.update(menu_ms=timing,chunks=len(chunks),menu_count=len(poses),
                   menu_peak_mib=round(torch.cuda.max_memory_allocated()/MIB,2))
    return row


def profile(model,commands,name,copies=1,levels=0,pitch=.125,stress=False):
    gc.collect()
    torch.cuda.empty_cache()
    public,cpu=scene(name)
    cpu=variant(cpu,copies,levels)
    start=now()
    mesh=transfer(cpu)
    upload=round((now()-start)*1000,3)
    def encode():
        return model.encode(*mesh,pitch=pitch)
    torch.cuda.reset_peak_memory_stats()
    start=now()
    surface=encode()
    first=round((now()-start)*1000,3)
    build_peak=round(torch.cuda.max_memory_allocated()/MIB,2)
    reencode=measure(encode,3)
    assert surface.features.isfinite().all()
    result=dict(world=name,tiles=copies**2,subdivisions=levels,pitch_m=pitch,
                triangles=len(mesh[1]),usable_triangles=surface.faces,candidates=surface.candidates,
                cells=len(surface.keys)-1,cache_mib=round(surface.nbytes()/MIB,3),
                upload_ms=upload,first_build_ms=first,build_peak_mib=build_peak,
                repeat_build_median_ms=reencode[0],batches=[])
    # Release raw mesh tensors. Captured graph reads only the compact surface.
    del mesh
    result["batches"].append(replay(model,public,commands,surface,128,2))
    if stress:
        for n,b in [(2,128),(2,512),(2,1024),(8,128),(16,128),(32,128),(64,32)]:
            if n!=2 or b!=128:
                result["batches"].append(replay(model,public,commands,surface,b,n,menu=n==2))
            if b==128 or n==64:
                result["batches"].append(replay(model,public,commands,None,b,n))
    return result


@torch.inference_mode()
def main():
    torch.manual_seed(37)
    torch.set_num_threads(2)
    free,total=torch.cuda.mem_get_info()
    print(torch.cuda.get_device_name(),round(free/MIB),'MiB free',flush=True)
    checks=[check(device) for device in ("cpu","cuda")]
    commands=schedules()
    torch.manual_seed(37)
    model=MeshRollout().eval().requires_grad_(False).cuda()
    report=dict(device=torch.cuda.get_device_name(),torch=str(torch.__version__),
                free_mib=round(free/MIB,2),total_mib=round(total/MIB,2),
                params=sum(p.numel() for p in model.parameters()),weights="random / no fitting",
                checks=checks,precision="FP32 state, FP16 autocast",replays=REPS,
                timing="synchronized wall milliseconds [median, p95]",profiles=[])
    OUTPUT.mkdir(exist_ok=True,parents=True)
    with torch.cuda.stream(torch.cuda.Stream()),torch.autocast("cuda",dtype=torch.float16):
        # Exclude CUDA context setup and first kernel/module loads.
        model.encode(*transfer(scene("courtyard")[1]))
        specs=[dict(name=n,stress=n=="city") for n in NAMES]
        specs+=[dict(name="city",copies=4),dict(name="city",levels=2),
                dict(name="city",copies=5),dict(name="city",pitch=.25),dict(name="city",pitch=.0625)]
        for spec in specs:
            row=profile(model,commands,**spec)
            report["profiles"].append(row)
            print(spec,row["triangles"],row["cells"],row["first_build_ms"],row["build_peak_mib"],
                  row["batches"][0]["graph_ms"],flush=True)
            (OUTPUT/"profile.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    main()

