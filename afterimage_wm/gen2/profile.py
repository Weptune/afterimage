"""Inference, integration and memory checks. Random outputs are wiring tests only."""
import json
import math
import time
import statistics
import torch

from .runtime import Runtime, DOC, public
from .scene import impulses
from .model import field


def timing(fn, repeats=7):
    fn()
    times = []
    for _ in range(repeats):
        torch.cuda.synchronize()
        start = time.perf_counter()
        result = fn()
        torch.cuda.synchronize()
        times.append((time.perf_counter()-start)*1e3)
    return result,round(statistics.median(times),3)


def batch_bench(rt, args, q, count):
    # Distinct alternatives, same candidate-independent program. This times
    # a proposal network, not exact Rapier physics.
    cmd = impulses(q['actions'],rt.s).repeat(count//8,1,1,1)
    cmd[:,0,0,2] += torch.linspace(-.6,.6,count,device='cuda')
    prog = rt.net.condition(rt.s,rt.prepared,*args)
    def run():
        return rt.net.propose(rt.s,rt.prepared,prog,cmd)
    torch.cuda.reset_peak_memory_stats()
    eager,ms = timing(run,3)
    assert eager.shape==(count,18,len(rt.s.moving),3) and eager.isfinite().all()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            run()
        captured = torch.cuda.CUDAGraph()
        with torch.cuda.graph(captured,stream=stream):
            out = run()
    stream.synchronize()
    _,graph_ms = timing(captured.replay,15)
    torch.testing.assert_close(out,eager,atol=1e-4,rtol=1e-4)
    # Inputs are changed in place for a captured batch. State must reset.
    last = out[-1].clone()
    cmd[0,0,0,0] += 1
    captured.replay()
    assert not torch.equal(out[0],eager[0])
    torch.testing.assert_close(last,out[-1])
    cmd[0,0,0,0] -= 1
    captured.replay()
    torch.testing.assert_close(out,eager,atol=1e-4,rtol=1e-4)
    return dict(branches=count,eagerMs=ms,graphMs=graph_ms,
                torchAllocatedMiB=round(torch.cuda.max_memory_allocated()/2**20,2),
                torchReservedMiB=round(torch.cuda.max_memory_reserved()/2**20,2))


@torch.inference_mode()
def main():
    torch.manual_seed(31415)
    torch.set_num_threads(2)
    info=dict(device=torch.cuda.get_device_name(),torch=torch.__version__,
              deviceMiB=round(torch.cuda.get_device_properties(0).total_memory/2**20),seed=31415,
              profile={},coverage={},maxFieldError=0.)
    with Runtime(probe=True) as rt:
        info['parameters'] = sum(p.numel() for p in rt.net.parameters())
        for split in ('dev','test','reference','external'):
            groups={}
            for _,q in public(split):
                groups.setdefault(id(q['world']),[]).append(q)
            for group in groups.values():
                q = group[0]
                world=q['world']
                rt.install(world)
                args=rt.observe(q['calibration'])
                prog=rt.net.condition(rt.s,rt.prepared,*args,prior=False)
                export=prog.export()
                other=rt.net.condition(rt.s,rt.prepared,*rt.observe(group[1]['calibration']),prior=False)
                assert not torch.equal(other.code,prog.code)
                p,v,w = [base.unsqueeze(0)+torch.randn_like(base) for base in
                         (rt.s.start,rt.s.velocity,rt.s.spin)]
                values = torch.cat(field(prog,rt.s.start,p,v,w),-1)[0]
                i=len(rt.s.moving)-1
                test = dict(rule=export['rules'][i],start=rt.s.start[i].tolist(),
                            p=p[0,i].tolist(),v=v[0,i].tolist(),w=w[0,i].tolist())
                result=rt.solver.call(probe=test)['values']
                err=max(abs(a-b) for a,b in zip(result,values[i].tolist()))
                assert err<1e-4
                info['maxFieldError']=max(info['maxFieldError'],err)
                cmd=impulses(q['actions'],rt.s)
                path=rt.net.propose(rt.s,rt.prepared,prog,cmd)
                assert path.shape==(8,18,len(rt.s.moving),3) and path.isfinite().all()
                assert not torch.equal(path,rt.net.propose(rt.s,rt.prepared,other,cmd))
                sample=rt.solver.call(program=export,actions=[q['actions'][-1]])['paths']
                assert torch.tensor(sample).isfinite().all()
                assert sample!=rt.solver.call(program=other.export(),actions=[q['actions'][-1]])['paths']
                systems=world['systems']
                name=None
                if split=='test':
                    if len(systems['joints'])==6:
                        name='bridge'
                    elif len(rt.s.moving)==7:
                        name='pallet'
                    elif systems['agents']:
                        name='interceptor'
                if split=='external' and len(world['meshes']['terrain']['indices'])>100000:
                    name='import'
                if name is None or name in info['profile']:
                    continue
                _,enc=timing(lambda:rt.net.condition(rt.s,rt.prepared,*args).export())
                _,setup=timing(lambda:rt.install(world),3)
                def cold():
                    rt.nominal.clear()
                    return rt.forecast(q)
                _,full=timing(cold,5)
                batches=[batch_bench(rt,args,q,b) for b in [8,256,512]]
                info['profile'][name]=dict(bodies=len(rt.s.moving),triangles=len(world['meshes']['terrain']['indices'])//3,
                     setupMs=setup,conditionWithExportMs=enc,exactEightWithClipMs=full,batches=batches)
                print(name,info['profile'][name],flush=True)
            info['coverage'][split]=len(groups)
    assert set(info['profile'])=={'bridge','pallet','interceptor','import'}
    print(info['coverage'],info['parameters'],info['maxFieldError'])
    (DOC/'profile.json').write_text(json.dumps(info,indent=2)+'\n')


if __name__=='__main__':
    main()
