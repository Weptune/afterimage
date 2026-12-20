"""Widen only the V2 residual network. Sequential paired seeds and CUDA graph replay."""
import json
from pathlib import Path
from time import perf_counter
import random
import sys
import torch
from copy import deepcopy

from ..gen2_residual.train import Trial, dataset, ROOT, sha, DOC as PREV

DOC=ROOT/'docs/evidence/afterimage-gen2-scale'
RUN=ROOT/'runs/gen2-scale-v1'
PLAN=json.loads((DOC/'plan.json').read_bytes())


def lock():
    old=json.loads((PREV/'training.json').read_bytes())
    assert PLAN['seeds']==old['plan']['seeds'] and PLAN['epochs']==old['plan']['epochs']
    assert PLAN['peakLR']==old['plan']['lr']
    for file,h in old['hashes'].items():
        assert sha(ROOT/file)==h,file
    paths=[Path(__file__),DOC/'plan.json',PREV/'training.json',ROOT/'afterimage_wm/gen2_residual/train.py']
    return {**old['hashes'],**{str(p.relative_to(ROOT)):sha(p) for p in paths}}


def setup():
    torch.set_num_threads(2)
    torch.backends.mha.set_fastpath_enabled(False)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)


def tensors(item):
    return (*vars(item[0]).values(),*item[1:])


def signature(item):
    return tuple(x.shape for x in tensors(item))


def run_seed(width,seed,train,valid,hashes):
    name=f'w{width}s{seed}'
    path=RUN/(name+'.pt')
    if path.exists():
        report=json.loads((DOC/(name+'.json')).read_bytes())
        assert report['hashes']==hashes and report['weights']==sha(path)
        return
    train=list(train)
    rng=random.Random(PLAN['orderSeed'])
    torch.manual_seed(seed)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    net=Trial(width=width).cuda()
    for k,p in net.named_parameters():
        p.requires_grad_(not k.startswith('draft_'))
    learn=[p for p in net.parameters() if p.requires_grad]
    count=sum(p.numel() for p in net.parameters())
    trainable=sum(p.numel() for p in learn)
    opt=torch.optim.AdamW(learn,lr=PLAN['peakLR'],weight_decay=.01,fused=True)
    sched=torch.optim.lr_scheduler.OneCycleLR(opt,PLAN['peakLR'],total_steps=len(train)*PLAN['epochs'],
                                              pct_start=.1,cycle_momentum=False)
    @torch.no_grad()
    def validate():
        return torch.stack([net(item) for item in valid]).mean(0)
    def backward(item):
        opt.zero_grad(set_to_none=False)
        terms=net(item)
        terms[:5].sum().backward()
        torch.nn.utils.clip_grad_norm_(learn,1.)
        return terms.detach()
    initial=validate()
    ref=torch.tensor(json.loads((PREV/'training.json').read_bytes())['initial'][0])
    torch.testing.assert_close(initial.cpu(),ref,atol=1.e-4,rtol=1.e-4)
    print(name,count,'initial analytic parity passed',flush=True)
    # All graphs reuse permanent gradient buffers. Each graph operates on
    # one fixed input shape. Replay is serial, so temporary storage is shared.
    groups={}
    for item in train:
        groups.setdefault(signature(item),[]).append(item)
    graphs={}
    pool=torch.cuda.graph_pool_handle()
    def replay(item):
        g,static,out=graphs[signature(item)]
        for dst,src in zip(tensors(static),tensors(item),strict=True):
            dst.copy_(src)
        g.replay()
        return out.clone()
    for sig,items in groups.items():
        static=deepcopy(items[0])
        for _ in range(3):
            backward(static)
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph,pool=pool,stream=torch.cuda.current_stream()):
            out=backward(static)
        graphs[sig]=(graph,static,out)
    for items in groups.values():
        expected=backward(items[-1])
        grads=[p.grad.clone() for p in learn]
        actual=replay(items[-1])
        torch.testing.assert_close(actual,expected,atol=1.e-5,rtol=1.e-5)
        for p,d in zip(learn,grads):
            torch.testing.assert_close(p.grad,d,atol=1.e-5,rtol=1.e-5)
        del grads
    print(name,len(graphs),'graph checks passed',flush=True)
    report=dict(plan=PLAN,device=torch.cuda.get_device_name(),torch=torch.__version__,name=name,
                width=width,seed=seed,parameters=count,trainable=trainable,hashes=hashes,
                initial=initial.tolist(),history=[],graphs=len(graphs))
    start=perf_counter()
    for epoch in range(PLAN['epochs']):
        rng.shuffle(train)
        values=[]
        for item in train:
            values.append(replay(item))
            opt.step()
            sched.step()
        avg=torch.stack(values).mean(0)
        val=validate()
        assert avg.isfinite().all() and val.isfinite().all()
        elapsed=perf_counter()-start
        report['history'].append(dict(epoch=epoch+1,elapsed=elapsed,train=avg.tolist(),valid=val.tolist()))
        report['peakMiB']=torch.cuda.max_memory_allocated()/2**20
        report['reservedMiB']=torch.cuda.max_memory_reserved()/2**20
        print(name,epoch+1,'val',round(val[:5].sum().item(),5),round(elapsed,1),'s',round(report['peakMiB']),'MiB',flush=True)
        (RUN/f'progress{name}.json').write_text(json.dumps(report,indent=2))
    # Check gradients again after parameters changed, without an optimizer step.
    for items in groups.values():
        expected=backward(items[-2])
        grads=[p.grad.clone() for p in learn]
        torch.testing.assert_close(replay(items[-2]),expected,atol=1.e-5,rtol=1.e-5)
        for p,d in zip(learn,grads):
            torch.testing.assert_close(p.grad,d,atol=1.e-5,rtol=1.e-5)
        del grads
    torch.save(net.state_dict(),path)
    net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
    torch.testing.assert_close(validate(),val,atol=1.e-5,rtol=1.e-5)
    report['weights']=sha(path)
    (DOC/(name+'.json')).write_text(json.dumps(report,indent=2)+'\n')
    print(name,'checkpoint verified',flush=True)


def train_width(width):
    setup()
    assert width in PLAN['widths'][1:]
    hashes=lock()
    torch.manual_seed(PLAN['orderSeed'])
    train,valid=dataset('train'),dataset('valid')
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for seed in PLAN['seeds']:
            run_seed(width,seed,train,valid,hashes)
            stream.synchronize()


if __name__=='__main__':
    train_width(int(sys.argv[1]))
