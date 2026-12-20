"""Run a fixed-budget V2 pilot. No hidden panel outcomes are read here."""
import gc
import gzip
import hashlib
import json
import random
import sys
from copy import deepcopy
from itertools import islice
from pathlib import Path
from time import perf_counter

import torch
from torch.nn import functional as F
from ..gen2.model import WorldModelV2, field
from ..gen2.runtime import Runtime
from ..gen2_data.loader import BASE, examples, tensors, requests
from ..gen2_scale.train import setup, signature, tensors as flatten

ROOT=Path(__file__).resolve().parents[2]
DOC=ROOT/'docs/evidence/afterimage-gen2-factorial'
RUN=ROOT/'runs/gen2-factorial-v1'
PLAN=json.loads((DOC/'plan.json').read_bytes())
SEED=PLAN['seed']
PUBLIC=json.loads((DOC/'requests.json').read_bytes())


def setup_training():
    setup()
    # PyTorch 2.6 vmap + BF16 math attention fails SafeSoftmaxBackward.
    # Keep the attention score calculation in FP32, as in the eager reference.
    sdpa=F.scaled_dot_product_attention
    def attention(q,k,v,*args,**kwargs):
        with torch.autocast('cuda',enabled=False):
            return sdpa(q.float(),k.float(),v.float(),*args,**kwargs).to(q.dtype)
    F.scaled_dot_product_attention=attention


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path,data):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,allow_nan=False,indent=2)+'\n')
    tmp.replace(path)


def data(row):
    s,x,y=tensors(row)
    return (s,x['observed'],x['reference'],x['commands'],y['gravity'],
            y['properties'],y['actor_states'],y['actor_field'])


def gpu(item):
    s,*xs=item
    return (type(s)(*(v.cuda() for v in vars(s).values())),*(x.cuda() for x in xs))


class Residual(WorldModelV2):
    def forward(self,item):
        s,obs,ref,cmd,g,props,states,target=item
        prepared=self.prepare(s)
        # All varying inputs are mapped over the clip dimension. Non-actor
        # fields should be zero at the same probe states as the actor.
        def predict(o,r,u,z):
            prog=self.condition(s,prepared,o,r,u,prior=True)
            p,v,w=[x[:,None].expand(-1,len(s.moving),-1) for x in z.unbind(1)]
            a,t=field(prog,s.start,p,v,w)
            return prog.gravity,prog.properties,a,t
        gravity,material,acc,torque=torch.vmap(predict)(obs,ref,cmd,states)
        def weighted(err):
            return err[:,0].mean()+.35*err[:,1:].mean() if err.shape[1]>1 else err.mean()
        mask=(torch.arange(len(s.moving),device=obs.device)==0)[None,None,:,None]
        truth=target[:,:,None]*mask
        return torch.stack([
            5*weighted((material[:,:,0].log()-props[:,:,0].log()).square()),
            10*weighted((material[:,:,1:]-props[:,:,1:]).square()),
            ((gravity-g)/6).square().mean(),
            2*weighted(((acc-truth[...,:3])/3).square().mean(1)),
            .2*weighted((torque-truth[...,3:]).square().mean(1))])


def order(passes):
    # Match the streaming loader, including its within-block permutations.
    indices=[]
    for epoch in range(PLAN['updates']//(240*passes)):
        rng=random.Random(f'v2-data/{SEED}/{epoch}')
        blocks=list(range(2*passes))
        rng.shuffle(blocks)
        for b in blocks:
            batch=list(range(120*b,120*b+120))
            rng.shuffle(batch)
            indices.extend(batch)
    assert len(indices)==PLAN['updates'] and len(set(indices))==240*passes
    return indices


@torch.no_grad()
def public_inputs():
    rows=[]
    with Runtime('cpu') as rt:
        for key,q in requests():
            if key not in PUBLIC['ids']:
                continue
            if rt.world!=q['world']:
                rt.install(q['world'])
            rows.append((key,gpu((rt.s,*rt.observe(q['calibration'])))))
    assert sorted(k for k,_ in rows)==PUBLIC['ids']
    return rows


@torch.no_grad()
def export(name,net,queries):
    net.eval()
    h=hashlib.sha256()
    for x in net.state_dict().values():
        h.update(x.detach().cpu().numpy())
    dest=RUN/(name+'.gz')
    tmp=dest.with_suffix('.partial')
    with gzip.open(tmp,'wt',compresslevel=1) as f:
        for key,(s,o,r,u) in queries:
            prog=net.condition(s,net.prepare(s),o,r,u,prior=True)
            f.write(json.dumps(dict(id=key,program=prog.export()),allow_nan=False)+'\n')
    tmp.replace(dest)
    return h.hexdigest(),sha(dest)


def init(width):
    torch.manual_seed(SEED)
    net=Residual(width)
    for name,p in net.named_parameters():
        p.requires_grad_(not name.startswith('draft_'))
    return net


def run_width(width,bank,train,valid,queries,hashes):
    prefix=f'{bank}w{width}'
    def done(p):
        name=f'{prefix}r{p}'
        path=DOC/(name+'.json')
        if not path.exists():
            return False
        old=json.loads(path.read_bytes())
        assert old['hashes']==hashes and old['programs']==sha(RUN/(name+'.gz'))
        return True
    todo=[p for p in PLAN['passes'] if not done(p)]
    if not todo:
        return
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    net=init(width).cuda()
    learn=[p for p in net.parameters() if p.requires_grad]
    def backward(item):
        net.zero_grad(set_to_none=False)
        with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
            y=net(item)
        y.sum().backward()
        norm=torch.nn.utils.clip_grad_norm_(learn,1.)
        return torch.cat([y.detach(),norm.reshape(1)])
    groups={}
    for item in train[:240]:
        groups.setdefault(signature(item),[]).append(item)
    graphs={}
    pool=torch.cuda.graph_pool_handle()
    def replay(item):
        graph,static,out=graphs[signature(item)]
        for dst,src in zip(flatten(static),flatten(item),strict=True):
            dst.copy_(src)
        graph.replay()
        return out.clone()
    def check(item):
        ref=backward(item)
        # Snapshot a slice from every parameter, avoiding another 400 MiB.
        def sample():
            return torch.cat([p.grad.flatten()[::max(1,p.numel()//256)] for p in learn])
        grad=sample()
        actual=replay(item)
        torch.testing.assert_close(actual,ref,atol=1e-5,rtol=1e-4)
        torch.testing.assert_close(sample(),grad,atol=1e-5,rtol=1e-4)
    for sig,items in groups.items():
        static=deepcopy(items[0])
        for _ in range(3):
            backward(static)
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph,pool=pool,stream=torch.cuda.current_stream()):
            out=backward(static)
        graphs[sig]=(graph,static,out)
    for items in groups.values():
        check(items[-1])
    print(prefix,'CUDA gradient checks passed',len(graphs),'shapes',flush=True)
    @torch.no_grad()
    def validation():
        result=torch.stack([net(x) for x in valid]).mean(0)
        assert result.isfinite().all()
        return result.tolist()
    initial=validation()
    for i,passes in enumerate(todo):
        if i:
            net.load_state_dict(init(width).state_dict())
            net.train()
            torch.testing.assert_close(torch.tensor(validation()),torch.tensor(initial))
        name=f'{prefix}r{passes}'
        indices=order(passes)
        report=dict(name=name,bank=bank,width=width,passes=passes,seed=SEED,
                    parameters=sum(p.numel() for p in net.parameters()),trainable=sum(p.numel() for p in learn),
                    device=torch.cuda.get_device_name(),torch=torch.__version__,hashes=hashes,
                    order=hashlib.sha256(json.dumps(indices).encode()).hexdigest(),
                    initial=initial,history=[])
        opt=torch.optim.AdamW(learn,lr=PLAN['lr'],weight_decay=.01,fused=True)
        sched=torch.optim.lr_scheduler.OneCycleLR(opt,PLAN['lr'],total_steps=len(indices),pct_start=.1,cycle_momentum=False)
        start=perf_counter()
        block=[]
        for step,idx in enumerate(indices,1):
            block.append(replay(train[idx]))
            opt.step()
            sched.step()
            if step%120==0:
                result=torch.stack(block)
                assert result.isfinite().all(),name
                values=result.mean(0).tolist()
                block.clear()
                report['history'].append(dict(step=step,loss=values[:5],gradNorm=values[-1],seconds=perf_counter()-start))
                print(name,step,'loss',round(sum(values[:5]),5),round(perf_counter()-start,1),'s',flush=True)
                save(RUN/'progress.json',report)
        del sched,opt
        for items in groups.values():
            check(items[-2])
        report['valid']=validation()
        report['peakMiB']=torch.cuda.max_memory_allocated()/2**20
        report['weights'],report['programs']=export(name,net,queries)
        save(DOC/(name+'.json'),report)
        print(name,'exported, valid',round(sum(report['valid']),5),flush=True)


def main():
    setup_training()
    assert '3050' in torch.cuda.get_device_name() and torch.cuda.is_bf16_supported()
    RUN.mkdir(parents=True,exist_ok=True)
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        queries=public_inputs()
        for d,p in PLAN['banks']:
            bank=f'd{d}p{p}'
            if len(sys.argv)>1 and bank not in sys.argv[1:]:
                continue
            paths=[Path(__file__),DOC/'plan.json',DOC/'requests.json',ROOT/'afterimage_wm/gen2/model.py',
                   ROOT/'afterimage_wm/gen2_data/loader.py',ROOT/'afterimage_wm/gen2/scene.py',
                   ROOT/'afterimage_wm/gen2_scale/train.py',ROOT/'sandbox/pilot/gen2/solver.mjs',
                   BASE/'pilot/shared/manifest.json',*(BASE/split/bank/'manifest.json' for split in ('train','valid'))]
            hashes={str(path.relative_to(ROOT)):sha(path) for path in paths}
            print('loading',bank,flush=True)
            train=[gpu(data(r)) for r in examples('train',240,d,p,5)]
            valid=[gpu(data(r)) for r in examples('valid',120,d,p)]
            assert len(train)==1200 and len(valid)==120
            for width in PLAN['widths']:
                run_width(width,bank,train,valid,queries,hashes)
                stream.synchronize()
                gc.collect()
            del train,valid
            gc.collect()


if __name__=='__main__':
    main()
