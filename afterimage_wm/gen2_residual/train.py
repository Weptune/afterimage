"""Matched initializations and independent optimizers packed along a replica axis."""
import json
from pathlib import Path
import random
from time import perf_counter

import torch
from torch.func import functional_call, stack_module_state
from torch.nn import functional as F

from ..gen2.model import WorldModelV2, field
from ..gen2_pilot.train import ROOT, RUN as OLD, sha, rows, example

DOC=ROOT/'docs/evidence/afterimage-gen2-residual'
RUN=ROOT/'runs/gen2-residual-v1'
PLAN=json.loads((DOC/'plan.json').read_bytes())
NAMES=[arm+str(seed) for seed in PLAN['seeds'] for arm in PLAN['arms'][1:]]


def response(coeff,knots,ends):
    """Local piecewise-linear response about the nominal shot. Only used for loss.
    Each law has two training settings. Drag has both settings above zero.
    """
    low,high=knots.unbind(-1)
    same=low>0
    w1=torch.where(same, (coeff-low).relu()/(high-low),coeff.relu()/high)
    w0=torch.where(same, (coeff-w1*high)/low,coeff.clamp_max(0)/low)
    weights=torch.stack([w0,w1],-1).flatten(-2)
    # Cap extrapolation without killing the recovery gradient outside the knots.
    weights=weights.clamp(-1,1)+.1*(weights-weights.clamp(-1,1))
    return ends[0]+(weights@(ends[1:]-ends[0]).flatten(1)).reshape(12,8,3)


def distances(p,goals):
    return ((p[:,None]-goals[:,:,None]).square().sum(-1)+1.e-6).sqrt()


def dataset(split):
    raw=rows(split)
    targets=[json.loads(line) for line in (RUN/(split+'.jsonl')).read_bytes().splitlines()]
    assert len(raw)==len(targets)==PLAN[split]
    items=[]
    for r,t in zip(raw,targets):
        assert r['geometry']==t['geometry']
        args=example(r)
        s,obs,ref,cmd,g,props,p,v,w,acc=args
        assert [c['law'] for c in r['clips'][::2]]==['gravity','bounce','mass','wind','drag','friction']
        nominal=torch.stack([s.gravity,s.properties[0,2],s.properties[0,0],s.gravity*0,s.gravity*0,s.properties[0,1]])
        knots=p.new_tensor([c['k'] for c in r['clips']]).reshape(6,2)-nominal[:,None]
        ends=p.new_tensor(t['responses'])
        coeff=torch.eye(6,device='cuda').repeat_interleave(2,0)*knots.flatten()[:,None]
        torch.testing.assert_close(response(coeff,knots,ends),ends[1:],atol=3.e-5,rtol=3.e-5)
        # Every twin sees the same set of 16 targets, the possible endpoints
        # under either setting. No test goals or test-time response table.
        goals=ends[1:].reshape(6,16,3).repeat_interleave(2,0)
        logq=(-distances(ends[1:],goals)/.22).log_softmax(-1)
        # Additional force probes read wind at rest and isotropic drag along x.
        extra=torch.zeros_like(v[:3])
        extra[1,0,0]=3
        extra[2,0,0]=-3
        items.append((s,obs,ref,cmd,g,props,torch.cat([p,s.start.expand_as(extra)]),
                      torch.cat([v,extra]),torch.cat([w,torch.zeros_like(extra)]),
                      acc,nominal,knots,ends,goals,logq))
    return items


class Trial(WorldModelV2):
    def forward(self,item):
        s,obs,ref,cmd,g,props,p,v,w,acc,nominal,knots,ends,goals,logq=item
        prep=self.prepare(s)
        def predict(clip):
            prog=self.condition(s,prep,clip,ref,cmd,prior=True)
            a,t=field(prog,s.start,p,v,w)
            return prog.gravity,prog.properties,a,t
        gravity,physical,a,t=torch.vmap(predict)(obs)
        def weighted(err):
            return err[:,0].mean()+.35*err[:,1:].mean() if err.shape[1]>1 else err.mean()
        mass=weighted((physical[:,:,0].log()-props[:,:,0].log()).square())*5
        mat=weighted((physical[:,:,1:]-props[:,:,1:]).square())*10
        grav=((gravity-g)/6).square().mean()
        force=weighted(((a[:,:-3]-acc)/3).square().mean(1))*2
        torque=weighted(t[:,:-3].square().mean(1))*.2
        coeff=torch.stack([gravity,physical[:,0,2],physical[:,0,0],a[:,-3,0,2],
                           (a[:,-1,0,0]-a[:,-2,0,0])/6,physical[:,0,1]],dim=-1)-nominal
        estimate=response(coeff,knots,ends)
        delta=estimate-ends[1:]
        diff=delta[:,None]-delta[:,:,None]
        action=F.smooth_l1_loss(diff,torch.zeros_like(diff),beta=.2)
        twins=delta[::2]-delta[1::2]
        twin=F.smooth_l1_loss(twins,torch.zeros_like(twins),beta=.2)
        logp=(-distances(estimate,goals)/.22).log_softmax(-1)
        rank=(logq.exp()*(logq-logp)).sum(-1).mean()
        return torch.stack([mass,mat,grav,force,torque,action,twin,rank])


def main():
    torch.set_num_threads(2)
    torch.backends.mha.set_fastpath_enabled(False)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    assert not any((RUN/(n+'.pt')).exists() for n in NAMES)
    source=json.loads((ROOT/'docs/evidence/afterimage-gen2-pilot/training.json').read_bytes())
    for path,h in source['hashes'].items():
        assert sha(ROOT/path)==h
    torch.manual_seed(4173)
    rng=random.Random(4173)
    train,valid=dataset('train'),dataset('valid')
    nets=[]
    for seed in PLAN['seeds']:
        for _ in range(2):
            torch.manual_seed(seed)
            net=Trial().cuda()
            for n,p in net.named_parameters():
                p.requires_grad_(not n.startswith('draft_'))
            nets.append(net)
    params,buffers=stack_module_state(nets)
    assert not buffers
    for param in params.values():
        assert torch.equal(param[::2],param[1::2])
    template=nets[0]
    def compute(item):
        return torch.vmap(lambda par:functional_call(template,par,(item,)))(params)
    ws=PLAN['lossWeights']
    weights=torch.tensor([[1.]*5+[m*ws[k] for k in ('action','twins','ranking')]
                          for _ in PLAN['seeds'] for m in (0,1)],device='cuda')
    learn=[p for p in params.values() if p.requires_grad]
    opt=torch.optim.AdamW(learn,lr=PLAN['lr'],weight_decay=.01,fused=True)
    sched=torch.optim.lr_scheduler.OneCycleLR(opt,PLAN['lr'],total_steps=len(train)*PLAN['epochs'],
                                              pct_start=.1,cycle_momentum=False)
    # Check value and gradient equivalence to independent models before training.
    probe=compute(train[2])
    (probe*weights).sum().backward()
    for i in [0,1]:
        solo=nets[i](train[2])
        torch.testing.assert_close(solo,probe[i],atol=1.e-4,rtol=1.e-4)
        (solo*weights[i]).sum().backward()
        for n,p in nets[i].named_parameters():
            if p.requires_grad:
                torch.testing.assert_close(p.grad,params[n].grad[i],atol=3.e-4,rtol=3.e-4)
    grad_delta=sum((p.grad[0]-p.grad[1]).square().sum() for p in learn).sqrt().item()
    assert grad_delta>0
    print('Independent gradient checks passed, CF gradient change',grad_delta,flush=True)
    @torch.no_grad()
    def validate():
        return torch.stack([compute(item) for item in valid]).mean(0)
    initial=validate()
    sources=[Path(__file__),DOC/'plan.json',ROOT/'sandbox/pilot/gen2-residual/targets.mjs',
             ROOT/'afterimage_wm/gen2/runtime.py',ROOT/'sandbox/pilot/gen2/solver.mjs',
             RUN/'train.jsonl',RUN/'valid.jsonl']
    report=dict(plan=PLAN,device=torch.cuda.get_device_name(),torch=torch.__version__,names=NAMES,
                hashes={**source['hashes'],**{str(p.relative_to(ROOT)):sha(p) for p in sources}},
                initial=initial.tolist(),gradientDelta=grad_delta,
                metrics=['mass','materials','gravity','force','torque','actions','twins','ranking'],history=[])
    start=perf_counter()
    for epoch in range(PLAN['epochs']):
        rng.shuffle(train)
        values=[]
        for item in train:
            opt.zero_grad(set_to_none=True)
            terms=compute(item)
            (terms*weights).sum().backward()
            # Clip each replica separately. No gradient or optimizer state is shared.
            with torch.no_grad():
                norm=torch.stack([p.grad.flatten(1).norm(dim=1) for p in learn]).norm(dim=0)
                scale=(1./(norm+1.e-6)).clamp_max(1.)
                torch._foreach_mul_([p.grad for p in learn],
                                    [scale.view(-1,*([1]*(p.ndim-1))) for p in learn])
            opt.step()
            sched.step()
            values.append(terms.detach())
        avg=torch.stack(values).mean(0)
        val=validate()
        assert avg.isfinite().all() and val.isfinite().all()
        elapsed=perf_counter()-start
        report['history'].append(dict(epoch=epoch+1,elapsed=elapsed,train=avg.tolist(),valid=val.tolist()))
        print(epoch+1,'valid base',*[round(x,4) for x in val[:,:5].sum(1).tolist()],
              'rank',*[round(x,3) for x in val[:,-1].tolist()],round(elapsed,1),'s',flush=True)
        (RUN/'progress.json').write_text(json.dumps(report,indent=2))
    report['weights']={}
    for i,name in enumerate(NAMES):
        path=RUN/(name+'.pt')
        torch.save({k:v[i].detach().cpu().clone() for k,v in params.items()},path)
        nets[i].load_state_dict(torch.load(path,weights_only=True))
        with torch.no_grad():
            torch.testing.assert_close(nets[i](valid[0]),compute(valid[0])[i],atol=1.e-4,rtol=1.e-4)
        report['weights'][name]=sha(path)
    report['peakMiB']=torch.cuda.max_memory_allocated()/2**20
    report['reservedMiB']=torch.cuda.max_memory_reserved()/2**20
    (DOC/'training.json').write_text(json.dumps(report,indent=2)+'\n')
    print('All six checkpoints verified',flush=True)


if __name__=='__main__':
    main()
