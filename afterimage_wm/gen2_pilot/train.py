"""One training initialization, separate from the frozen V2 prototype."""
import hashlib
import json
import math
import random
from time import perf_counter
from pathlib import Path

import torch
from torch.nn import functional as F

from ..gen2.scene import encode_world, impulses
from ..gen2.model import WorldModelV2, field

ROOT=Path(__file__).resolve().parents[2]
RUN=ROOT/'runs/gen2-pilot-v1'
DOC=ROOT/'docs/evidence/afterimage-gen2-pilot'
PLAN=json.loads((DOC/'plan.json').read_bytes())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def rows(split):
    return [json.loads(line) for line in (RUN/(split+'.jsonl')).read_bytes().splitlines()]


def example(r):
    scene=encode_world(r['world'],'cuda')
    clips=r['clips']
    obs=scene.start.new_tensor([c['trajectory'] for c in clips])
    ref=scene.start.new_tensor(r['reference'])
    cmd=impulses([r['plan']],scene)[0]
    labels=[]
    for c in clips:
        law,k=c['law'],c['k']
        assert law in ['gravity','wind','drag','bounce','friction','mass']
        labels.append([k if law==name else 0 for name in ['gravity','mass','friction','bounce','wind','drag']])
    targets=scene.start.new_tensor(labels)
    g=torch.where(targets[:,0]!=0,targets[:,0],scene.gravity)
    props=scene.properties.expand(len(clips),-1,-1).clone()
    props[:,0]=torch.where(targets[:,1:4]!=0,targets[:,1:4],props[:,0])
    # State probes span translation, rolling and in-flight motion. Labels
    # only supervise the external force, never the contact solver itself.
    p=scene.start+torch.randn_like(ref)*1.3
    v=torch.randn_like(ref)*2.5
    v[:,:,0]+=2
    w=torch.randn_like(ref)*4
    acc=torch.zeros_like(obs)
    acc[:,:,0]=-targets[:,5,None,None]*v[None,:,0]
    acc[:,:,0,2]+=targets[:,4,None]
    return scene,obs,ref,cmd,g,props,p,v,w,acc


def loss(net,item,check=False):
    scene,obs,ref,cmd,g,props,p,v,w,acc=item
    prepared=net.prepare(scene)
    def predict(clip):
        prog=net.condition(scene,prepared,clip,ref,cmd,prior=False)
        a,t=field(prog,scene.start,p,v,w)
        return prog.gravity,prog.properties,a,t
    pred=torch.vmap(predict)(obs)
    if check:
        for i in [0,5,11]:
            for batch,one in zip(pred,predict(obs[i])):
                torch.testing.assert_close(batch[i],one,atol=1.e-4,rtol=1.e-4)
    gravity,physical,a,t=pred
    # Keep the driven body's weight independent of scene population.
    def weighted(err):
        return err[:,0].mean()+.35*err[:,1:].mean() if err.shape[1]>1 else err.mean()
    mass=weighted((physical[:,:,0].log()-props[:,:,0].log()).square())*5
    mat=weighted((physical[:,:,1:]-props[:,:,1:]).square())*10
    grav=((gravity-g)/6).square().mean()
    force=weighted(((a-acc)/3).square().mean(1))*2
    torque=weighted(t.square().mean(1))*.2
    return torch.stack([mass,mat,grav,force,torque])


def main():
    torch.set_num_threads(2)
    torch.backends.mha.set_fastpath_enabled(False)
    # The fused attention backward in torch 2.6 rejects the extra clip
    # dimension introduced by vmap. Use the exact math kernel for 18 tokens.
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.manual_seed(PLAN['seed'])
    rng=random.Random(PLAN['seed'])
    train,valid=rows('train'),rows('valid')
    assert len(train)==5*PLAN['trainInstancesPerFamily'] and len(valid)==5*PLAN['validationInstancesPerFamily']
    assert len({r['geometry'] for r in train+valid})==len(train)+len(valid)
    assert all(len(r['clips'])==12 for r in train+valid)
    net=WorldModelV2().cuda()
    for name,param in net.named_parameters():
        if name.startswith('draft_'):
            param.requires_grad_(False)
    params=[p for p in net.parameters() if p.requires_grad]
    ckpt=RUN/'best.pt'
    if ckpt.exists():
        raise FileExistsError('Preserve existing pilot weights. Choose a separate experiment path.')
    opt=torch.optim.AdamW(params,lr=PLAN['lr'],weight_decay=.01,fused=True)
    steps=len(train)*PLAN['epochs']
    sched=torch.optim.lr_scheduler.OneCycleLR(opt,PLAN['lr'],total_steps=steps,pct_start=.1,cycle_momentum=False)
    train=[example(r) for r in train]
    valid=[example(r) for r in valid]
    @torch.no_grad()
    def evaluate(check=False):
        net.eval()
        return torch.stack([loss(net,r,check and i<5) for i,r in enumerate(valid)]).mean(0).tolist()
    initial=evaluate(True)
    print('Validation at initialization',initial,flush=True)
    start=perf_counter()
    result=dict(plan=PLAN,device=torch.cuda.get_device_name(),torch=torch.__version__,
                trainable=sum(p.numel() for p in params),parameters=sum(p.numel() for p in net.parameters()),
                initial=initial,components=['mass','materials','gravity','acceleration','torque'],history=[],
                hashes={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),RUN/'train.jsonl',RUN/'valid.jsonl',
                ROOT/'afterimage_wm/gen2/model.py',ROOT/'afterimage_wm/gen2/scene.py',ROOT/'sandbox/pilot/gen2-pilot/data.mjs']})
    best=math.inf
    for epoch in range(1,PLAN['epochs']+1):
        net.train()
        rng.shuffle(train)
        losses=[]
        for item in train:
            opt.zero_grad(set_to_none=True)
            terms=loss(net,item)
            terms.sum().backward()
            torch.nn.utils.clip_grad_norm_(params,1.)
            opt.step()
            sched.step()
            losses.append(terms.detach())
        metrics=evaluate()
        avg=torch.stack(losses).mean(0).tolist()
        assert math.isfinite(sum(metrics)+sum(avg))
        if sum(metrics)<best:
            best=sum(metrics)
            result['epoch']=epoch
            torch.save(net.state_dict(),ckpt)
        sec=perf_counter()-start
        result['history'].append(dict(epoch=epoch,train=avg,valid=metrics,elapsed=sec))
        result['peakMiB']=torch.cuda.max_memory_allocated()/2**20
        result['reservedMiB']=torch.cuda.max_memory_reserved()/2**20
        result['weights']=sha(ckpt)
        (DOC/'training.json').write_text(json.dumps(result,indent=2)+'\n')
        print(f'{epoch}/{PLAN["epochs"]} train {sum(avg):.5f} valid {sum(metrics):.5f} best {result["epoch"]} {sec:.1f} s',flush=True)
    net.load_state_dict(torch.load(ckpt,weights_only=True))
    assert abs(sum(evaluate(True))-best)<.0001
    print('Best checkpoint verified',result['weights'])


if __name__=='__main__':
    main()
