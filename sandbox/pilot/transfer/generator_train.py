"""Train a launch correction on successful examples from procedural misses only."""
from hashlib import sha256
from time import perf_counter
import json
import argparse
import torch

from dataset import CACHE, OUT, SEEDS, read, digest, prepare_packet
from runner import load_miss,load_arm
from generator_model import frozen_digest,refine,generate_packet

DEVICE='cuda'
STAGE=CACHE/'generator-fits'
CONFIG=dict(epochs=32,checkpoints=[8,16,24,32],lr=.002,batch=32,clip=1.,
            minLR=.0001,decay=.01,optimizer='AdamW',anchorWeight=.02,
            precisionWeight=.45,axisScale=[1.,1.7,1.])


def records(split,meta):
    assert split in ('train','validation')
    def checked(prefix,expected):
        raw=(CACHE/f'{prefix}-{split}.json').read_bytes()
        assert sha256(raw).hexdigest()==expected
        return json.loads(raw)
    misses=checked('miss',meta['source'][split]['sha256'])
    extra=checked('generator',meta[split])
    result=[]
    for row,more in zip(misses,extra,strict=True):
        assert row['scene']==more['scene'] and row['key']==more['key']
        assert row['key'].startswith(f'miss-{split}-')
        assert len(row['prefix'])==18 and not any(p[0] for p in row['prefix'])
        packet={**row['packet'],'launches':more['anchors']}
        assert len(packet['launches'])==96
        if split=='train':
            successes=[a for a,p in zip(row['packet']['launches'],row['passed'],strict=True) if p]
            result.append((packet,successes+more['extra']))
        else:
            assert 'extra' not in more
            result.append((packet,row['key']))
    return result


@torch.no_grad()
def inputs(net,examples):
    active=[(p,y) for p,y in examples if y]
    worlds=[prepare_packet(p,'cpu').world for p,_ in active]
    # Cache the frozen shared representations once, outside the optimizer.
    cpu=net.cpu()
    ctx=torch.stack([cpu.context(w).mean(1) for w in worlds])
    net.to(DEVICE)
    anchors=torch.tensor([p['launches'] for p,_ in active])
    lengths=torch.tensor([len(y) for _,y in active])
    targets=torch.nn.utils.rnn.pad_sequence([torch.tensor(y) for _,y in active],batch_first=True)
    valid=torch.arange(targets.size(1))<lengths[:,None]
    assert valid.any(1).all() and targets.abs().max()<=1 and anchors.abs().max()<=1
    return [x.to(DEVICE) for x in (ctx,anchors,targets,valid)]


def crowding(actions,scale,sigma):
    # Penalize pairs that repeat essentially the same command. Normalize per
    # request and exclude self-pairs, independent of the number of teachers.
    x=actions*scale
    dist=torch.cdist(x,x).square()
    kernel=torch.exp(dist*(-.5/sigma**2))
    n=actions.size(1)
    return (kernel.sum((1,2))-kernel.diagonal(dim1=1,dim2=2).sum(1))/(n*(n-1))


def objective(actions,prior,teacher,valid,scale):
    # Bidirectional set matching. Reward coverage of passing actions as well
    # as precision, with a small penalty for unnecessary displacement.
    dist=torch.cdist(actions*scale,teacher*scale).square()
    cover=(dist.amin(1)*valid).sum(1)/valid.sum(1)
    precision=dist.masked_fill(~valid[:,None,:],1e6).amin(2).mean(1)
    step=(actions-prior).square().mean((1,2))
    cost=cover+CONFIG['precisionWeight']*precision+CONFIG['anchorWeight']*step
    if 'crowdingWeight' in CONFIG:
        cost=cost+CONFIG['crowdingWeight']*crowding(actions,scale,CONFIG['crowdingSigma'])
    return cost.mean()


def fit(engine,seed,training,validation):
    start=perf_counter()
    net=engine.net.eval().requires_grad_(False)
    base=digest(net.state_dict())
    fixed=frozen_digest(net)
    bank=inputs(net,training)
    n=len(bank[0])
    folder=STAGE/str(seed)
    folder.mkdir(exist_ok=True,parents=True)
    # This launch variant replaces the latent inputs with joint intercepts and
    # axis indicators. Zero corrections exactly recover unmodified anchors.
    torch.nn.init.zeros_(net.update[-1].weight)
    torch.nn.init.zeros_(net.update[-1].bias)
    assert torch.equal(refine(net,bank[0][:1],bank[1][:1]),bank[1][:1])
    net.transport.requires_grad_(True)
    net.update.requires_grad_(True)
    params=[v for v in net.parameters() if v.requires_grad]
    assert all(p.requires_grad==k.startswith(('transport.','update.')) for k,p in net.named_parameters())
    opt=torch.optim.AdamW(params,lr=CONFIG['lr'],weight_decay=CONFIG['decay'])
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,CONFIG['epochs'],eta_min=CONFIG['minLR'])
    gen=torch.Generator(device=DEVICE).manual_seed(seed)
    scale=torch.tensor(CONFIG['axisScale'],device=DEVICE)
    steps=0
    validation_runs=[]
    history=[]
    for epoch in range(1,CONFIG['epochs']+1):
        costs=[]
        for idx in torch.randperm(n,device=DEVICE,generator=gen).split(CONFIG['batch']):
            ctx,prior,y,mask=[x.index_select(0,idx) for x in bank]
            opt.zero_grad(set_to_none=True)
            loss=objective(refine(net,ctx,prior),prior,y,mask,scale)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params,CONFIG['clip'],error_if_nonfinite=True)
            opt.step()
            steps+=1
            costs.append(loss.detach()*len(idx))
        scheduler.step()
        history.append(torch.stack(costs).sum().item()/n)
        if epoch in CONFIG['checkpoints']:
            assert frozen_digest(net)==fixed
            state={k:v.detach().cpu() for k,v in net.state_dict().items()}
            torch.save(state,folder/f'{epoch}.pt')
            predictions=[dict(key=k,reply=generate_packet(engine,p)) for p,k in validation]
            (folder/f'{epoch}.json').write_text(json.dumps(predictions,allow_nan=False,separators=(',',':')))
            validation_runs.append(dict(epoch=epoch,weights=digest(state)))
            print(seed,epoch,history[-1],round(perf_counter()-start,1),flush=True)
    return dict(seed=seed,base=base,scorer=fixed,steps=steps,history=history,checkpoints=validation_runs,
                parameters=sum(p.numel() for p in params),seconds=perf_counter()-start)


def main():
    global STAGE
    parser=argparse.ArgumentParser()
    parser.add_argument('--diversity',action='store_true')
    if parser.parse_args().diversity:
        STAGE=CACHE/'diversity-fits'
        CONFIG.update(crowdingSigma=.16,crowdingWeight=.32)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    meta=read(OUT/'generator-data.json')
    assert meta['source']==read(OUT/'miss-data.json')
    training=records('train',meta)
    validation=records('validation',meta)
    assert sum(bool(t) for _,t in training)==meta['supervised']
    engines={f'mixed-{seed}':load_arm('mixed',seed,DEVICE) for seed in SEEDS}
    load_miss(engines,DEVICE)
    runs=[fit(engines[f'miss-{seed}'],seed,training,validation) for seed in SEEDS]
    report=dict(config=CONFIG,device=torch.cuda.get_device_name(),runs=runs,data=meta,
                peakMiB=torch.cuda.max_memory_allocated()/2**20)
    (STAGE/'fits.json').write_text(json.dumps(report,allow_nan=False))


if __name__=='__main__':
    main()
