"""Fixed-budget CUDA fitting on the paired launch dataset. No test split access."""
from collections import Counter
from dataclasses import fields
from pathlib import Path
from time import perf_counter
import json

import numpy as np
import torch
from torch.nn import functional as F

from dataset import (CACHE, ENGINES, SEEDS, ProposalEngine, digest, example, provenance,
                     records, proposal_losses)
from afterimage_wm.gen2.proposal import Response
from afterimage_wm.gen2.planning import propose_packet

CONFIG = dict(epochs=24, validate=[6,12,18,24], batch=32, lr=.001, minLR=.00005,
              weightDecay=.01, clip=1., latents=128, loss=['imitation','forecast','success'],
              optimizer='AdamW', schedule='cosine', precision='float32', initialization=7759)
STAGE=CACHE/'candidates'
DEVICE='cuda'


def save(path, data):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,allow_nan=False,separators=(',',':')))
    tmp.replace(path)


def pack(rows):
    """Group by predicate count to avoid padding a rule into an actual goal."""
    groups=[]
    for count in (1,2):
        selected=[example(row,'cpu') for row in rows if len(row['packet']['equal'])==count]
        features=[torch.stack([getattr(p.world,f.name) for p,_ in selected]).to(DEVICE)
                  for f in fields(Response) if f.name!='stages']
        targets=[torch.stack(col).to(DEVICE) for col in zip(*(t for _,t in selected))]
        groups.append((*features,*targets))
    return groups


def objective(net, batch, noise):
    """Batch the original one-launch objective over worlds with identical shapes."""
    def run(*args):
        w=Response(*args[:-2],stages=1)
        z,teacher=args[-2:]
        x=net(w,z).controls
        y,score=net.predict(w,net.context(w),teacher)
        return x,y,score
    teacher,observed,passed=batch[-3:]
    x,y,score=torch.vmap(run)(*batch[:-3],noise,teacher)
    # The launch basis is identity. Non-launch slots are zero on both sides.
    distance=torch.cdist(teacher.transpose(2,3).flatten(2),x.flatten(2)).amin(-1)/3
    imitation=((distance*passed).sum(1)/passed.sum(1).clamp_min(1)).mean()
    return torch.stack((imitation,F.smooth_l1_loss(y,observed),
                        F.binary_cross_entropy_with_logits(score,passed.float())))


def latent(n, rng):
    z=torch.rand(n,CONFIG['latents'],3,1,device=DEVICE,generator=rng)
    return F.pad(2*z-1,(0,2))


@torch.no_grad()
def parity(net,groups):
    for group in groups:
        batch=[t[:5] for t in group]
        z=latent(5,torch.Generator(device=DEVICE).manual_seed(11))
        batched=objective(net,batch,z)
        original=[]
        for i in range(5):
            w=Response(*(x[i] for x in batch[:-3]),stages=1)
            losses=proposal_losses(net,w,net(w,z[i]),*(x[i] for x in batch[-3:]))
            original.append(torch.stack([losses[k] for k in CONFIG['loss']]))
        torch.testing.assert_close(batched,torch.stack(original).mean(0),rtol=1e-4,atol=1e-5)


@torch.inference_mode()
def validate(engine, groups, rows, seed, epoch, folder):
    engine.net.eval()
    rng=torch.Generator(device=DEVICE).manual_seed(seed+999)
    terms=sum(objective(engine.net,b,latent(len(b[0]),rng))*len(b[0]) for b in groups)/len(rows)
    trials=[]
    for row in rows:
        packet={**row['packet'],'seed':seed}
        reply=propose_packet(engine,packet)
        assert len(reply['commands'])==16 and not reply['verified']
        trials.append(dict(key=row['key'],source=row['source'],scene=row['scene'],reply=reply))
    state={k:t.detach().cpu().clone() for k,t in engine.net.state_dict().items()}
    name=folder/f'epoch-{epoch}'
    torch.save(state,name.with_suffix('.pt'))
    save(name.with_suffix('.json'),trials)
    return dict(epoch=epoch,loss=terms.sum().item(),terms=terms.tolist(),weights=digest(state))


def fit(source,seed):
    begin=perf_counter()
    folder=STAGE/f'{source}-{seed}'
    folder.mkdir(parents=True,exist_ok=True)
    line=provenance(source,seed)
    engine=ProposalEngine(device=DEVICE)
    net=engine.net
    assert digest(net.state_dict())==line['initial']
    rows=records(source,'train',seed)
    val=records(source,'validation',seed)
    groups,validation=pack(rows),pack(val)
    assert [len(b[0]) for b in groups]==[256,128]
    parity(net,validation)
    rng=np.random.default_rng(seed)
    noise=torch.Generator(device=DEVICE).manual_seed(seed)
    opt=torch.optim.AdamW(net.parameters(),lr=CONFIG['lr'],weight_decay=CONFIG['weightDecay'])
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,CONFIG['epochs'],eta_min=CONFIG['minLR'])
    history=[]
    candidates=[]
    steps=0
    for epoch in range(1,CONFIG['epochs']+1):
        net.train()
        order=[(b,i) for b in groups for i in np.split(rng.permutation(len(b[0])),len(b[0])//CONFIG['batch'])]
        rng.shuffle(order)
        costs=[]
        for b,ix in order:
            ids=torch.as_tensor(ix,device=DEVICE)
            pack_batch=[x.index_select(0,ids) for x in b]
            opt.zero_grad(set_to_none=True)
            terms=objective(net,pack_batch,latent(len(ix),noise))
            terms.sum().backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),CONFIG['clip'],error_if_nonfinite=True)
            opt.step()
            steps+=1
            costs.append(terms.detach())
        schedule.step()
        history.append(torch.stack(costs).mean(0).tolist())
        if epoch in CONFIG['validate']:
            item=validate(engine,validation,val,seed,epoch,folder)
            candidates.append(item)
            print(source,seed,epoch,'loss',round(item['loss'],5),round(perf_counter()-begin,1),flush=True)
    parity(net,validation)
    assert steps==288
    report=dict(lineage=line,history=history,steps=steps,validation=candidates,
                allocation=Counter(r['source'] for r in rows),
                positives=sum(x['pass'] for r in rows for x in r['labels']),
                seconds=perf_counter()-begin)
    save(folder/'fit.json',report)
    return report


def main():
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    start=perf_counter()
    runs=[]
    for seed in SEEDS:
        for source in (*ENGINES,'mixed'):
            runs.append(fit(source,seed))
    save(STAGE/'fits.json',dict(config=CONFIG,device=torch.cuda.get_device_name(),torch=torch.__version__,
                              runs=runs,seconds=perf_counter()-start,peakMiB=torch.cuda.max_memory_allocated()/2**20))
    print('Training complete',len(runs),round(perf_counter()-start,1),flush=True)


if __name__=='__main__':
    main()
