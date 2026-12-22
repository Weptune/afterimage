"""Fit only the proposal scorer on failed guided starts. No imported test data."""
from dataclasses import fields
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import json
import subprocess

import numpy as np
import torch
from torch.nn import functional as F

from dataset import ROOT, CACHE, OUT, SEEDS, read, prepare_packet, digest
from runner import load_arm
from afterimage_wm.gen2.proposal import Response
from afterimage_wm.gen2.planning import score_launches

CONFIG = dict(epochs=32, validate=list(range(4,33,4)), batch=32, lr=.0015, minLR=.00005,
              loss='positive list cross entropy + 0.2 binary cross entropy', clip=1.,
              optimizer='AdamW', weightDecay=.01, schedule='cosine')
DEST = ROOT/'artifacts/miss-scorer'
DEVICE = 'cuda'


def pack(split, meta):
    raw = (CACHE/f'miss-{split}.json').read_bytes()
    assert sha256(raw).hexdigest()==meta['sha256']
    rows = json.loads(raw)
    assert len(rows)==meta['miss']==len(set(r['key'] for r in rows))
    assert sum(any(r['passed']) for r in rows)==meta['solvable']
    groups=[]
    for size in (1,2):
        subset=[r for r in rows if len(r['packet']['reference'])==size]
        worlds, actions, labels, valid = [], [], [], []
        for r in subset:
            assert r['key'].startswith('miss-'+split+'-')
            assert r['stage']=='miss' and len(r['prefix'])==18 and not any(v[0] for v in r['prefix'])
            p=r['packet']
            assert p['basis']==[[1,0,0],[0,1,0],[0,0,1]] and p['stages']==1
            n=len(p['launches'])
            assert 5<=n<=96 and len(r['passed'])==n
            worlds.append(prepare_packet(p,'cpu').world)
            actions.append(F.pad(torch.tensor(p['launches']).unsqueeze(-1),(0,2,0,0,0,96-n)))
            labels.append(F.pad(torch.tensor(r['passed'],dtype=torch.float32),(0,96-n)))
            valid.append(torch.arange(96)<n)
        tensors=[torch.stack([getattr(w,f.name) for w in worlds]) for f in fields(Response)
                 if f.name!='stages']
        batch=[x.to(DEVICE) for x in [*tensors,torch.stack(actions),torch.stack(labels),torch.stack(valid)]]
        groups.append((subset,batch))
    assert sum(len(g) for g,_ in groups)==len(rows)
    return groups


def predict(net,batch):
    def one(*args):
        world=Response(*args[:-1],stages=1)
        return net.predict(world,net.context(world),args[-1])[1]
    return torch.vmap(one)(*batch[:-2])


def losses(scores,labels,valid):
    # Rank positives against other actions in this same scene. All-negative
    # banks supervise rejection only, with no artificial winner.
    target=labels/labels.sum(-1,keepdim=True).clamp_min(1)
    rank=-(F.log_softmax(scores.masked_fill(~valid,-1e9),-1)*target).sum(-1)
    bce=F.binary_cross_entropy_with_logits(scores,labels,reduction='none')
    return rank+.2*(bce*valid).sum(-1)/valid.sum(-1)


def select(scores):
    proc=subprocess.run(['node',str(Path(__file__).with_name('miss_select.mjs'))],
                        input=json.dumps(scores,allow_nan=False),text=True,capture_output=True,check=True)
    return json.loads(proc.stdout)


@torch.inference_mode()
def evaluate(engine, validation):
    net=engine.net.eval()
    mapping={}
    total=0.
    for group,batch in validation:
        pred=predict(net,batch)
        assert pred.isfinite().all()
        check=score_launches(engine,group[0]['packet'])['scores']
        torch.testing.assert_close(pred[0,:len(check)].cpu(),torch.tensor(check),rtol=1e-4,atol=2e-5)
        total+=losses(pred,*batch[-2:]).sum().item()
        for r,x in zip(group,pred.tolist(),strict=True):
            mapping[r['key']]=x[:len(r['passed'])]
    return dict(**select(mapping),loss=total/len(mapping))


def fit(seed,train,validation):
    engine=load_arm('mixed',seed,DEVICE)
    net=engine.net
    base=digest(net.state_dict())
    # The shared conditioning network, action embedding and scoring readout
    # are the existing predict() path. Never fit transport or proposal updates.
    net.transport.requires_grad_(False)
    net.update.requires_grad_(False)
    params=[p for p in net.parameters() if p.requires_grad]
    rng=np.random.default_rng(seed)
    optimizer=torch.optim.AdamW(params,lr=CONFIG['lr'],weight_decay=CONFIG['weightDecay'])
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,CONFIG['epochs'],eta_min=CONFIG['minLR'])
    before=evaluate(engine,validation)
    history,choices=[],[]
    best=selected=None
    steps=0
    for epoch in range(1,CONFIG['epochs']+1):
        net.train()
        batches=[]
        for rows,batch in train:
            order=rng.permutation(len(rows))
            for start in range(0,len(rows),CONFIG['batch']):
                batches.append((batch,order[start:start+CONFIG['batch']]))
        rng.shuffle(batches)
        costs=[]
        for b,ix in batches:
            ids=torch.as_tensor(ix,device=DEVICE)
            batch=[x.index_select(0,ids) for x in b]
            optimizer.zero_grad(set_to_none=True)
            loss=losses(predict(net,batch),*batch[-2:]).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params,CONFIG['clip'],error_if_nonfinite=True)
            optimizer.step()
            steps+=1
            costs.append(loss.detach())
        history.append(torch.stack(costs).mean().item())
        scheduler.step()
        if epoch in CONFIG['validate']:
            val=evaluate(engine,validation)
            choices.append(dict(epoch=epoch,**val,weights=digest(net.state_dict())))
            print(seed,epoch,val,flush=True)
            key=(-val['solved'],val['checks'],val['loss'],epoch)
            if best is None or key<best:
                best=key
                selected=choices[-1]
                state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
    assert digest(state)==selected['weights']!=base
    dest=DEST/f'miss-{seed}.pt'
    torch.save(state,dest.with_suffix('.tmp'))
    dest.with_suffix('.tmp').replace(dest)
    return dict(seed=seed,base=base,initial=before,steps=steps,parameters=sum(p.numel() for p in params),
                history=history,validation=choices,selected=selected)


def main():
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    DEST.mkdir(exist_ok=True,parents=True)
    start=perf_counter()
    meta=read(OUT/'miss-data.json')
    train,validation=[pack(split,meta[split]) for split in ('train','validation')]
    physical=select(None)
    print('Physical validation',physical,flush=True)
    runs=[fit(seed,train,validation) for seed in SEEDS]
    report=dict(config=CONFIG,data=meta,runs=runs,physical=physical,device=torch.cuda.get_device_name(),
                torch=torch.__version__,seconds=perf_counter()-start,peakMiB=torch.cuda.max_memory_allocated()/2**20)
    (OUT/'miss-training.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print('Selected',[(r['seed'],r['selected']['epoch'],r['selected']['solved']) for r in runs])


if __name__=='__main__':
    main()
