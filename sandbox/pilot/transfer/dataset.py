"""Offline source-specific examples. No optimizer and no read path for test labels."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from afterimage_wm.gen2.planning import ProposalEngine, prepare_packet, generate
from afterimage_wm.gen2.proposal import proposal_losses
from afterimage_wm.gen2_live.checkpoint import digest

CACHE=ROOT/'sandbox/test-output/transfer'
OUT=ROOT/'docs/evidence/afterimage-cross-engine'
ENGINES=('mujoco','rapier')
SEEDS=(12071,22147,33113)
SIZES={'train':384,'validation':48}


def read(path):
    return json.loads(path.read_bytes())


def names(source):
    if source not in (*ENGINES,'mixed'):
        raise ValueError('Unknown training source')
    return ENGINES if source=='mixed' else (source,)


def provenance(source,seed):
    assert seed in SEEDS
    meta=read(CACHE/'labels.json')
    # Bind the exact source examples, selection set and initialization to each run.
    return dict(source=source,seed=seed,version=1,initial=meta['runtime']['weights']['initial'],
                manifest=sha256((OUT/'manifest.json').read_bytes()).hexdigest(),
                data={s:{e:meta['datasets'][s][e]['sha256'] for e in names(source)} for s in SIZES},
                allocation='one-engine-per-request-v1',examples=SIZES,actionsPerRequest=32)


def records(source,split,seed):
    if split not in SIZES:
        raise ValueError('Only training and validation examples are available.')
    manifest=read(OUT/'manifest.json')
    allowed={w['id'] for w in manifest['worlds'] if w['split']==split}
    data={}
    for name,signature in provenance(source,seed)['data'][split].items():
        raw=(CACHE/f'{split}-{name}.json').read_bytes()
        assert sha256(raw).hexdigest()==signature
        data[name]=json.loads(raw)
        assert len(data[name])==SIZES[split]
    rows=[]
    for i in range(SIZES[split]):
        # Alternate motion signs within each geometry. Flip assignment across
        # geometries of the same kind and across seeds. Never double data volume.
        name=source
        if name=='mixed':
            name=ENGINES[(i//3+i//24+SEEDS.index(seed))%2]
        row=data[name][i]
        assert row['source']==name and row['key'].split('/')[0] in allowed
        assert len(row['commands'])==len(row['labels'])==32
        rows.append(row)
    assert len({r['key'] for r in rows})==len(rows)
    if source=='mixed':
        assert Counter(r['source'] for r in rows)=={n:len(rows)//2 for n in ENGINES}
    return rows


def example(row,device):
    """Return label-free proposal input first. Supervision stays in a separate tuple."""
    p=prepare_packet(row['packet'],device)
    assert p.probes==7 and p.world.stages==1
    # Identity basis. Unused motor stages must remain zero for single launches.
    controls=torch.tensor(row['commands'],dtype=torch.float32,device=device)
    coeff=torch.nn.functional.pad(controls.unsqueeze(-1),(0,2))
    obs=torch.tensor([x['errors'] for x in row['labels']],dtype=torch.float32,device=device)
    passed=torch.tensor([x['pass'] for x in row['labels']],dtype=torch.bool,device=device)
    assert coeff.shape==(32,3,3) and controls.abs().max()<=1 and obs.isfinite().all()
    return p,(coeff,obs,passed)


@torch.inference_mode()
def check():
    torch.set_num_threads(1)
    engine=ProposalEngine(device='cuda' if torch.cuda.is_available() else 'cpu')
    initial=digest(engine.net.state_dict())
    assert initial==read(CACHE/'labels.json')['runtime']['weights']['initial']
    summary={}
    seen=set()
    for split in SIZES:
        a,b=[records(src,split,SEEDS[0]) for src in ENGINES]
        for seed in SEEDS:
            mixed=records('mixed',split,seed)
            assert all(z==x or z==y for x,y,z in zip(a,b,mixed,strict=True))
        counts=Counter()
        for x,y in zip(a,b,strict=True):
            assert x['scene']==y['scene'] and x['key']==y['key'] and x['commands']==y['commands']
            assert x['scene'] not in seen
            seen.add(x['scene'])
            for p,q in zip(x['labels'],y['labels'],strict=True):
                counts['both' if p['pass'] and q['pass'] else 'mujocoOnly' if p['pass'] else
                       'rapierOnly' if q['pass'] else 'neither']+=1
        summary[split]=dict(counts)
        for src,rows in zip(ENGINES,(a,b)):
            positive=Counter()
            for r in rows:
                positive[r['key'].split('/')[-1]]+=sum(t['pass'] for t in r['labels'])
            summary[split][src]=dict(positive)
            assert min(positive.values())>0
            for kind in ('hit','near','push'):
                for hit in (True,False):
                    row=next(r for r in rows if r['key'].endswith(kind) and any(t['pass'] for t in r['labels'])==hit)
                    p,labels=example(row,engine.device)
                    bank=generate(engine.net,p,128)
                    assert bank.controls[:,1:].count_nonzero()==0
                    assert all(v.isfinite() for v in proposal_losses(engine.net,p.world,bank,*labels).values())
    for bad in ('imported','paired','preview'):
        try:
            records('mixed',bad,SEEDS[0])
        except ValueError:
            continue
        raise AssertionError('Held-out labels exposed')
    assert initial==digest(engine.net.state_dict())
    print(summary)
    return summary


if __name__=='__main__':
    check()
