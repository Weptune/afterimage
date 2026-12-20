"""Integrity-checked streaming of paired supervision and label-free V2 requests."""
import gzip
import hashlib
import json
from pathlib import Path
import random

BASE=Path(__file__).resolve().parents[2]/'sandbox/test-output/gen2-data-v1'


def manifest(directory):
    record=json.loads((directory/'manifest.json').read_bytes())
    if record['config']['version']!='v2-data-1':
        raise ValueError('Unrecognized generator version')
    return record


def shard(directory,entry,key):
    info=entry['files'][key]
    file=directory/key
    if hashlib.sha256(file.read_bytes()).hexdigest()!=info['sha256']:
        raise ValueError(f'Changed or incomplete shard {file}')
    count=0
    with gzip.open(file,'rt',encoding='utf8') as stream:
        for line in stream:
            count+=1
            yield json.loads(line)
    if count!=info['records']:
        raise ValueError(f'Record count mismatch {file}')


def examples(split,layouts,d=24,p=0,passes=1,*,root=BASE,order_seed=None,epoch=0):
    """Select only the requested prefix. A shuffled pass covers each row once."""
    if split not in ('train','valid') or (split=='valid' and passes!=1):
        raise ValueError('Only fitting data can supply supervision')
    directory=Path(root)/split/f'd{d}p{p}'
    record=manifest(directory)
    cfg=record['config']
    if (cfg['split'],cfg['d'],cfg['p'])!=(split,d,p):
        raise ValueError('Wrong bank')
    size=cfg['size']
    if layouts<1 or layouts%size or passes<1:
        raise ValueError('Use positive whole layout blocks and intervention passes')
    keys=[f'b{b}-r{r}' for r in range(passes) for b in range(layouts//size)]
    if not set(keys).issubset(record['blocks']):
        raise ValueError('Generate all blocks of the requested prefix first')
    rng=random.Random(f'v2-data/{order_seed}/{epoch}')
    if order_seed is not None:
        rng.shuffle(keys)
    for key in keys:
        block=record['blocks'][key]
        rows=shard(directory,block,'examples/'+key+'.jsonl.gz')
        if order_seed is not None:
            # Bound memory to one layout block even for the full bank.
            rows=list(rows)
            rng.shuffle(rows)
        yield from rows


def draws(job,*,root=BASE):
    """Fixed update budget. Identical scheduling across widths and rosters."""
    if (job['clipsPerUpdate']!=20 or job['prefix']!=job['layouts']*job['passes']
            or job['prefix']<=0 or job['updates']<=0 or job['updates']%job['prefix']
            or job['uniqueClips']!=20*job['prefix'] or job['bank']!=f"d{job['d']}p{job['p']}"):
        raise ValueError('Inconsistent design')
    for epoch in range(job['updates']//job['prefix']):
        yield from examples('train',job['layouts'],job['d'],job['p'],job['passes'],
                            root=root,order_seed=job['orderSeed'],epoch=epoch)


def requests(split='pilot',*,root=BASE):
    """No reads of the private answer shards. Resolve one block at a time."""
    if split not in ('pilot','test'):
        raise ValueError('Public evaluation split required')
    directory=Path(root)/split/'shared'
    record=manifest(directory)
    if record['config']['split']!=split:
        raise ValueError('Wrong panel')
    for block in record['blocks'].values():
        key=block['key']
        worlds={r['id']:r['world'] for r in shard(directory,block,'public/'+key+'.worlds.gz')}
        rows=shard(directory,block,'public/'+key+'.requests.gz')
        for row in sorted(rows,key=lambda r:r['world']):
            if (set(row)!={'id','world','frames','fps','actions','calibration'}
                    or set(row['calibration'])!={'plan','trajectory'}):
                raise ValueError('Non-public field in request')
            row['world']=worlds[row['world']]
            yield row.pop('id'),row


def tensors(row,device='cpu'):
    """Frame-aligned data for V2. Only inputs go to the conditioning network."""
    import torch
    from ..gen2.scene import encode_world,impulses
    graph=encode_world(row['world'],device)
    pairs=row['pairs']
    twins=[t for pair in pairs for t in pair['twins']]
    to=graph.start.new_tensor
    paired=lambda name:to([pair[name] for pair in pairs]).repeat_interleave(2,dim=0)
    states=paired('states')
    props=graph.properties.expand(len(twins),-1,-1).clone()
    props[:,0]=to([t['properties'] for t in twins])
    plans=impulses([pair['plan'] for pair in pairs],graph).repeat_interleave(2,dim=0)
    alternatives=impulses([plan for pair in pairs for plan in pair['actions']],graph)
    alternatives=alternatives.unflatten(0,(len(pairs),8)).repeat_interleave(2,dim=0)
    observed=to([t['trajectory'] for t in twins])
    inputs=dict(observed=observed,reference=paired('reference'),commands=plans)
    targets=dict(properties=props,gravity=to([t['gravity'] for t in twins]),
                 actor_states=states,actor_field=to([t['targets'] for t in twins]),
                 query_commands=alternatives,actor_endpoints=to([t['ends'] for t in twins]))
    return graph,inputs,targets
