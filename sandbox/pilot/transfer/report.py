"""Read-only analysis, paired within target engine, task and proposal seed."""
from collections import defaultdict
from hashlib import sha256
from statistics import mean, median
import sys
import json

import numpy as np

from dataset import OUT, CACHE, ENGINES, SEEDS, check, read


def stats(trials):
    n=len(trials)
    solved=sum(t['first']>0 for t in trials)
    ms=[r['ms'] for r in trials]
    return dict(requests=n,solved=solved,success=solved/n,meanMs=mean(ms),
                medianMs=median(ms),p95Ms=float(np.percentile(ms,95)),
                solvesPerSecond=1000*solved/sum(ms),
                calls=23+solved/n,
                solvedByTotalSearchCalls={k:sum(0<t['first']<=k-t['probes'] for t in trials)
                                          for k in (8,11,15,23)})


def difference(rows,method,reference):
    clusters=defaultdict(list)
    gain=loss=0
    for row in rows:
        trials={(x['method'],x['seed']):x for x in row['trials']}
        for seed in sorted({x['seed'] for x in row['trials']}):
            a,b=trials[method,seed],trials[reference,seed]
            delta=int(a['first']>0)-int(b['first']>0)
            gain+=int(delta>0)
            loss+=int(delta<0)
            clusters[row['id']].append((100*delta,a['ms']-b['ms']))
    # Keep every placement, mirrored target, objective and model seed of a
    # source world together. Resample whole sources, never individual futures.
    totals=np.array([np.sum(x,axis=0) for x in clusters.values()])
    sizes=np.array([len(x) for x in clusters.values()])
    result=dict(gained=gain,lost=loss,worlds=len(sizes),
                difference=(totals.sum(0)/sizes.sum()).tolist())
    if len(sizes)>=8:
        ix=np.random.default_rng(4711).integers(len(sizes),size=(5000,len(sizes)))
        boot=totals[ix].sum(1)/sizes[ix].sum(1)[:,None]
        result['interval95']=np.percentile(boot,[2.5,97.5],axis=0).T.tolist()
    return result


def describe(rows,test):
    methods={name:[t for row in rows for t in row['trials'] if t['method']==name]
             for name in sorted({r['method'] for r in rows[0]['trials']})}
    pairs=[('initial','guided'),('initial','uniform')]
    target='mujoco' if rows[0]['arm']=='mujoco' else 'rapier'
    source='rapier' if target=='mujoco' else 'mujoco'
    if test:
        pairs.extend((source,r) for r in ('initial',target,'guided','mixed'))
        pairs.extend([(target,'initial'),('mixed','initial'),('mixed',target),('mixed','guided')])
    return dict(target=target,otherSource=source,
                methods={k:stats(v) for k,v in methods.items()},
                bySeed={k:[stats([t for t in v if t['seed']==s]) for s in (SEEDS if test else SEEDS[:1])]
                        for k,v in methods.items()},
                comparisons={a+'-'+b:difference(rows,a,b) for a,b in pairs},
                goals={g:{k:stats([t for row in rows if row['kind']==g for t in row['trials']
                                  if t['method']==k]) for k in methods} for g in ('hit','near','push')})


def main():
    test='--evaluate' in sys.argv
    tag='evaluation' if test else 'development'
    audit=read(CACHE/(tag+'-audit.json'))
    data=CACHE/(tag+'.json')
    assert sha256(data.read_bytes()).hexdigest()==audit['archive']
    archive=read(data)
    rows=archive['rows']
    assert audit['requests']==len(rows)==(936 if test else 168)
    assert audit['trials']==sum(len(row['trials']) for row in rows)
    assert audit['verified']==sum(t['first']>0 for row in rows for t in row['trials'])
    assert len(archive['status']['weights'])==(10 if test else 1)
    assert len(set(archive['status']['weights'].values()))==len(archive['status']['weights'])
    blocks={}
    for split,arm in sorted({(r['split'],r['arm']) for r in rows}):
        group=[r for r in rows if (r['split'],r['arm'])==(split,arm)]
        section=describe(group,test)
        blocks[split+'-'+arm]=section
        print(split,arm,[(k,s['solved'],s['requests'],round(s['meanMs'],2))
                         for k,s in section['methods'].items()])
    summary=dict(status=archive['status'],manifest=archive['manifest'],audit=audit,blocks=blocks,
                 labels=read(CACHE/'labels.json')['datasets'],agreement=check())
    dest=OUT/(tag+'.json')
    if '--check' in sys.argv:
        assert json.loads(json.dumps(summary))==read(dest)
    else:
        dest.write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
