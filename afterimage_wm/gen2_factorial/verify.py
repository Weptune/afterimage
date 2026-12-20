"""Independent checks of every paired planning decision and endpoint error."""
import gzip
import json
import hashlib
import random
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'sandbox/test-output/gen2-data-v1'
RUN=ROOT/'runs/gen2-factorial-v1'
DOC=ROOT/'docs/evidence/afterimage-gen2-factorial'


def read(path):
    return json.loads(path.read_bytes())


def forecast(name):
    with gzip.open(RUN/(name+'.forecast.gz'),'rt') as f:
        return {r['id']:(r['ade'],np.array(r['paths'])[:,-1,0]) for r in map(json.loads,f)}


def verify(cases,rows,preds):
    assert len(cases)==len(rows)
    for c,r in zip(cases,rows):
        assert c['source']==r['source'] and c['primary']==r['law']
        actual=np.array(c['truth'])[:,:,-1,0]
        pred=np.stack([preds[k][1] for k in c['ids']])
        err=np.linalg.norm(pred-actual,axis=-1)
        assert abs(err.mean()-r['fde'])<1e-9
        stable=[i for i,q in enumerate(c['checks']['query']) if q['spread']<=.1]
        if stable:
            assert abs(err[:,stable].mean()-r['stableFde'])<1e-9
        else:
            assert r['stableFde'] is None
        goal=c['checks']['goal']
        if goal is None:
            assert r['both'] is None
            continue
        chosen=np.linalg.norm(pred-goal['center'],axis=-1).argmin(axis=1)
        success=np.linalg.norm(actual[np.arange(2),chosen]-goal['center'],axis=-1)<goal['radius']
        assert r['both']==int(success.all()) and r['top1']==success.mean()


def main():
    source=RUN/'scores.json'
    scores=read(source)
    analytic=forecast('analytic')
    with gzip.open(BASE/'pilot/shared/private/b0-r0.answers.gz','rt') as f:
        cases=[c for c in map(json.loads,f) if c['cell'] in ('new-law','both')]
    assert len(cases)==60
    verify(cases,scores['analytic'],analytic)
    # The previous baseline constructed its analytic prior on CUDA. Compare
    # the CPU version used here to sub-millimetre precision.
    deltas=[]
    with (BASE/'pilot/analytic.jsonl').open() as f:
        for r in map(json.loads,f):
            if r['id'] in analytic:
                deltas.extend(np.linalg.norm(analytic[r['id']][1]-np.array(r['paths'])[:,-1,0],axis=-1))
    assert len(deltas)==960 and max(deltas)<.001
    weights=set()
    for run in scores['results']:
        record=read(DOC/(run['name']+'.json'))
        weights.add(record['weights'])
        assert run['initial']==record['initial'] and run['valid']==record['valid']
        order=[]
        for epoch in range(5//run['passes']):
            rng=random.Random(f"v2-data/3181/{epoch}")
            blocks=[(b,r) for r in range(run['passes']) for b in range(2)]
            rng.shuffle(blocks)
            for block,repeat in blocks:
                idx=[240*repeat+120*block+j for j in range(120)]
                rng.shuffle(idx)
                order.extend(idx)
        assert len(order)==1200
        assert hashlib.sha256(json.dumps(order).encode()).hexdigest()==record['order']
        model=forecast(run['name'])
        assert model.keys()==analytic.keys()
        hybrid={k:min(analytic[k],model[k],key=lambda x:x[0]) for k in analytic}
        assert sum(hybrid[k] is model[k] for k in analytic)==run['selected']
        verify(cases,run['residual'],model)
        verify(cases,run['hybrid'],hybrid)
    assert len(weights)==len(scores['results'])==40
    result=dict(runs=len(weights),pairedScores=len(cases)*(2*len(weights)+1),
                referenceEndpoints=len(deltas),maxAnalyticEndpointDifferenceM=max(deltas),
                sha256=hashlib.sha256(source.read_bytes()).hexdigest())
    (DOC/'verification.json').write_text(json.dumps(result,indent=2)+'\n')
    print('Independent checks passed',result)


if __name__=='__main__':
    main()
