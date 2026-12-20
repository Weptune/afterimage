"""Independent NumPy verification of both targets and every replay choice."""
import gzip
import hashlib
import json
import random
import sys
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
DOC=ROOT/'docs/evidence/afterimage-gen2-swaps'
RUN=ROOT/'runs/gen2-swaps-v1'
PLAN=json.loads((DOC/'plan.json').read_bytes())


def predictions(name):
    with gzip.open(RUN/(name+'.forecast.gz'),'rt') as f:
        return {r['id']:(r['ade'],np.array(r['paths'])[:,-1,0]) for r in map(json.loads,f)}


def nearest(truth,checks):
    if checks['demoGap']<.05:
        return None
    spread=np.array([q['spread'] for q in checks['query']])
    mids=((truth[0,:,None]+truth[1,None,:])/2).reshape(64,3)
    dist=np.linalg.norm(truth[None]-mids[:,None,None],axis=-1)
    best=dist.argmin(axis=-1)
    margins=dist-spread
    for side in range(2):
        margins[np.arange(len(best)),side,best[:,side]]=np.inf
    high=np.take_along_axis(dist+spread,best[:,:,None],axis=2).squeeze(-1)
    bounds=(margins.min(axis=2)-high).min(axis=1)
    bounds[best[:,0]==best[:,1]]=-np.inf
    i=bounds.argmax()
    return (mids[i],best[i]) if bounds[i]>=.02 else None


def check(scores,answers,forecasts,ranks):
    assert len(scores)==len(answers)
    for row,a,rank in zip(scores,answers,ranks):
        assert all(row[k]==a[k] for k in ['index','primary','family','cell'])
        pred=np.stack([forecasts[key][1] for key in a['ids']])
        true=np.array(a['truth'])[:,:,-1,0]
        err=np.linalg.norm(pred-true,axis=-1)
        assert abs(err.mean()-row['fde'])<1e-9
        stable=[q['spread']<=.1 for q in a['checks']['query']]
        if any(stable):
            assert abs(err[:,stable].mean()-row['stableFde'])<1e-9
        else:
            assert row['stableFde'] is None
        if rank is not None:
            chosen=np.linalg.norm(pred-rank[0],axis=-1).argmin(axis=1)
            assert int(np.array_equal(chosen,rank[1]))==row['nearest']
        else:
            assert row['nearest'] is None
        goal=a['checks']['goal']
        if goal:
            chosen=np.linalg.norm(pred-goal['center'],axis=-1).argmin(axis=1)
            won=np.linalg.norm(true[np.arange(2),chosen]-goal['center'],axis=-1)<goal['radius']
            assert row['both']==int(won.all()) and row['top1']==won.mean()
        else:
            assert row['both'] is None


def main():
    answers=json.load(gzip.open(RUN/'private.gz'))
    base=predictions('analytic')
    ranks=[nearest(np.array(a['truth'])[:,:,-1,0],a['checks']) for a in answers]
    report={}
    partial='--partial' in sys.argv
    for seed in [PLAN['seed']]+([PLAN['replicate']] if '--repeat' in sys.argv else []):
        data=json.loads((RUN/(('interim' if partial else 'scores')+str(seed)+'.json')).read_bytes())
        check(data['analytic'],answers,base,ranks)
        order=[]
        for epoch in range(5):
            rng=random.Random(f'v2-data/{seed}/{epoch}')
            blocks=[0,1]
            rng.shuffle(blocks)
            for b in blocks:
                indices=list(range(120*b,120*b+120))
                rng.shuffle(indices)
                order.extend(indices)
        for row in data['rows']:
            trial=json.loads((DOC/(row['name']+'.json')).read_bytes())
            assert trial['order']==hashlib.sha256(json.dumps(order).encode()).hexdigest()
            alt=predictions(row['name'])
            assert alt.keys()==base.keys()
            chosen={key:min(base[key],alt[key],key=lambda r:r[0]) for key in base}
            check(row['residual'],answers,alt,ranks)
            check(row['hybrid'],answers,chosen,ranks)
        report[seed]=dict(runs=len(data['rows']),pairScores=len(answers)*(1+2*len(data['rows'])),
                          freshBungeeNearest=sum(r is not None and a['index']>=10 and a['primary']=='bungee'
                                                 for a,r in zip(answers,ranks)))
    print(report)
    if not partial:
        (DOC/'verified.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    main()
