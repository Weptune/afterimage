"""Blind scoring API and world-clustered evaluation of a submitted ranking."""
import importlib
from collections import Counter,defaultdict
from pathlib import Path
import json
import sys
import numpy as np
from protocol import OUT, GOALS, SPLITS
from build import verify, lines, encode

def predict(public_dir,predictor,dest):
    # Scorers are given numbers only. The callable never receives group IDs.
    with Path(dest).open('x') as f:
        for path in sorted(Path(public_dir).glob('*.gz')):
            stream=lines(path)
            world=next(stream)
            for row in stream:
                x=encode(world,row['packet'])
                n=len(x['goals'])
                scores=np.asarray(predictor(x),float)
                if scores.shape!=(n,12) or not np.isfinite(scores).all():
                    raise ValueError('Expected one finite score per objective and action')
                f.write(json.dumps(dict(id=row['id'],scores=scores.tolist()))+'\n')

def labels(split):
    manifest=verify(split)
    for token,_,_ in manifest['worlds']:
        yield from lines(OUT/'private'/split/(token+'.gz'))

def quality(cost,score):
    # Ignore differences below 1 cm or 1 cm/s. Ties inside this tolerance
    # are accepted as equally good. Binary event tasks use exact outcomes.
    lo,hi=cost.min(),cost.max()
    if hi-lo<=.01:return None
    ordered=cost[np.argsort(-score,kind='stable')]
    return [float(ordered[0]<=lo+.01),float(ordered[:3].min()<=lo+.01),
            float((ordered[0]-lo)/(hi-lo)),float(((cost-lo)/(hi-lo)).mean())]

def read_submission(path):
    preds={}
    with Path(path).open() as f:
        for line in f:
            r=json.loads(line)
            assert r['id'] not in preds
            preds[r['id']]=np.asarray(r['scores'],float)
    return preds

def evaluate(split,paths):
    assert 1<=len(paths)<=2
    predictions=[read_submission(p) for p in paths]
    counts=Counter()
    groups=defaultdict(lambda:defaultdict(list))
    twins={}
    contrast=defaultdict(list)
    for r in labels(split):
        scores=[p.pop(r['id']) for p in predictions]
        costs=np.array(r['cost'])
        assert all(s.shape==costs.shape and np.isfinite(s).all() for s in scores)
        for i,k in enumerate(r['rules']):
            cell='/'.join([r['engine'],r['environment'],r['mechanism'],'known' if k in GOALS[0] else 'new'])
            keys=['overall',cell,'goal/'+k,'family/'+r['family']]
            data=[quality(costs[i],s[i]) for s in scores]
            # Both demonstrations have the same starting state, goal and menu.
            # A fixed choice cannot solve both sides of a disjoint optimum.
            pair=(r['source'],r['start'],r['mechanism'],k)
            best=costs[i]<=costs[i].min()+.01
            chosen=np.array([np.argmax(s[i]) for s in scores])
            if r['twin']==0:
                twins[pair]=best,chosen
            else:
                old,idx=twins.pop(pair)
                if not (old&best).any():
                    for name in keys:
                        contrast[name].append(np.stack((idx!=chosen,old[idx]&best[chosen]),axis=-1))
            for name in keys:
                counts[name]+=1
                if data[0] is not None:groups[name][r['source']].append(data)
    assert not twins and all(not p for p in predictions)
    result={}
    for key,n in sorted(counts.items()):
        g=groups[key]
        summary=result[key]=dict(requests=n,informative=sum(map(len,g.values())),worlds=len(g))
        summary['conflictingPairs']=len(contrast[key])
        if contrast[key]:
            summary['switchAndBothCorrectRates']=np.mean(contrast[key],axis=0).tolist()
        if not g:continue
        means=np.array([np.mean(rows,0) for rows in g.values()])
        stats=means.mean(0)
        summary['worldMeans']=stats.tolist()
        if len(paths)==2:
            delta=means[:,0]-means[:,1]
            summary['firstMinusSecond']=delta.mean(0).tolist()
            if len(g)>1:
                rng=np.random.default_rng(217)
                samples=delta[rng.integers(0,len(g),(5000,len(g)))].mean(1)
                summary['interval95']=np.percentile(samples,[2.5,97.5],axis=0).T.tolist()
    return dict(metrics=['top1','top3','normalizedRegret','uniformExpectedRegret'],groups=result)

def dry_run(x):
    # Smoke-test only. Prefer small commands for every goal.
    return np.tile(-np.linalg.norm(x['actions'][:,:,2:],axis=(1,2)),(len(x['goals']),1))

if __name__=='__main__':
    mode,split,*args=sys.argv[1:]
    assert split in SPLITS
    if mode=='predict':
        name,attr=args[0].split(':')
        predict(OUT/'public'/split,getattr(importlib.import_module(name),attr),args[1])
    elif mode=='evaluate':
        print(json.dumps(evaluate(split,args),indent=2))
    else:raise ValueError('Expected predict or evaluate')
