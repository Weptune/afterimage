"""Warm, sequential end-to-end timing on a horizon-balanced public development subset."""
import json
import sys
from time import perf_counter
from collections import Counter
import numpy as np
import torch

from baselines import Motor,Rapier,weights,CACHE,PUBLIC,calibrate
from build import lines,filehash
from protocol import OUT,EVIDENCE,jobs,digest
from goal_select import ARMS,SIGNAL,measure
from goal_predictions import DEST
from evaluate import read_submission
from objectives import costs

METHODS=('hybrid','goal','two','trustGoal')
TIMING=EVIDENCE/'goal-timing.json'
SEED=16825

def predict(engine,name,world,row,method):
    # No access to recorded model outputs or outcomes. Roll out only the menus needed.
    programs,losses,replays,_=calibrate(engine,world,row)
    p=row['packet']
    goals=p['goals']
    moving=[i for i,b in enumerate(world['bodies']) if b['dynamic']]
    base=np.array([losses[k] for k in ARMS])
    original=int(base.argmin())
    def normalize(x):return x/max(x.mean(),1e-12)
    evidence=np.tile(normalize(base),(len(goals),1))
    if method in ('goal','trustGoal'):
        errors=measure(p['observations'],replays,moving,p['seconds'],goals)
        for j,g in enumerate(goals):
            k=g['kind']
            feature=SIGNAL.get(k)
            if feature:
                values=errors[k if feature=='velocity' else feature]
                evidence[j]+=normalize(values.mean(1))
    if method in ('goal','hybrid'):
        chosen=[min(range(3),key=lambda i:(v[i],base[i],i)) for v in evidence]
        active=sorted(set(chosen))
    else:active=list(np.argsort(base,kind='stable')[:2]) if method=='two' else list(range(3))
    forecasts={}
    for model in active:
        paths=engine.roll(p['candidates'],programs[ARMS[model]])
        forecasts[model]=-costs(dict(engine=name),
            dict(tests=paths,demos=p['observations'],seconds=p['seconds']),goals,moving)
    if method in ('two','trustGoal'):
        chosen=[]
        for i,v in enumerate(evidence):
            scores=np.array([forecasts[m][i] for m in active])
            gap=scores.max(1,keepdims=True)-scores
            scale=gap.max(1,keepdims=True)
            regrets=np.divide(gap,scale,out=np.zeros_like(gap),where=scale>.01)
            w=1/np.maximum(v[active],1e-12)
            risk=(w/w.sum())@regrets
            chosen.append(min(active,key=lambda m:(risk[forecasts[m][i].argmax()],m!=original,base[m],m)))
    return np.stack([forecasts[m][i] for i,m in enumerate(chosen)]),len(active)

def samples(name,manifest):
    rng=np.random.default_rng(SEED)
    for job in jobs('development'):
        if job['engine']!=name:continue
        key=digest(job['source']+'/scene')
        path=PUBLIC/(key+'.gz')
        assert filehash(path)==manifest['files'][key][0]
        stream=lines(path)
        world=next(stream)
        rows=list(stream)
        for horizon in (1.5,3,5,10):
            possible=[r for r in rows if r['packet']['seconds']==horizon]
            yield key,world,possible[rng.integers(len(possible))]

def summary(rows):
    out={}
    for name in ('rapier','mujoco'):
        subset=[r for r in rows if r['engine']==name]
        assert Counter(x['seconds'] for x in subset)=={h:14 if name=='rapier' else 10 for h in (1.5,3,5,10)}
        results={}
        for m in METHODS:
            times=np.array([r['ms'][m] for r in subset])
            delta=times-[r['ms']['hybrid'] for r in subset]
            assert np.isfinite(times).all() and min(times)>0
            results[m]=dict(medianMs=float(np.median(times)),p90Ms=float(np.percentile(times,90)),
                medianExtraMs=float(np.median(delta)),menus=sum(r['menus'][m] for r in subset),
                horizons={str(h):float(np.median([x['ms'][m] for x in subset if x['seconds']==h]))
                          for h in (1.5,3,5,10)})
        out[name]=results
    return out

@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    expected={m:read_submission(DEST/(m+'.jsonl')) for m in METHODS}
    rows=[]
    for name in ('rapier','mujoco'):
        engine=Rapier() if name=='rapier' else Motor()
        manifest=json.loads((CACHE/name/'runs.json').read_bytes())
        try:
            def verify():
                assert all(not net.training and not any(p.requires_grad for p in net.parameters())
                           for net in engine.models.values())
                assert manifest['weights']=={k:weights(net.state_dict()) for k,net in engine.models.items()}
            verify()
            rng=np.random.default_rng(SEED)
            for j,(key,world,r) in enumerate(samples(name,manifest)):
                if j==0:
                    for method in METHODS:predict(engine,name,world,r,method)
                order=rng.permutation(METHODS).tolist()
                record=dict(engine=name,key=key,id=r['id'],seconds=r['packet']['seconds'],order=order,ms={},menus={})
                for method in order:
                    torch.cuda.synchronize()
                    start=perf_counter()
                    scores,n=predict(engine,name,world,r,method)
                    torch.cuda.synchronize()
                    record['ms'][method]=1000*(perf_counter()-start)
                    record['menus'][method]=n
                    np.testing.assert_array_equal(scores,expected[method][r['id']])
                rows.append(record)
                if j%4==3:print(name,j+1,flush=True)
            verify()
        finally:engine.close()
    output=dict(device=torch.cuda.get_device_name(),seed=SEED,split='development',
                submissions={m:filehash(DEST/(m+'.jsonl')) for m in METHODS},summary=summary(rows),rows=rows)
    TIMING.write_text(json.dumps(output,allow_nan=False,indent=2)+'\n')
    print(output['summary'])

if __name__=='__main__':
    if '--check' in sys.argv:
        data=json.loads(TIMING.read_bytes())
        assert data['summary']==summary(data['rows'])
        assert data['submissions']=={m:filehash(DEST/(m+'.jsonl')) for m in METHODS}
        assert len({r['id'] for r in data['rows']})==len(data['rows'])
        print('Timing report, sampled IDs and submission hashes verified.')
    else:main()
