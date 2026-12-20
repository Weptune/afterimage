"""Paired metrics from frozen forecasts. Choose systems before loading test goals."""
from pathlib import Path
import json
import sys

import numpy as np

from ..gen2_oracle.score import read, lines, sha, bootstrap, decision_test

ROOT=Path(__file__).resolve().parents[2]
DOC=ROOT/'docs/evidence/afterimage-gen2-scale'
ORACLE=ROOT/'docs/evidence/afterimage-gen2-oracle'
PREV=ROOT/'docs/evidence/afterimage-gen2-residual'
PLAN=read(DOC/'plan.json')
EXTRA=read(DOC/'large-plan.json')
RUN=ROOT/'runs/gen2-scale-v1'
BASE=ROOT/'sandbox/test-output'/PLAN['reference']
WIDTHS=PLAN['widths']
SEEDS=PLAN['seeds']


def load(file,keys,record=None):
    endpoints={}
    ade={}
    for row in lines(file):
        k=row['id']
        assert k not in endpoints
        endpoints[k]=[path[-1][0] for path in row['paths']]
        ade[k]=record[k]['ade'] if record is not None else row['ade']
    assert endpoints.keys()==ade.keys()==set(keys)
    return np.asarray([endpoints[k] for k in keys]),np.asarray([ade[k] for k in keys])


def experiments(complete):
    existing=read(PREV/'timing.json')
    old=read(PREV/'training.json')
    manifest=read(BASE/'test/manifest.json')
    for k,h in manifest['files'].items():
        assert sha(BASE/'test'/k)==h
    timing=read(DOC/'timing.json') if complete else read(RUN/'predictions.json')
    assert timing['source']==sha(Path(__file__).with_name('evaluate.py'))
    raw=ROOT/'runs/gen2-oracle-v1/errors.json'
    assert sha(raw)==read(ORACLE/'replay.json')['hash']
    errors=read(raw)
    keys=[r['id'] for r in lines(BASE/'test/inputs.jsonl')]
    assert len(keys)==len(set(keys))==800
    records={}
    names={'analytic':(0,0)}
    for w in WIDTHS:
        for seed in SEEDS:
            names[f'w{w}s{seed}']=(w,seed)
    if complete:
        names[f"w{EXTRA['width']}s{EXTRA['seed']}"]=(EXTRA['width'],EXTRA['seed'])
        if '--rate' in sys.argv:
            names['reducedRate']=(EXTRA['width'],EXTRA['seed'])
    labels=list(names)
    endpoints=[]
    demos=[]
    for name,(w,seed) in names.items():
        if w in (0,128):
            prior='analytic' if w==0 else f'residual{seed}'
            file=BASE/(prior+'.jsonl')
            assert sha(file)==existing['hashes'][prior]
            end,err=load(file,keys,errors[prior])
            if w:
                idx=old['names'].index(prior)
                assert sha(ROOT/'runs'/PLAN['reference']/(prior+'.pt'))==old['weights'][prior]
                records[name]=dict(train=[sum(r['train'][idx][:5]) for r in old['history']],
                                   valid=[sum(r['valid'][idx][:5]) for r in old['history']])
        else:
            reduced=name=='reducedRate'
            stem=f'w{w}s{seed}'
            run=RUN/'rate' if reduced else RUN
            doc=DOC/'rate' if reduced else DOC
            info=read(run/'large-predictions.json') if reduced else timing
            assert info['source']==timing['source']
            file=run/(stem+'.jsonl')
            assert sha(file)==info['hashes'][stem]
            end,err=load(file,keys)
            meta=read(doc/(stem+'.json'))
            config=dict(PLAN,peakLR=read(DOC/'rate-plan.json')['peakLR']) if reduced else PLAN
            assert meta['weights']==sha(run/(stem+'.pt')) and meta['plan']==config
            assert meta['seed']==seed and meta['width']==w
            for path,h in meta['hashes'].items():
                assert sha(ROOT/path)==h
            records[name]=dict(train=[sum(r['train'][:5]) for r in meta['history']],
                               valid=[sum(r['valid'][:5]) for r in meta['history']])
        endpoints.append(end)
        demos.append(err)
    assert np.isfinite(demos).all() and np.isfinite(endpoints).all()
    err=np.stack(demos,axis=-1)
    # Each column compares a single checkpoint against the training-free arm.
    pick=err<err[:,0:1]
    decisions=RUN/('selection.json' if complete else 'selection-main.json')
    decisions.write_text(json.dumps(dict(labels=labels,keys=keys,learned=pick.tolist())))
    # Only now use the sealed answers.
    rows=list(lines(BASE/'test/answers.jsonl'))
    pos={k:i for i,k in enumerate(keys)}
    order=np.array([[pos[k] for k in r['ids']] for r in rows])
    assert sorted(order.ravel())==list(range(len(keys)))
    p=np.stack(endpoints,axis=1)[order]
    truth=np.asarray([[[path[-1][0] for path in paths] for paths in r['truth']] for r in rows])
    fde=np.linalg.norm(p-truth[:,:,None],axis=-1).mean(-1)
    pick,err=pick[order],err[order]
    hit=np.zeros_like(pick)
    goals=np.asarray([bool(r['checks']['goal']) for r in rows])
    for i in np.where(goals)[0]:
        g=rows[i]['checks']['goal']
        best=np.linalg.norm(p[i]-g['center'],axis=-1).argmin(-1)
        for j,v in enumerate(g['wins']):
            hit[i,j]=np.isin(best[j],v)
    src=np.array([r['spec']['source'] for r in rows])
    law=np.array([r['spec']['law'] for r in rows])
    cell=np.array([r['spec']['cell'] for r in rows])
    raw_hits=hit.all(1)
    paired=np.where(pick,hit,hit[:,:,:1]).all(1)
    oracle=(hit|hit[:,:,:1]).all(1)
    assert np.all(~paired|oracle)
    routed_fde=np.where(pick,fde,fde[:,:,:1])
    original=read(ORACLE/'results.json')

    def summary(mask,oldref=None):
        valid=mask&goals
        base=raw_hits[valid,0]
        n=int(valid.sum())
        runs={}
        widths={}
        for i,name in enumerate(labels):
            chosen=paired[valid,i]
            r=dict(raw=int(raw_hits[valid,i].sum()),routed=int(chosen.sum()),oracle=int(oracle[valid,i].sum()),
                   gains=int((chosen&~base).sum()),losses=int((base&~chosen).sum()),
                   rawFde=float(fde[mask,:,i].mean()),routedFde=float(routed_fde[mask,:,i].mean()),
                   switched=int(pick[valid,:,i].sum()),demoError=float(err[mask,:,i].mean()))
            runs[name]=r
            if oldref and names[name][0]==128:
                prev=oldref['runs']['residual'+str(names[name][1])]
                assert (r['raw'],r['routed'],r['oracle'])==(prev['learned'],prev['replay']['solved'],prev['oracle'])
                assert abs(r['routedFde']-prev['replay']['fde'])<1.e-9
        for w in WIDTHS:
            ix=[j for j,nm in enumerate(labels) if names[nm][0]==w]
            avg={k:float(np.mean([runs[labels[j]][k] for j in ix])) for k in runs['analytic']}
            avg['perSeed']=[runs[labels[j]]['routed'] for j in ix]
            avg['decisions']=decision_test(np.stack([err[valid][...,[0,j]] for j in ix]),
                                           np.stack([hit[valid][...,[0,j]] for j in ix]))
            if oldref:
                merged=paired[valid][:,ix].mean(1)
                raw=raw_hits[valid][:,ix].mean(1)
                ref=paired[valid,1:4].mean(1)
                midpoint=paired[valid,4:7].mean(1)
                avg['change']=bootstrap(src[mask],goals[mask],
                    dict(vsAnalytic=merged-base,vs128=merged-ref,vs384=merged-midpoint,
                         rawVs128=raw-raw_hits[valid,1:4].mean(1)))
            widths[w]=avg
        return dict(pairs=int(mask.sum()),worlds=len(set(src[mask])),goals=n,runs=runs,widths=widths)
    out=dict(plan=PLAN,selectionHash=sha(decisions),training=records,
             all=summary(np.ones(len(rows),dtype=bool),original['all']),
             cells={c:summary(cell==c,original['cells'][c]) for c in sorted(set(cell))},
             bothByLaw={l:summary((cell=='both')&(law==l)) for l in sorted(set(law[cell=='both']))})
    target=DOC/'results.json' if complete else RUN/'main-results.json'
    target.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    for k,s in {**out['cells'],'all':out['all']}.items():
        print(k,'goals',s['goals'],'analytic',s['runs']['analytic']['raw'])
        for w,v in s['widths'].items():
            print(w,'raw',round(v['raw'],2),'routed',v['perSeed'],'oracle',round(v['oracle'],2),
                  'FDE',round(v['rawFde'],4),round(v['routedFde'],4))
        if complete:
            for label in labels[10:]:
                print(label,s['runs'][label])


if __name__=='__main__':
    experiments('--main' not in sys.argv)
