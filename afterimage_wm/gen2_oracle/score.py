"""Separate hindsight bounds from deployable demo-only decisions on saved forecasts."""
from pathlib import Path
import hashlib
import json
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
DOC=ROOT/'docs/evidence/afterimage-gen2-oracle'
PREV=ROOT/'docs/evidence/afterimage-gen2-residual'
RUN=ROOT/'runs/gen2-oracle-v1'


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def lines(path):
    with path.open(encoding='utf8') as stream:
        for line in stream:
            yield json.loads(line)


def selection(errors):
    """One request at a time on the final axis. Analytic always occupies index zero."""
    ade=errors['ade']
    best=ade.argmin(-1)
    return dict(replay=best,actor=errors['actor'].argmin(-1),late=errors['late'].argmin(-1),
                margin=np.where(ade.min(-1)<.8*ade[...,0],best,0))


def take(x,index):
    return np.take_along_axis(x,index[...,None],axis=-1)[...,0]


def auc(positive,negative):
    if not positive.size or not negative.size:
        return None
    s=np.sort(negative)
    return float((np.searchsorted(s,positive,'left')+np.searchsorted(s,positive,'right')).mean()/(2*len(s)))


def decision_test(errors,wins):
    # Compare analytic with one learned system on cases where exactly one wins.
    # Ranking statistic uses the signed relative decrease in replay error.
    a,b=errors[...,0],errors[...,1]
    delta=(a-b)/np.maximum(a+b,1.e-12)
    learn=wins[...,1]&~wins[...,0]
    analytic=wins[...,0]&~wins[...,1]
    n,m=int(learn.sum()),int(analytic.sum())
    tp,tn=int((learn&(delta>0)).sum()),int((analytic&(delta<=0)).sum())
    return dict(onlyLearned=n,onlyAnalytic=m,correctLearned=tp,correctAnalytic=tn,
                tiedErrors=int(((delta==0)&(learn|analytic)).sum()),
                accuracy=(tp+tn)/(n+m) if n+m else None,
                alwaysAnalytic=m/(n+m) if n+m else None,
                balanced=(tp/n+tn/m)/2 if n*m else None,auc=auc(delta[learn],delta[analytic]))


def evaluate(pool,errors,correct,fde,goals):
    err={k:v[...,pool] for k,v in errors.items()}
    choices=selection(err)
    ok=correct[goals][...,pool]
    future=fde[...,pool]
    base=ok[...,0].all(-1)
    single=ok.all(1).any(-1)
    oracle=ok.any(-1).all(-1)
    assert np.all(~base|single) and np.all(~single|oracle)
    cols={'analytic':base,'sameModel':single,'oracle':oracle,'random':ok.mean(-1).prod(-1)}
    result=dict(analytic=int(base.sum()),sameModel=int(single.sum()),oracle=int(oracle.sum()),
                random=float(cols['random'].sum()),oracleSides=int(ok.any(-1).sum()),
                fdeAnalytic=float(future[...,0].mean()),fdeOracle=float(future.min(-1).mean()))
    # This hindsight diagnostic minimizes mean error over eight alternatives,
    # which need not choose the right top action for an individual target.
    result['futureErrorPicker']=int(take(ok,future[goals].argmin(-1)).all(-1).sum())
    for key,pick in choices.items():
        chosen=take(ok,pick[goals])
        paired=chosen.all(-1)
        assert np.all(~paired|oracle)
        cols[key]=paired
        cols[key+'Gains']=paired&~base
        cols[key+'Losses']=base&~paired
        result[key]=dict(solved=int(paired.sum()),gains=int(cols[key+'Gains'].sum()),
                         losses=int(cols[key+'Losses'].sum()),sides=int(chosen.sum()),
                         switched=int((pick[goals]!=0).sum()),fde=float(take(future,pick).mean()))
    if len(pool)==2:
        result['learned']=int(ok[...,1].all(-1).sum())
        result['decisions']=decision_test(err['ade'][goals],ok)
        # Omit numerically identical forecasts for the endpoint accuracy diagnostic.
        a,b=future[...,0],future[...,1]
        mask=np.abs(a-b)>1.e-6
        result['futureErrorTest']=dict(different=int(mask.sum()),correct=int((((b<a)==(choices['replay']==1))&mask).sum()),
                                       alwaysAnalytic=int(((a<b)&mask).sum()))
    return result,cols


def bootstrap(sources,goals,delta):
    _,ids=np.unique(sources,return_inverse=True)
    counts=np.bincount(ids,weights=goals.astype(float))
    rng=np.random.default_rng(41905)
    ids_draw=rng.integers(0,len(counts),(5000,len(counts)))
    def stats(d):
        summed=np.bincount(ids[goals],weights=d.astype(float),minlength=len(counts))
        den=counts[ids_draw].sum(1)
        valid=den>0
        samples=summed[ids_draw].sum(1)[valid]/den[valid]
        return dict(mean=float(d.mean()),interval=np.quantile(samples,[.025,.975]).tolist())
    return {k:stats(v) for k,v in delta.items()}


def main():
    record=read(DOC/'replay.json')
    plan=read(DOC/'plan.json')
    assert plan==record['plan'] and sha(RUN/'errors.json')==record['hash']
    assert record['source']==sha(Path(__file__).with_name('replay.py'))
    names=plan['models']
    timing=read(PREV/'timing.json')
    assert timing['weights']==record['weights'] and names==timing['arms']
    base=ROOT/'sandbox/test-output'/plan['source']
    manifest=read(base/'test/manifest.json')
    for k,v in manifest['files'].items():
        assert sha(base/'test'/k)==v
    raw=read(RUN/'errors.json')
    ids=[r['id'] for r in lines(base/'test/inputs.jsonl')]
    assert len(ids)==len(set(ids))==800
    assert all(set(raw[n])==set(ids) for n in names)
    # Selection has no access to objectives, law, world ID, future errors, or other clips.
    errors={k:np.array([[raw[n][i][k] for n in names] for i in ids]) for k in ['ade','actor','late']}
    pools={name:[0,j] for j,name in enumerate(names) if j}
    pools['allSeven']=list(range(len(names)))
    selected={name:{k:v.tolist() for k,v in selection({m:a[:,ix] for m,a in errors.items()}).items()}
              for name,ix in pools.items()}
    (RUN/'decisions.json').write_text(json.dumps(dict(ids=ids,pools=pools,choices=selected)))
    # Only below this boundary load answers and the saved branch forecasts.
    rows=list(lines(base/'test/answers.jsonl'))
    pos={k:i for i,k in enumerate(ids)}
    order=np.array([[pos[k] for k in r['ids']] for r in rows])
    assert sorted(order.ravel())==list(range(len(ids)))
    errors={k:v[order] for k,v in errors.items()}
    endpoints=[]
    for name in names:
        file=base/(name+'.jsonl')
        assert sha(file)==timing['hashes'][name]
        pred={q['id']:[p[-1][0] for p in q['paths']] for q in lines(file)}
        endpoints.append(np.array([pred[k] for k in ids])[order])
    forecast=np.stack(endpoints,axis=2)
    assert forecast.shape==(400,2,7,8,3)
    truth=np.array([[[path[-1][0] for path in paths] for paths in r['truth']] for r in rows])
    fde=np.linalg.norm(forecast-truth[:,:,None],axis=-1).mean(-1)
    correct=np.zeros(fde.shape,dtype=bool)
    goals=np.array([bool(r['checks']['goal']) for r in rows])
    for i in np.where(goals)[0]:
        g=rows[i]['checks']['goal']
        a=np.linalg.norm(forecast[i]-g['center'],axis=-1).argmin(-1)
        for j,w in enumerate(g['wins']):
            correct[i,j]=np.isin(a[j],w)
    sources=np.array([r['spec']['source'] for r in rows])
    cells=np.array([r['spec']['cell'] for r in rows])
    laws=np.array([r['spec']['law'] for r in rows])
    previous=read(PREV/'results.json')

    def summarize(mask,ref=None):
        g=goals[mask]
        err={k:v[mask] for k,v in errors.items()}
        result=dict(goals=int(g.sum()),pairs=int(mask.sum()),worlds=len(set(sources[mask])),runs={},summary={})
        if ref:
            assert ref['goals']==result['goals']
            for j,n in enumerate(names):
                old=ref['runs'][n]
                assert round(old['solved'])==correct[mask&goals,:,j].all(-1).sum()
                assert abs(old['fde']-fde[mask,:,j].mean())<1.e-9
                assert abs(old['top1']-correct[mask&goals,:,j].mean())<1.e-9
        allcols={}
        for n,pool in pools.items():
            result['runs'][n],allcols[n]=evaluate(pool,err,correct[mask],fde[mask],g)
            for name,index in selected[n].items():
                assert np.array_equal(np.array(index)[order][mask],
                     selection({k:v[...,pool] for k,v in err.items()})[name])
        for label in ['residual','counterfactual','allSeven']:
            subset=[k for k in pools if k.startswith(label)]
            cols={k:np.mean([allcols[n][k] for n in subset],axis=0) for k in allcols[subset[0]]}
            s=dict(meanCounts={k:float(v.sum()) for k,v in cols.items()})
            s['fde']={k:float(np.mean([result['runs'][n][k]['fde'] for n in subset]))
                      for k in ('replay','actor','late','margin')}
            s['fdeOracle']=float(np.mean([result['runs'][n]['fdeOracle'] for n in subset]))
            s['fdeAnalytic']=result['runs'][subset[0]]['fdeAnalytic']
            if label!='allSeven':
                ix=[pools[n] for n in subset]
                s['decisions']=decision_test(np.stack([err['ade'][g][...,p] for p in ix]),
                                              np.stack([correct[mask][g][...,p] for p in ix]))
                s['futureErrorTest']={k:sum(result['runs'][n]['futureErrorTest'][k] for n in subset)
                                    for k in ['different','correct','alwaysAnalytic']}
            if ref:
                # Include layouts with zero certified goals in resampling.
                deltas={k:cols[k]-cols['analytic'] for k in ['sameModel','oracle','replay','margin','actor','late']}
                s['pairedChange']=bootstrap(sources[mask],g,deltas)
            result['summary'][label]=s
        return result
    out=dict(all=summarize(np.ones(len(rows),dtype=bool),previous['all']),
             cells={k:summarize(cells==k,ref) for k,ref in previous['cells'].items()},
             bothByLaw={k:summarize((cells=='both')&(laws==k)) for k in sorted(set(laws[cells=='both']))})
    out['decisionsHash']=sha(RUN/'decisions.json')
    (DOC/'results.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    for label,s in out['cells']['both']['summary'].items():
        print(label,s['meanCounts'])


if __name__=='__main__':
    main()
