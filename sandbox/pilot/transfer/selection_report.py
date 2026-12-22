"""Paired, whole-world inference for the frozen selection experiment."""
from collections import Counter
from hashlib import sha256
from statistics import mean,median
import json
import sys
import numpy as np

from guided_report import CACHE,OUT,metrics

def control(rows,indices,archive,seeds):
    raw=(CACHE/'selection-control.json').read_bytes()
    log=json.loads(raw)
    assert log['archive']==archive
    check=json.loads((CACHE/'selection-control-audit.json').read_bytes())
    # panel.write pretty prints JSON. Hash the compact representation used by
    # the JS verifier, retaining the original number formatting.
    import re
    compact=re.sub(rb'\s+',b'',raw)
    assert sha256(compact).hexdigest()==check['hash']
    draws,observed,results,wins={},{},{},{}
    for m in log['methods']:
        group=[]
        for r,entry in zip(rows,log['rows'],strict=True):
            assert r['key']==entry['key']
            for seed in seeds:
                cost=entry['prefixMs']
                ok=r['prefix'][-1][1]
                if not ok:
                    trial,=[t for t in entry['trials'] if t['seed']==seed and t['method']==m]
                    ok=trial['checked'][-1][1]
                    cost+=trial['ms']
                    assert len(trial['checked'])<=5 and (ok or len(trial['checked'])==5)
                group.append([1,int(ok),cost])
        totals=np.array(group).reshape(23,36,3).sum(1)
        observed[m]=metrics(totals.sum(0))
        draws[m]=metrics(totals[indices].sum(1))
        wins[m]=np.array(group)[:,1].astype(int)
        results[m]=dict(solved=int(wins[m].sum()),meanMs=float(observed[m][1]),
                        solvesPerSecond=float(observed[m][2]))
        print('Control',m,results[m])
    pairs={}
    for a,b in [('physical','command'),('physicalCommand','command'),('physicalOutcome','command'),
                ('physicalOutcome','physical'),('physicalOutcome','physicalCommand'),
                ('fusedOutcome','physical'),('fusedOutcome','physicalOutcome')]:
        delta=observed[a]-observed[b]
        ci=np.percentile(draws[a]-draws[b],[2.5,97.5],axis=0).T
        changes=wins[a]-wins[b]
        pairs[a+' vs '+b]=dict(gained=int(sum(changes>0)),lost=int(sum(changes<0)),
            points=dict(delta=float(delta[0]),interval95=ci[0].tolist()),
            solvesPerSecond=dict(delta=float(delta[2]),interval95=ci[2].tolist()))
    return dict(hash=check['hash'],results=results,comparisons=pairs)

def build():
    raw=(CACHE/'selection-timed.json').read_bytes()
    audit=json.loads((CACHE/'selection-audit.json').read_bytes())
    assert sha256(raw).hexdigest()==audit['archive']
    data=json.loads(raw)
    meta,rows=data['meta'],data['rows']
    sources,strategies,seeds=meta['sources'],meta['strategies'],meta['seeds']
    worlds=[w[0] for w in meta['worlds']]
    old=json.loads((OUT/'diversity-evaluation.json').read_bytes())
    assert meta['status']==old['meta']['status'] and meta['worlds']==old['meta']['worlds']
    assert len(set(worlds))==23 and len(seeds)==3
    assert Counter(r['world'] for r in rows)=={w:12 for w in worlds}
    assert len({r['scene'] for r in rows})==len(rows)==276
    assert not set(old['scenes'].values())&{r['scene'] for r in rows}
    groups={(s,m):[] for s in sources for m in strategies}
    available={s:[] for s in sources}
    early=0
    for r,check in zip(rows,audit['checks'],strict=True):
        assert r['key']==check['key']
        success=r['prefix'][-1][1]
        assert check['early']==success and not any(a[1] for a in r['prefix'][:-1])
        early+=int(success)
        for seed in seeds:
            for s in sources:
                if not success:
                    bank,=[b for b in r['banks'] if b['seed']==seed and b['source']==s]
                    verified,=[b for b in check['banks'] if b['seed']==seed and b['source']==s]
                    assert 0<=verified['count']<=96
                    available[s].append(verified)
                for m in strategies:
                    ms=r['prefixMs']
                    calls=len(r['prefix'])
                    won=success
                    select_ms=spacing=None
                    if not success:
                        t,=[a for a in bank['trials'] if a['method']==m]
                        ms+=bank['bankMs']+t['ms']
                        calls+=len(t['tested'])
                        won=t['tested'][-1][1]
                        assert not any(a[1] for a in t['tested'][:-1])
                        v=verified['chosen'][m]
                        assert v['first']==(calls-18 if won else 0)
                        if m=='score':
                            assert (verified['best']['net'] or 97)==v['first'] or (not won and (verified['best']['net'] or 97)>5)
                        spacing=v['spacing']
                        select_ms=t['selectionMs']
                    assert 0<ms and calls<=23 and (won or calls==23)
                    groups[s,m].append(dict(world=r['world'],key=r['key'],kind=r['kind'],seed=seed,
                        won=int(won),ms=ms,calls=calls,spacing=spacing,selectMs=select_ms))
    indices=np.random.default_rng(2361).integers(0,len(worlds),size=(10000,len(worlds)))
    stats,draws,results={},{},{}
    def totals(g):
        return [len(g),sum(t['won'] for t in g),sum(t['ms'] for t in g)]
    for s in sources:
        hard=available[s]
        results[s]=dict(available=sum(bool(b['count']) for b in hard),strategies={})
        ranks={}
        for rank in ['net','physics','fused']:
            best=[b['best'][rank] for b in hard if b['count']]
            ranks[rank]=dict(median=median(best),topFive=sum(v<=5 for v in best),beyondCap=sum(v>=43 for v in best))
        results[s]['ranks']=ranks
        for m in strategies:
            g=groups[s,m]
            n,wins,elapsed=totals(g)
            assert n==828
            byworld=np.array([totals([t for t in g if t['world']==w]) for w in worlds])
            stats[s,m]=metrics(byworld.sum(0))
            draws[s,m]=metrics(byworld[indices].sum(1))
            late=[t for t in g if t['spacing'] is not None]
            assert len(late)==len(hard)
            result=dict(solved=wins,late=wins-3*early,success=wins/n,meanMs=elapsed/n,
                solvesPerSecond=1000*wins/elapsed,selectorMs=mean(t['selectMs'] for t in late),
                spacingMetres=mean(t['spacing'] for t in late),launches=sum(t['calls'] for t in g),
                byWorld={w:int(a[1]) for w,a in zip(worlds,byworld)},
                byGoal={k:sum(t['won'] for t in g if t['kind']==k) for k in ('hit','near','push')},
                bySeed={str(k):sum(t['won'] for t in g if t['seed']==k) for k in seeds})
            results[s]['strategies'][m]=result
            print(s,m,wins,result['late'],stats[s,m].round(3),round(result['spacingMetres'],4))
    comparisons={}
    def compare(a,b):
        change=stats[a]-stats[b]
        ci=np.percentile(draws[a]-draws[b],[2.5,97.5],axis=0).T
        diffs=[u['won']-v['won'] for u,v in zip(groups[a],groups[b],strict=True)]
        outcomes={name:dict(delta=float(x),interval95=interval.tolist()) for name,x,interval
                  in zip(['points','meanMs','solvesPerSecond'],change,ci)}
        label='/'.join(a)+' vs '+'/'.join(b)
        comparisons[label]=dict(gained=diffs.count(1),lost=diffs.count(-1),**outcomes)
    for s in sources:
        for a,b in [('command','score'),('outcome','command'),('fusedOutcome','fusedCommand'),
                    ('fusedCommand','command'),('fusedOutcome','outcome'),('fusedOutcome','command')]:
            compare((s,a),(s,b))
        for m in strategies:
            if s!='intercept':
                compare((s,m),('intercept','command'))
    return dict(meta=meta,archive=audit['archive'],requests=len(rows),prefixSolved=early,
                trials=828,lateTrials=828-3*early,results=results,comparisons=comparisons,
                scenes={r['key']:r['scene'] for r in rows},
                control=control(rows,indices,audit['archive'],seeds))

if __name__=='__main__':
    report=build()
    dest=OUT/'selection-evaluation.json'
    if '--check' in sys.argv:
        assert report==json.loads(dest.read_bytes())
    else:
        dest.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
