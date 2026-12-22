"""Read-only audit of frozen-score generation and paired simulation costs."""
from hashlib import sha256
import json
from statistics import mean
import sys

from guided_report import CACHE, OUT, describe


def diversity_counts(rows,coverage,seeds):
    methods=('intercept','generator','diversity')
    cases=[]
    for r in rows:
        bank=coverage[r['key']]
        if bank['stage']!='miss':
            continue
        assert bank['candidates']==96
        for seed in seeds:
            trials={t['method']:t for t in r['trials'] if t['seed']==seed}
            wins={m:bool(t['replay']) for m,t in trials.items()}
            first={m:len(trials[m]['actions'])-18 if wins[m] else None for m in methods}
            pools={m:bank['counts'][m if m=='intercept' else f'{m}-{seed}'] for m in methods}
            spread={m:bank['spreads'][f'{m}-{seed}'] for m in methods}
            for m in methods:
                assert (1<=first[m]<=5 if wins[m] else len(trials[m]['actions'])==23)
                assert 0<=spread[m]['hits']<=5 and 0<=pools[m]<=96
                assert wins[m]==bool(spread[m]['hits']) and (pools[m] or not wins[m])
            cases.append(dict(key=r['key'],seed=seed,pools=pools,spread=spread,wins=wins,first=first,
                              guidedPasses=bank['passes']))
    metrics={}
    for m in methods:
        metrics[m]=dict(available=sum(bool(c['pools'][m]) for c in cases),
                        positives=sum(c['pools'][m] for c in cases),
                        shortlistPositives=sum(c['spread'][m]['hits'] for c in cases),
                        solvedByCheck=[sum((c['first'][m] or 6)<=k for c in cases) for k in range(1,6)],
                        recovered=sum(c['wins'][m] for c in cases),
                        spread={k:{stat:mean(c['spread'][m][k][stat] for c in cases)
                                   for stat in ('pair','nearest')} for k in ('all','five')})
    new=[c for c in cases if c['wins']['diversity'] and not c['pools']['intercept']]
    beyond=[c for c in new if not (c['guidedPasses'] or c['wins']['guided'] or c['pools']['generator'])]
    changes={}
    for m in ('intercept','generator'):
        def gap(a,b):
            return dict(availableOnly=sum(bool(c['pools'][a]) and not c['pools'][b] for c in cases),
                        wonOutsideOtherPool=sum(c['wins'][a] and not c['pools'][b] for c in cases),
                        wonWithBothAvailable=sum(c['wins'][a] and bool(c['pools'][b]) and not c['wins'][b]
                                                 for c in cases))
        changes[m]=dict(gain=gap('diversity',m),loss=gap(m,'diversity'))
    hard=len(cases)//len(seeds)
    return dict(prefixSolved=len(rows)-hard,misses=hard,hardTrials=len(cases),methods=metrics,
                changes=changes,winsOutsideIntercepts=len(new),requestsOutsideIntercepts=len({c['key'] for c in new}),
                examples=[dict(key=c['key'],seed=c['seed']) for c in beyond])


def counts(rows, coverage, seeds):
    hard = [r for r in rows if coverage[r['key']]['stage']=='miss']
    cases=[]
    for r in hard:
        bank=coverage[r['key']]
        assert bank['candidates']==96
        for seed in seeds:
            trials={t['method']:t for t in r['trials'] if t['seed']==seed}
            pools={'trained':bank['passes'], 'generator':bank['counts'][f'generator-{seed}'],
                   'intercept':bank['counts']['intercept']}
            wins={m:bool(t['replay']) for m,t in trials.items()}
            for m,n in pools.items():
                assert 0<=n<=96 and (n or not wins[m])
            cases.append(dict(key=r['key'],seed=seed,wins=wins,pools=pools))
    metrics={}
    for m in ('trained','intercept','generator'):
        metrics[m]=dict(available=sum(bool(c['pools'][m]) for c in cases),
                        positives=sum(c['pools'][m] for c in cases),
                        recovered=sum(c['wins'][m] for c in cases))
    special=[c for c in cases if c['wins']['generator'] and not c['pools']['trained']]
    unique=[c for c in special if not c['pools']['intercept']]
    beyond=[c for c in unique if not c['wins']['guided']]
    return dict(prefixSolved=len(rows)-len(hard),misses=len(hard),hardTrials=len(cases),
                methods=metrics,emptyGuided=sum(not c['pools']['trained'] for c in cases),
                winsOutsideGuided=len(special),distinctOutsideGuided=len({c['key'] for c in special}),
                winsOutsideBoth=len(unique),winsOutsideBothAndConventional=len(beyond),
                examples=[dict(key=c['key'],seed=c['seed']) for c in beyond],
                winsOnConventionalMiss=sum(c['wins']['generator'] and not c['wins']['guided'] for c in cases),
                lossesToConventional=sum(not c['wins']['generator'] and c['wins']['guided'] for c in cases))


def main():
    diversity='--diversity' in sys.argv
    tag='diversity' if diversity else 'generator'
    raw=(CACHE/f'{tag}-evaluation.json').read_bytes()
    audit=json.loads((CACHE/f'{tag}-evaluation-audit.json').read_bytes())
    assert sha256(raw).hexdigest()==audit['archive']
    data=json.loads(raw)
    meta,rows=data['meta'],data['rows']
    worlds=[w[0] for w in meta['worlds']]
    assert len(set(worlds))==len(worlds)==23
    assert len(rows)==len(audit['coverage'])==276
    assert all(r['key']==a['key'] for r,a in zip(rows,audit['coverage'],strict=True))
    coverage={a['key']:a for a in audit['coverage']}
    assert len(coverage)==len(rows)
    training=json.loads((OUT/'generator-training.json').read_bytes())
    for run in training['runs']:
        assert meta['status']['weights']['miss-'+str(run['seed'])]==run['base']
        assert meta['status']['weights']['launch-'+str(run['seed'])]==run['selected']['weights']
    previous=['guided','miss-evaluation']
    if diversity:
        previous.append('generator-evaluation')
        assert meta['version']=='diversity-imports-v1'
        assert meta['methods']==['guided','physical','intercept','generator','diversity']
        assert len(meta['seeds'])==3 and all(len(r['trials'])==15 for r in rows)
        new=json.loads((OUT/'diversity-training.json').read_bytes())
        assert new['config']==dict(training['config'],crowdingWeight=.32,crowdingSigma=.16)
        assert new['data']==training['data']
        for old,run in zip(training['runs'],new['runs'],strict=True):
            assert all(old[k]==run[k] for k in ('seed','base','scorer','steps','parameters'))
            assert meta['status']['weights']['diversity-'+str(run['seed'])]==run['selected']['weights']
    for text in previous:
        earlier=json.loads((OUT/f'{text}.json').read_bytes())
        assert meta['worlds'][:len(earlier['meta']['worlds'])]==earlier['meta']['worlds']
        assert set(earlier['scenes'].values()).isdisjoint({r['scene'] for r in rows})
    def analyze(ids):
        panel=[r for r in rows if r['id'] in ids]
        section=describe(meta,panel,ids,True)
        extra=(diversity_counts if diversity else counts)(panel,coverage,meta['seeds'])
        for method,x in extra['methods'].items():
            stats=section['methods'][method]
            assert stats['solved']==3*extra['prefixSolved']+x['recovered']
            assert stats['inferenceCalls']==extra['hardTrials']
        section['coverage']=extra
        if diversity:
            for m,pair in extra['changes'].items():
                delta=section['comparisons']['diversity-'+m]
                for k,field in [('gain','gained'),('loss','lost')]:
                    assert pair[k]['wonOutsideOtherPool']+pair[k]['wonWithBothAvailable']==delta[field]
        return section
    result=dict(meta=meta,audit=audit,**analyze(worlds))
    assert audit['verified']==sum(s['solved'] for s in result['methods'].values())
    result['panels']={'prior':analyze(worlds[:18]),'additional':analyze(worlds[18:])}
    dest=OUT/f'{tag}-evaluation.json'
    serial=json.dumps(result,indent=2,allow_nan=False)+'\n'
    if '--check' in sys.argv:
        assert json.loads(serial)==json.loads(dest.read_bytes())
    else:
        dest.write_text(serial)


if __name__=='__main__':
    main()
