"""Paired timing and solve audit. The unit resampled is a complete imported world."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
CACHE = ROOT/'sandbox/test-output/transfer'
OUT = ROOT/'docs/evidence/afterimage-cross-engine'


def totals(group):
    return [len(group), sum(t['replay'] is not None for t in group), sum(t['ms'] for t in group)]


def metrics(tot):
    n, solved, elapsed = np.moveaxis(tot, -1, 0)
    return np.stack((100 * solved/n, elapsed/n, 1000 * solved/elapsed), axis=-1)


def summary(group):
    n, solved, elapsed = totals(group)
    latencies = [t['ms'] for t in group]
    return dict(trials=n, solved=solved, success=solved/n, meanMs=elapsed/n,
                medianMs=float(np.median(latencies)), p95Ms=float(np.percentile(latencies, 95)),
                solvesPerSecond=1000*solved/elapsed,
                meanCallsIncludingReplay=(sum(len(t['actions']) for t in group)+solved)/n,
                inferenceCalls=sum(t['inference'] for t in group),
                inferenceMs=sum(t['inferenceMs'] for t in group),
                winsByStage=dict(Counter(t['stage'] for t in group if t['stage'])))


def describe(meta, rows, worlds, miss):
    assert len({r['scene'] for r in rows}) == len(rows) == 12*len(worlds)
    assert Counter(r['id'] for r in rows) == {w:12 for w in worlds}
    methods = meta['methods']
    groups = {m:[] for m in methods}
    for r in rows:
        for s in meta['seeds']:
            trials = {t['method']:t for t in r['trials'] if t['seed']==s}
            assert set(trials)==set(methods)
            for m,t in trials.items():
                groups[m].append(dict(t, world=r['id'], goal=r['kind']))
    stats = {m:summary(g) for m,g in groups.items()}
    # Use the same draw for both arms. Recompute rate as total wins / total time.
    indices = np.random.default_rng(2361).integers(0, len(worlds), size=(10000, len(worlds)))
    resamples, observed, by_world = {}, {}, {}
    for m,g in groups.items():
        assert len(g)==36*len(worlds)
        subsets = {w:[t for t in g if t['world']==w] for w in worlds}
        counts = np.array([totals(sub) for sub in subsets.values()])
        by_world[m] = {w:summary(sub) for w,sub in subsets.items()}
        observed[m] = metrics(counts.sum(0))
        resamples[m] = metrics(counts[indices].sum(1))
        print(m, stats[m]['solved'], observed[m].round(3), stats[m]['winsByStage'])
    comparisons = {}
    focus='diversity' if 'diversity' in methods else 'generator' if 'generator' in methods else 'trained'
    pairs = [(focus,m) for m in methods if m!=focus] if miss else [
        ('retained','discarded'),('physical','guided'),('frozen','guided'),
        ('frozen','physical'),('frozen','initial'),('frozen','retained')]
    for a,b in pairs:
        diff = observed[a]-observed[b]
        ci = np.percentile(resamples[a]-resamples[b], [2.5,97.5], axis=0).T
        delta = [int(bool(x['replay']))-int(bool(y['replay'])) for x,y in zip(groups[a], groups[b],strict=True)]
        changes = {key:dict(delta=float(value),interval95=interval.tolist())
                   for key,value,interval in zip(['points','meanMs','solvesPerSecond'],diff,ci)}
        comparisons[a+'-'+b] = dict(gained=delta.count(1), lost=delta.count(-1), **changes)
        print(a,b,diff.round(3),ci.round(3).tolist())
    def split(field,keys):
        return {key:{m:summary([t for t in g if t[field]==key]) for m,g in groups.items()}
                for key in keys}
    return dict(requests=len(rows), methods=stats, comparisons=comparisons,
                  bySeed=split('seed',meta['seeds']), goals=split('goal',['hit','near','push']),
                  byWorld=by_world, scenes={r['key']:r['scene'] for r in rows})


def coverage(rows,audit,summary):
    by_key = {x['key']:x for x in audit['coverage']}
    subset = [by_key[r['key']] for r in rows]
    hard = [r for r in subset if r['stage']=='miss']
    solvable = sum(r['passes']>0 for r in hard)
    fixed = len(rows)-len(hard)
    for m,t in summary['methods'].items():
        if m=='guided':
            continue
        assert t['solved']==3*fixed+t['winsByStage'].get('refinement',0)
        assert t['solved']<=3*(fixed+solvable)
    return dict(prefixSolved=fixed,misses=len(hard),solvable=solvable,
                noWinner=len(hard)-solvable,oracle=fixed+solvable,
                candidates=sum(r['candidates'] for r in hard),passes=sum(r['passes'] for r in hard))


def main():
    miss='--miss' in sys.argv
    name='miss-evaluation' if miss else 'guided'
    raw = (CACHE/(name+'.json')).read_bytes()
    audit = json.loads((CACHE/(name+'-audit.json')).read_bytes())
    assert sha256(raw).hexdigest() == audit['archive']
    data = json.loads(raw)
    meta = data['meta']
    worlds = [w[0] for w in meta['worlds']]
    assert len(set(worlds)) == len(worlds) == (23 if miss else 18)
    rows = data['rows']
    result = dict(meta=meta,audit=audit,**describe(meta,rows,worlds,miss))
    assert audit['verified']==sum(x['solved'] for x in result['methods'].values())
    if miss:
        known=json.loads((OUT/'guided.json').read_bytes())
        assert meta['worlds'][:18]==known['meta']['worlds']
        assert set(known['scenes'].values()).isdisjoint(result['scenes'].values())
        result['coverage']=coverage(rows,audit,result)
        result['panels']={}
        for label,ids in [('prior',worlds[:18]),('additional',worlds[18:])]:
            subset=[r for r in rows if r['id'] in ids]
            print(label)
            part=describe(meta,subset,ids,True)
            part['coverage']=coverage(subset,audit,part)
            result['panels'][label]=part
    dest = OUT/(name+'.json')
    serialized = json.dumps(result, indent=2, allow_nan=False)+'\n'
    if '--check' in sys.argv:
        assert json.loads(serialized) == json.loads(dest.read_bytes())
    else:
        dest.write_text(serialized)


if __name__ == '__main__':
    main()
