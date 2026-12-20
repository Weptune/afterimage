"""Reduce cached paired trajectories without importing PyTorch."""
from pathlib import Path
import csv
import gzip
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
DOC = ROOT/'docs/evidence/afterimage-v2-imports'
CACHE = ROOT/'sandbox/test-output/v2-imports'
spec = json.loads((DOC/'protocol.json').read_bytes())
manifest = json.loads((DOC/'worlds.json').read_bytes())
methods = ['physics','prior','v2','null','select','simple']
laws = ['normal',*spec['familiar'],*spec['heldOut']]
version = (CACHE/'run.log').read_text(encoding='utf-8-sig').splitlines()[0].split()[1]


def positions(r, method):
    a = np.array([t['motion'] for t in r[method]])
    assert a.shape[:2] == (5,18) and a.shape[3] == 3 and np.isfinite(a).all()
    return a


def errors(x,y):
    return np.linalg.norm(x-y,axis=-1)


def write_csv(name, rows):
    with (DOC/name).open('w',newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        for row in rows:
            w.writerow({k:round(float(v),7) if isinstance(v,float) else v for k,v in row.items()})


def reduce_world(entry):
    data = json.loads(gzip.decompress((CACHE/(entry['id']+'-'+version[:12]+'.json.gz')).read_bytes()))
    assert data['version']==version and data['entry']==entry
    assert [s['variant'] for s in data['rows']]==['solo','moving','contact']
    for setup in data['rows']:
        actor = setup['body']
        results = setup['results']
        assert list(results)==laws
        base = positions(results['normal'],'truth')
        null = positions(results['normal'],'v2')
        for name,r in results.items():
            assert r['stats']['weights']==spec['weights']
            family = 'known' if name=='normal' else ('held' if name in spec['heldOut'] else 'familiar')
            truth = positions(r,'truth')
            drift = errors(truth,positions(r,'fine'))[:,-1,actor]
            forecasts = [base,positions(r,'analytic'),positions(r,'v2'),null]
            # Index 0 is always the demonstration. Choose once per setup before scoring queries.
            replay = [errors(t[0,:,actor],truth[0,:,actor]).mean() for t in forecasts[:3]]
            best = int(np.argmin(replay))
            forecasts.append(forecasts[best])
            # Exploratory ablation of the chooser. Can replay work just as well without V2?
            forecasts.append(forecasts[int(np.argmin(replay[:2]))])
            e = errors(np.stack(forecasts),truth)
            for j in range(1,5):
                row = dict(world=entry['id'],panel=entry['group'],setup=setup['variant'],
                           family=family,law=name,action=j,hit=int(r['truth'][j]['hit']),
                           mesh=int(r['truth'][j]['mesh']),drift=drift[j],demo_drift=drift[0],
                           pick=methods[best],demo_physics=replay[0],demo_prior=replay[1],demo_v2=replay[2])
                for k,m in enumerate(methods):
                    row[m] = e[k,j,:,actor].mean()
                    row[m+'_end'] = e[k,j,-1,actor]
                    row[m+'_other'] = np.delete(e[k,j],actor,axis=1).mean() if e.shape[-1]>1 else ''
                yield row, r['stats']


def summarize(tag,rows):
    n = len(rows)
    ids = np.array([r['world'] for r in rows])
    unique = np.unique(ids)
    a = np.array([[r[m] for m in methods] for r in rows])
    end = np.array([[r[m+'_end'] for m in methods] for r in rows])
    groups = np.stack([a[ids==i].mean(0) for i in unique])
    rng = np.random.default_rng(3181)
    # Equal source weighting, also for filtered subsets with unequal query counts.
    samples = groups[rng.integers(len(groups),size=(10000,len(groups)))].mean(1)
    out = dict(slice=tag,queries=n,worlds=len(unique))
    out.update(zip(methods,groups.mean(0)))
    for i,m in enumerate(methods):
        out[m+'_within25'] = np.mean([(end[ids==u,i]<=.25).mean() for u in unique])
    for i,j in [(0,2),(3,2),(1,2),(0,4),(1,4),(0,1),(2,4),(5,4),(0,5)]:
        key = methods[i]+'_minus_'+methods[j]
        out[key] = (groups[:,i]-groups[:,j]).mean()
        out[key+'_lo'],out[key+'_hi'] = np.quantile(samples[:,i]-samples[:,j],[.025,.975])
        out[key+'_wins'] = int((groups[:,i]-groups[:,j]>1e-6).sum())
    return out


def main():
    rows,stats = [],[]
    for entry in manifest['worlds']:
        for row,info in reduce_world(entry):
            rows.append(row)
            if row['action']==1:
                stats.append(info)
    assert len(rows)==3900 and len(stats)==975
    assert all(r['physics']==0 and r['null']==r['v2'] for r in rows if r['law']=='normal')
    write_csv('queries.csv', rows)
    slices = []
    for name in laws:
        slices.append(summarize(name,[r for r in rows if r['law']==name]))
    for family in ['familiar','held','hidden']:
        group = [r for r in rows if r['family']==family or family=='hidden' and r['family']!='known']
        slices.append(summarize(family,group))
        subsets = {
          'new':lambda r:r['panel']=='new','archive':lambda r:r['panel']!='new',
          'solo':lambda r:r['setup']=='solo','moving':lambda r:r['setup']=='moving',
          'contact':lambda r:r['setup']=='contact','stable':lambda r:r['drift']<=.1,
          'both_stable':lambda r:max(r['drift'],r['demo_drift'])<=.1,
          'hit':lambda r:r['hit'],'two_push':lambda r:r['action']==4,
          'silent_demo':lambda r:r['demo_physics']<1e-6,
          'visible_demo':lambda r:r['demo_physics']>=.1}
        for tag,fn in subsets.items():
            subset = list(filter(fn,group))
            if subset:
                slices.append(summarize(family+'_'+tag,subset))
    write_csv('summary.csv',slices)
    by_world = [summarize(w['id']+'_'+f,[r for r in rows if r['world']==w['id'] and r['family']==f])
                for w in manifest['worlds'] for f in ['familiar','held']]
    write_csv('world_scores.csv',by_world)
    info = dict(version=version,weights=spec['weights'],device=stats[0]['device'],parameters=stats[0]['parameters'],
                n=len(stats),peak_MiB=max(s['peakMiB'] for s in stats),
                median_ms=float(np.median([s['ms'] for s in stats])),p95_ms=float(np.percentile([s['ms'] for s in stats],95)))
    (DOC/'run.json').write_text(json.dumps(info,indent=2)+'\n')
    print(info)
    for s in slices:
        print(s['slice'],s['queries'],*(round(s[k],3) for k in methods),round(s['physics_minus_v2_lo'],3),round(s['physics_minus_v2_hi'],3))


if __name__=='__main__':
    main()
