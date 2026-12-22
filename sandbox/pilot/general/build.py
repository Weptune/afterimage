"""Package blind predictor inputs separately from simulator-only labels and strata."""
import gzip
import sys
from collections import Counter,defaultdict
import numpy as np
import json
import hashlib
from protocol import ROOT, OUT, EVIDENCE, VERSION, GOALS, SPLITS, digest, jobs, validate
from objectives import goals,costs
sys.path.insert(0,str(ROOT))
from afterimage_wm.gen2.physical import encode

def lines(path):
    with gzip.open(path,'rt',encoding='utf8') as f:
        for line in f:yield json.loads(line)

def put(f,d):
    f.write((json.dumps(d,separators=(',',':'),allow_nan=False)+'\n').encode())

def filehash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def get(job):
    return (OUT/'raw'/job['split']/(digest(job)+'.jsonl')).open('rb')

def package(job,meta,r):
    world=r.get('world',meta.get('world'))
    moving=[i for i,b in enumerate(world['bodies']) if b['dynamic']]
    gg=goals(job,r['start'])
    gg=[g for g in gg if len(moving)>={'impact':2,'transfer':2,'relay':3}.get(g['kind'],1)]
    obs=[dict(plan=p,**d) for d,p in zip(r['demos'],r['plans'][:2],strict=True)]
    mode={'rapier':'impulse','imports':'velocity','mujoco':'motor'}[job['engine']]
    packet=dict(seconds=r['seconds'],mode=mode,drives=r.get('drives',[]),observations=obs,
                candidates=r['plans'][2:],goals=gg)
    assert len({digest(a) for a in r['plans']})==14
    answer=costs(job,r,gg,moving)
    assert answer.shape==(len(gg),12) and np.isfinite(answer).all()
    return world,packet,answer

def build(split):
    inputs=OUT/'public'/split
    private=OUT/'private'/split
    for p in (inputs,private):p.mkdir(parents=True,exist_ok=True)
    tally=Counter()
    strata=Counter()
    meshes=set()
    fingerprints=[]
    sources=[]
    families=set()
    names=set()
    for job in jobs(split):
        token=digest(job['source']+'/scene')
        with get(job) as stream, gzip.GzipFile(inputs/(token+'.gz'),'wb',compresslevel=2,mtime=0) as public, \
                gzip.GzipFile(private/(token+'.gz'),'wb',compresslevel=2,mtime=0) as answers:
            meta=json.loads(next(stream))
            assert meta['geometry'] not in meshes
            meshes.add(meta['geometry'])
            families.add(job.get('family','external'))
            seen=set()
            resets=defaultdict(set)
            menus=defaultdict(set)
            demos=defaultdict(set)
            for idx,line in enumerate(stream):
                r=json.loads(line)
                start,cell,side=r['start'],r['cell'],r['side']
                key=start,cell,side
                assert key not in seen
                seen.add(key)
                world,packet,answer=package(job,meta,r)
                if idx==0:
                    # Real import target velocity lives in observations, never
                    # as a separate sign or case identifier.
                    static={**world,'bodies':[{k:v for k,v in b.items() if not b['dynamic'] or
                              k not in ('pos','rot','vel','spin')} for b in world['bodies']]}
                    put(public,static)
                    fingerprint=digest([meta['geometry'],static])
                    fingerprints.append(fingerprint)
                x=encode(static,packet)
                if split!='imports':resets[start].add(digest(x['states'][0,0].tolist()))
                menus[start].add(digest(r['plans']))
                demos[start,cell].add(digest(r['demos']))
                ident=digest([token,*key])
                put(public,dict(id=ident,packet=packet))
                label='new' if job.get('unfamiliar') else 'known'
                rules=[g['kind'] for g in packet['goals']]
                privateRow=dict(id=ident,source=token,engine=job['engine'],family=job.get('family','external'),
                        environment=label,mechanism=cell,start=start,twin=side,rules=rules,cost=answer.tolist())
                put(answers,privateRow)
                for k in rules:
                    objective='known' if k in GOALS[0] else 'new'
                    strata['/'.join([job['engine'],label,cell,objective])]+=1
                tally['episodes']+=1
                tally['requests']+=len(rules)
                tally['simulations']+=15
                tally['observations']+=2
                tally['candidates']+=12
                tally['transitions']+=len(x['events'])
            if split!='imports':
                assert seen=={(s,c,b) for s,laws in enumerate(job['starts']) for c in laws for b in range(2)}
                assert len(set.union(*resets.values()))==len(resets)==10 and all(len(z)==1 for z in resets.values())
                for spec in job['starts']:names.update(k for laws in spec.values() for k in laws)
            else:
                assert seen=={(s,'external',b) for s in range(2) for b in range(3)}
            assert all(len(z)==1 for z in menus.values())
            tally['starts']+=len(menus)
            tally['indistinguishableDemoGroups']+=sum(len(z)==1 for z in demos.values())
        sources.append((token,filehash(inputs/(token+'.gz')),filehash(private/(token+'.gz'))))
    assert len(set(fingerprints))==len(sources)
    summary=dict(version=VERSION,worlds=len(sources),distinctGeometry=len(meshes),families=sorted(families),
                 mechanisms=sorted(names),strata=dict(sorted(strata.items())),**tally)
    manifest=dict(summary=summary,worlds=sorted(sources),fingerprints=fingerprints,geometry=sorted(meshes))
    (private/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print(split,summary['worlds'],summary['starts'],summary['episodes'],summary['requests'],flush=True)
    return manifest

def verify(split):
    p=OUT/'private'/split
    m=json.loads((p/'manifest.json').read_bytes())
    assert len(m['worlds'])==len(list(jobs(split)))
    assert {w[0] for w in m['worlds']}=={digest(j['source']+'/scene') for j in jobs(split)}
    for key,pub,priv in m['worlds']:
        assert pub==filehash(OUT/'public'/split/(key+'.gz'))
        assert priv==filehash(p/(key+'.gz'))
    return m

if __name__=='__main__':
    validate()
    roster={}
    for split in ['imports',*SPLITS]:
        roster[split]=(verify if '--check' in sys.argv else build)(split)
    all_ids=[w for m in roster.values() for w in m['fingerprints']]
    assert len(set(all_ids))==len(all_ids)
    all_geometry=[g for m in roster.values() for g in m['geometry']]
    assert len(set(all_geometry))==len(all_ids)
    result={s:dict(**m['summary'],lock=digest(m)) for s,m in roster.items()}
    EVIDENCE.mkdir(exist_ok=True,parents=True)
    path=EVIDENCE/'manifest.json'
    if '--check' in sys.argv:assert result==json.loads(path.read_bytes())
    else:path.write_text(json.dumps(result,indent=2)+'\n')
    print('All split fingerprints disjoint.')
