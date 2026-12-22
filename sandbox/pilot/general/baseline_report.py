"""Offline evaluator for the three frozen development runs. No predictor access to labels."""
import json
import sys
from collections import Counter,defaultdict
from statistics import mean
import numpy as np
from protocol import OUT,EVIDENCE,digest,jobs,GOALS
from build import verify,get,lines,filehash
from objectives import costs
from evaluate import quality,evaluate

CACHE=OUT/'baseline-development'
ARMS=('nominal','analytic','frozen')
NAMES=(*ARMS,'guardedAnalytic','guardedFrozen','choose')
SEED=71421

def paired(a,b):
    diff=a-b
    ix=np.random.default_rng(SEED).integers(0,len(diff),size=(5000,len(diff)))
    return dict(delta=float(diff.mean()),interval95=np.percentile(diff[ix].mean(1),[2.5,97.5]).tolist())

def summarize(records):
    # Each request contributes once within its world. Each world has equal weight.
    by_world=defaultdict(list)
    for r in records:by_world[r['world']].append(r)
    grouped=np.array([np.mean([r['values'] for r in group],axis=0) for group in by_world.values()])
    stats=grouped.mean(0)
    arms={m:dict(zip(['top1','top3','regret','uniformRegret','actorErrorM','allErrorM'],values.tolist()))
          for m,values in zip(NAMES,stats)}
    comp={}
    for x,y in [(1,0),(2,0),(2,1),(2,3),(4,3),(5,3),(5,1)]:
        wins=[int(r['values'][x][0])-int(r['values'][y][0]) for r in records]
        comp[NAMES[x]+'-'+NAMES[y]]=dict(gains=wins.count(1),losses=wins.count(-1),
            top1=paired(grouped[:,x,0],grouped[:,y,0]),regret=paired(grouped[:,x,2],grouped[:,y,2]))
    # Diagnostics only. The oracle cannot be used to choose a method online.
    available=np.array([[r['values'][i][0] for i in range(3)] for r in records])
    return dict(count=len(records),worlds=len(grouped),arms=arms,comparisons=comp,
                noneInTopThree=sum(not any(v[1] for v in r['values'][:3]) for r in records),
                noTopChoiceCorrect=int((available.max(1)==0).sum()),
                frozenOnly=int(((available[:,2]==1)&(available[:,:2].max(1)==0)).sum()))

def diagnostic(name,manifest):
    engine='rapier' if name=='rapier' else 'mujoco'
    path=CACHE/name
    runs=json.loads((path/'runs.json').read_bytes())
    inputs={key:pub for key,pub,_ in manifest['worlds']}
    groups=defaultdict(list)
    paired_choices=defaultdict(list)
    selections=Counter()
    timings=defaultdict(list)
    errors=defaultdict(list)
    submissions={m:[] for m in NAMES}
    traces={}
    count=0
    for job in jobs('development'):
        if job['engine']!=engine:continue
        key=digest(job['source']+'/scene')
        pred=path/(key+'.gz')
        assert runs['files'][key]==[inputs[key],filehash(pred)]
        public=lines(OUT/'public'/'development'/pred.name)
        private=lines(OUT/'private'/'development'/pred.name)
        scene=next(public)
        moving=[i for i,b in enumerate(scene['bodies']) if b['dynamic']]
        with get(job) as raw:
            next(raw)
            twins={}
            for entry,label,run,line in zip(public,private,lines(pred),raw,strict=True):
                assert entry['id']==label['id']==run['id']
                row=json.loads(line)
                packet=entry['packet']
                assert packet['candidates']==row['plans'][2:]
                assert label['rules']==[g['kind'] for g in packet['goals']]
                observed=costs(job,row,packet['goals'],moving)
                np.testing.assert_array_equal(observed,label['cost'])
                modes=job['starts'][row['start']][row['cell']]
                law='+'.join(modes)
                target=np.array([a['frames'] for a in row['tests']])[:,1:]
                losses=run['losses']
                routes=dict(zip(ARMS,ARMS))
                for k,options in [('guardedAnalytic',ARMS[:2]),('guardedFrozen',('nominal','frozen')),('choose',ARMS)]:
                    routes[k]=min(options,key=lambda m:losses[m])
                    selections[k+'/'+routes[k]]+=1
                scores={}
                gap={}
                for m in ARMS:
                    t=run['trials'][m]
                    timings[m].append(t['ms'])
                    forecast=t['paths']
                    assert len(forecast)==12
                    scores[m]=-costs(job,dict(demos=row['demos'],seconds=row['seconds'],tests=forecast),
                                     packet['goals'],moving)
                    delta=np.linalg.norm(np.asarray([f['frames'] for f in forecast])[:,1:]-target,axis=-1)
                    gap[m]=[float(delta[:,:,0].mean()),float(delta.mean())]
                    assert np.isfinite(delta).all()
                timings['allCalibration'].append(run['calibrationMs'])
                for m,route in routes.items():
                    errors[m].append(gap[route])
                    submissions[m].append(dict(id=entry['id'],scores=scores[route].tolist()))
                traces[entry['id']]=digest(run['trials']['nominal']['paths'])
                count+=1
                early=any(began and tick<=20 and moving[0] in (a,b) for demo in row['demos']
                          for tick,a,b,began in demo['contacts'])
                for i,k in enumerate(label['rules']):
                    cell='/'.join([label['environment'],row['cell'],'known' if k in GOALS[0] else 'new'])
                    keys=['all','family/'+job['family'],'goal/'+k,'horizon/'+str(row['seconds']),
                          'cell/'+cell,'law/'+law,'environment/'+label['environment'],
                          'mechanism/'+row['cell'],'objectives/'+cell.split('/')[-1]]
                    if engine=='rapier':keys.append('contact/'+('early' if early else 'laterOrNone'))
                    top=np.array([scores[route][i].argmax() for route in routes.values()])
                    best=observed[i]<=observed[i].min()+.01
                    pair=(row['start'],row['cell'],k)
                    if row['side']==0:twins[pair]=best,top,traces[entry['id']]
                    else:
                        b0,t0,nominal=twins.pop(pair)
                        assert nominal==traces[entry['id']] and top[0]==t0[0]
                        if not (best&b0).any():
                            for tag in keys:
                                if not tag.startswith('contact/'):
                                    paired_choices[tag].append(np.stack([top!=t0,best[top]&b0[t0]],axis=-1))
                    if np.ptp(observed[i])<=.01:continue
                    values=[quality(observed[i],scores[route][i])+gap[route] for route in routes.values()]
                    for tag in keys:groups[tag].append(dict(world=key,values=values))
            assert not twins
    assert len(traces)==count and len(runs['files'])==len(groups_for(engine))
    for m,entries in submissions.items():
        (path/(m+'.jsonl')).write_text(''.join(json.dumps(row,allow_nan=False)+'\n' for row in entries))
    report={k:summarize(g) for k,g in sorted(groups.items())}
    for k,v in paired_choices.items():
        if k not in report:continue
        report[k]['conflicts']=len(v)
        for m,(swap,both) in zip(NAMES,np.mean(v,axis=0)):
            report[k]['arms'][m].update(switched=float(swap),bothCorrect=float(both))
    return dict(weights=runs['weights'],device=runs['device'],episodes=count,groups=report,
                episodeMAE={m:np.mean(rows,axis=0).tolist() for m,rows in errors.items()},
                medianMs={m:float(np.median(t)) for m,t in timings.items()},routes=dict(selections),
                nominalHash=digest(traces),archives=digest(runs['files']))

def groups_for(engine):
    return [j for j in jobs('development') if j['engine']==engine]

def main():
    manifest=verify('development')
    name='development-baselines.json'
    results={n:diagnostic(n,manifest) for n in ('rapier','mujoco','shared')}
    assert results['mujoco']['nominalHash']==results['shared']['nominalHash']
    for key in ['analytic','frozen','nominal']:
        dest=CACHE/(key+'.jsonl')
        dest.write_bytes(b''.join((CACHE/n/dest.name).read_bytes() for n in ['rapier','mujoco']))
    # Cross-check the combined result against the independent public scorer.
    overall=evaluate('development',[CACHE/'frozen.jsonl',CACHE/'analytic.jsonl'])['groups']
    for e in ['rapier','mujoco']:
        for family in groups_for(e):
            key='family/'+family['family']
            group=overall[key]
            for i,m in enumerate(['frozen','analytic']):
                record=results[e]['groups'][key]['arms'][m]
                np.testing.assert_allclose([record[k] for k in ('top1','top3','regret')],group['worldMeans'][i][:3])
    result=dict(split='development',lock=digest(manifest),runs=results,overall=overall['overall'])
    path=EVIDENCE/name
    if '--check' in sys.argv:assert json.loads(path.read_bytes())==result
    else:path.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    for n,r in results.items():
        print(n,r['episodes'],r['groups']['all']['count'])
        for m,v in r['groups']['all']['arms'].items():
            print(m,np.round([v['top1'],v['top3'],v['regret'],v['bothCorrect'],*r['episodeMAE'][m]],4))

if __name__=='__main__':main()
