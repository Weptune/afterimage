"""Offline paired evaluation. The policy does not read this module or private outcomes."""
from collections import defaultdict,Counter
import json
import sys
import numpy as np
from protocol import EVIDENCE,digest
from build import verify,filehash
from evaluate import labels,quality,read_submission,evaluate
from baseline_report import paired
from budget_predictions import BUDGET,POLICIES

NAMES=(*POLICIES,'matchedRandom','singleGoal')
H,T,A=[NAMES.index(m) for m in ('hybrid','two','adaptive')]

def group(records):
    worlds=defaultdict(list)
    for w,q,_,_ in records:worlds[w].append(q)
    matrix=np.stack([np.mean(z,axis=0) for z in worlds.values()])
    means=matrix.mean(0)
    result={}
    for i,m in enumerate(NAMES):
        result[m]=dict(zip(('top1','top3','regret'),means[i].tolist()))
        for j,ref in [(H,'hybrid'),(T,'two')]:
            if i!=j:
                result[m][ref]=dict(top1=paired(matrix[:,i,0],matrix[:,j,0]),
                                    regret=paired(matrix[:,i,2],matrix[:,j,2]))
    rnd=NAMES.index('matchedRandom')
    result['adaptive']['matchedRandom']=dict(top1=paired(matrix[:,A,0],matrix[:,rnd,0]),
                                            regret=paired(matrix[:,A,2],matrix[:,rnd,2]))
    changes=Counter()
    for _,q,chosen,active in records:
        old,full=q[H,0],q[T,0]
        action_changed=chosen[0]!=chosen[1]
        status='gain' if full>old else 'loss' if full<old else 'neutral'
        changes[('ran/' if active else 'skipped/')+status]+=1
        if action_changed:changes['actionChanged' if active else 'actionChangeSkipped']+=1
    return dict(worlds=len(worlds),count=len(records),arms=result,changes=dict(changes))

def engine_report(engine,logs):
    decisions={k:v for k,v in logs.items() if v['engine']==engine}
    strata=defaultdict(list)
    # Exact expected cost of randomly assigning the same number of second menus
    # to episodes within each world and horizon. Includes tied objectives.
    rows=[r for r in labels('development') if r['engine']==engine]
    assert {r['id'] for r in rows}==decisions.keys()
    def stratum(r):return (r['source'],decisions[r['id']]['seconds'])
    for r in rows:strata[stratum(r)].append(decisions[r['id']]['routes']['adaptive'])
    random_rate={k:float(np.mean(v)) for k,v in strata.items()}
    pred={k:read_submission(BUDGET/(k+'.jsonl')) for k in ('hybrid','two','adaptive')}
    buckets=defaultdict(list)
    use=defaultdict(Counter)
    outcomes=Counter()
    conflicts=defaultdict(list)
    twins={}
    families=defaultdict(list)
    for r in rows:
        ident=r['id']
        w=r['source']
        d=decisions[ident]
        assert r['rules']==d['goals']
        rate=random_rate[stratum(r)]
        cat='ran' if d['routes']['adaptive'] else 'skipped'
        p=[pred[k][ident] for k in ('hybrid','two','adaptive')]
        assert np.array_equal(p[2],p[d['routes']['adaptive']])
        for name in POLICIES:
            use[name]['episodes']+=1
            use[name]['extraMenus']+=d['routes'][name]
            use[name]['seconds']+=d['seconds']
            use[name]['extraSeconds']+=d['seconds']*d['routes'][name]
            use[name]['requests']+=len(d['goals'])
            use[name]['extraSingle']+=sum(d['single'][name])
        info=[]
        for i,(goal,c) in enumerate(zip(r['rules'],np.array(r['cost']),strict=True)):
            a,b=p[0][i],p[1][i]
            first=np.array([a.argmax(),b.argmax(),p[2][i].argmax()])
            best=c<=c.min()+.01
            key=w,r['start'],r['mechanism'],goal
            if r['twin']==0:twins[key]=best,first
            else:
                was,before=twins.pop(key)
                if not (was&best).any():
                    for m,ok in zip(('hybrid','two','adaptive'),was[before]&best[first]):
                        conflicts[m].append(int(ok))
            if np.ptp(c)<=.01:continue
            q=np.array([quality(c,x)[:3] for x in (a,b)])
            values=np.array([q[d['routes'][m]] for m in POLICIES]+[
                                q[0]*(1-rate)+q[1]*rate,q[d['single']['adaptive'][i]]])
            entry=(w,values,first,d['routes']['adaptive'])
            tags=['all','family/'+r['family'],'goal/'+goal,'horizon/'+str(d['seconds']),
                  'mechanism/'+r['mechanism'],'environment/'+r['environment'],'decision/'+cat]
            for tag in tags:buckets[tag].append(entry)
            info.append(q[1]-q[0])
        if info:
            gain=np.sum(info,axis=0)[0]
            outcomes[cat+'/'+('better' if gain>0 else 'worse' if gain<0 else 'tied')]+=1
    assert not twins
    groups={key:group(buckets[key]) for key in sorted(buckets)}
    allrows=buckets['all']
    for family in [k for k in groups if k.startswith('family/')]:
        skip={r[0] for r in buckets[family]}
        arr=group([v for v in allrows if v[0] not in skip])['arms']
        for k in ('hybrid','two'):
            families[k].append([family,arr['adaptive'][k]['top1']['delta']])
    return dict(groups=groups,budget={m:dict(v) for m,v in use.items()},episodeUtility=dict(outcomes),
                leaveOneFamilyOut=dict(families),conflicts=len(conflicts['hybrid']),
                bothCorrect={m:float(np.mean(a)) for m,a in conflicts.items()})

def main(check):
    lock=digest(verify('development'))
    previous=json.loads((EVIDENCE/'goal-risk.json').read_bytes())
    assert lock==previous['lock']
    records=json.loads((BUDGET/'routes.json').read_bytes())
    runs={m:engine_report(m,records) for m in ('rapier','mujoco')}
    official=evaluate('development',[BUDGET/'adaptive.jsonl',BUDGET/'two.jsonl'])['groups']
    for engine,run in runs.items():
        overall=run['groups']['all']['arms']
        for m in ('hybrid','two'):
            for k in ('top1','top3','regret'):
                np.testing.assert_allclose(overall[m][k],previous['runs'][engine]['groups']['all'][m][k],atol=1e-12)
        for group_key,g in run['groups'].items():
            if group_key.startswith('family/'):
                for j,m in enumerate(['adaptive','two']):
                    np.testing.assert_allclose([g['arms'][m][k] for k in ('top1','top3','regret')],
                                               official[group_key]['worldMeans'][j][:3],atol=1e-12)
        print(engine,run['budget']['adaptive'],run['episodeUtility'])
        print('Adaptive',overall['adaptive'])
        print(run['groups']['all']['changes'])
    result=dict(split='development',lock=lock,runs=runs,overall=official['overall'],
                files={m:filehash(BUDGET/(m+'.jsonl')) for m in POLICIES},routes=filehash(BUDGET/'routes.json'))
    path=EVIDENCE/'adaptive-budget.json'
    if check:assert json.loads(path.read_bytes())==result
    else:path.write_text(json.dumps(result,allow_nan=False,indent=2)+'\n')

if __name__=='__main__':main('--check' in sys.argv)
