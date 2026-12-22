"""Paired, world-weighted development evaluation after all model choices are frozen."""
import sys
import json
from collections import defaultdict,Counter
import numpy as np
from build import verify,lines,filehash
from protocol import EVIDENCE,OUT,digest,GOALS
from goal_select import SIGNAL,METHODS,ARMS
from goal_predictions import DEST
from evaluate import quality,evaluate
from baseline_report import paired

def summarize(records,twins,details):
    byworld=defaultdict(list)
    for record in records:byworld[record['key']].append(record['quality'])
    means=np.array([np.mean(rows,axis=0) for rows in byworld.values()])
    control=defaultdict(list)
    for r in records:control[r['key']].append(r['control'])
    random_route,ceiling=np.array([np.mean(rows,axis=0) for rows in control.values()]).transpose(1,0,2)
    checks=dict(shuffledTop1=float(random_route[:,0].mean()),shuffledRegret=float(random_route[:,1].mean()),
                goalMinusShuffledTop1=paired(means[:,1,0],random_route[:,0]),
                goalMinusShuffledRegret=paired(means[:,1,2],random_route[:,1]),
                oracleTop1=float(ceiling[:,0].mean()),oracleRegret=float(ceiling[:,1].mean()))
    choices=np.stack([r['choices'] for r in records])
    first=np.stack([r['first'] for r in records])
    hit=np.stack([r['quality'][:,0] for r in records])
    swap=np.mean(twins,axis=0) if twins else None
    arms={}
    for j,name in enumerate(METHODS):
        if not details and j>=2:continue
        stats=means[:,j].mean(0)
        result=dict(top1=float(stats[0]),top3=float(stats[1]),regret=float(stats[2]))
        if swap is not None:result.update(bothCorrect=float(swap[j]))
        if j:
            changes=hit[:,j]-hit[:,0]
            result.update(modelChanges=int((choices[:,j]!=choices[:,0]).sum()),
                          actionChanges=int((first[:,j]!=first[:,0]).sum()),
                          wins=int((changes>0).sum()),losses=int((changes<0).sum()),
                          top1Diff=paired(means[:,j,0],means[:,0,0]),
                          regretDiff=paired(means[:,j,2],means[:,0,2]))
        arms[name]=result
    transitions={}
    for i,src in enumerate(ARMS):
        for j,dst in enumerate(ARMS):
            if i==j:continue
            cond=(choices[:,0]==i)&(choices[:,1]==j)
            changes=hit[cond,1]-hit[cond,0]
            if len(changes):
                transitions[src+'-'+dst]=[len(changes),int((changes>0).sum()),int((changes<0).sum())]
    return dict(count=len(records),worlds=len(means),conflicts=len(twins),arms=arms,transitions=transitions,controls=checks,
                signalDiscriminates=sum(int(r['signal']) for r in records),
                recoverableMiss=sum(int(r['recoverable']) for r in records))

def run(name,submissions):
    path=DEST/(name+'.jsonl')
    previous=json.loads((EVIDENCE/'development-baselines.json').read_bytes())['runs'][name]
    data={row['id']:row for row in map(json.loads,path.read_bytes().splitlines())}
    assert len(data)==previous['episodes']
    records=defaultdict(list)
    pairs=defaultdict(list)
    episodes=Counter()
    examples=[]
    budget=defaultdict(list)
    for key in json.loads(((OUT/'goal-replay'/name)/'replay.json').read_bytes())['files']:
        twins={}
        for label in lines(OUT/'private'/'development'/(key+'.gz')):
            r=data.pop(label['id'])
            assert label['source']==key and label['rules']==r['goals']
            choices=np.array([r['choices'][m] for m in METHODS])
            scores=np.asarray(r['scores'])
            assert scores.shape==(3,len(r['goals']),12)
            ranked=scores[choices,np.arange(len(r['goals']))]
            # Exact expectation over permutations of assigned models within each episode.
            # All routable objectives participate before filtering uninformative labels.
            eligible=[i for i,g in enumerate(r['goals']) if g in SIGNAL]
            frequency=np.bincount(choices[1,eligible],minlength=3)/len(eligible)
            for j,method in enumerate(('hybrid','goal')):
                submissions[method].append(dict(id=r['id'],scores=ranked[j].tolist()))
            episodes['goalsUseMultipleModels']+=int(np.ptp(choices[1])>0)
            episodes['contactHasErrorContrast']+=int(np.ptp(np.mean(r['signals']['contact'],axis=1))>1e-12)
            episodes['surfaceHasErrorContrast']+=int(np.ptp(np.mean(r['signals']['surface'],axis=1))>1e-12)
            per_goal=[]
            for i,(goal,c) in enumerate(zip(r['goals'],label['cost'],strict=True)):
                group=SIGNAL.get(goal,'unchanged')
                feature=goal if group=='velocity' else group
                tags=['all','goal/'+goal,'signal/'+group,'environment/'+label['environment'],
                      'mechanism/'+label['mechanism'],'family/'+label['family'],'horizon/'+str(r['seconds']),
                      'objectives/'+('known' if goal in GOALS[0] else 'new')]
                if group!='unchanged':tags.append('affected')
                c=np.array(c)
                best=c<=c.min()+.01
                first=ranked[:,i].argmax(-1)
                pair=label['start'],label['mechanism'],goal
                if label['twin']==0:twins[pair]=(best,first)
                else:
                    was,prior=twins.pop(pair)
                    if not (was&best).any():
                        for tag in tags:pairs[tag].append(was[prior]&best[first])
                if np.ptp(c)<=.01:continue
                results=np.array([quality(c,x) for x in ranked[:,i]])
                selected=c[scores[:,i].argmax(-1)]
                alternatives=np.stack([selected<=c.min()+.01,(selected-c.min())/np.ptp(c)],axis=1)
                per_goal.append(alternatives)
                if first[0]!=first[1]:
                    branches=choices[:2,i]
                    examples.append(dict(family=label['family'],goal=goal,seconds=r['seconds'],id=r['id'],
                        models=[ARMS[j] for j in branches],actions=first[:2].tolist(),
                        signal=feature,errors=[r['signals'][feature][j] for j in branches],
                        overall=[r['signals']['hybrid'][j] for j in branches],
                        actual=c.tolist(),predicted=(-scores[branches,i]).tolist()))
                shuffled=frequency@alternatives if goal in SIGNAL else results[0,[0,2]]
                oracle=alternatives[np.argmin(selected)]
                has_signal=feature!='unchanged' and np.ptp(np.mean(r['signals'][feature],axis=1))>1e-12
                row=dict(key=key,choices=choices[:,i],first=first,quality=results,signal=has_signal,
                         control=[shuffled,oracle],
                         recoverable=not best[first[0]] and best[scores[:,i].argmax(-1)].any())
                for tag in tags:records[tag].append(row)
            if per_goal:
                values=np.stack(per_goal)
                hits=values[:,:,0].sum(0)
                losses=values[:,:,1].sum(0)
                budget[key].append([len(values),hits.max(),losses.min(),int(hits.max()<values[:,:,0].max(1).sum())])
        assert not twins
    assert not data
    groups={k:summarize(v,pairs[k],k=='all' or k=='affected' or k.startswith(('goal/','signal/')))
            for k,v in sorted(records.items())}
    for k,g in groups.items():
        if k in previous['groups']:
            old=previous['groups'][k]
            assert old['count']==g['count'] and old.get('conflicts',0)==g['conflicts']
            for q,v in g['arms']['hybrid'].items():
                np.testing.assert_allclose(v,old['arms']['choose'][q],atol=1e-12)
    single=np.stack([np.sum(e,axis=0) for e in budget.values()])
    checks=dict(episodes,episodeOracleTop1=float(np.mean(single[:,1]/single[:,0])),
                episodeOracleRegret=float(np.mean(single[:,2]/single[:,0])),
                episodesBenefitingFromGoalOracle=int(single[:,3].sum()))
    a=groups['all']['arms']['goal']
    assert len(examples)==a['actionChanges']
    assert sum(min(ex['actual'])+.01>=ex['actual'][ex['actions'][1]] and
               min(ex['actual'])+.01<ex['actual'][ex['actions'][0]] for ex in examples)==a['wins']
    return dict(episodes=previous['episodes'],checks=checks,groups=groups,decisions=filehash(path)),examples

def main(check):
    lock=digest(verify('development'))
    assert lock==json.loads((EVIDENCE/'development-baselines.json').read_bytes())['lock']
    submissions=defaultdict(list)
    runs,examples={},{}
    for name in ('rapier','mujoco'):
        runs[name],examples[name]=run(name,submissions)
    paths=[]
    for method in ('goal','hybrid'):
        path=DEST/(method+'.jsonl')
        payload=''.join(json.dumps(r,allow_nan=False)+'\n' for r in submissions[method]).encode()
        if check:assert path.read_bytes()==payload
        else:path.write_bytes(payload)
        paths.append(path)
    official=evaluate('development',paths)['groups']
    for name,r in runs.items():
        print(name,r['checks'])
        for k,v in r['groups'].items():
            if k.startswith('family/'):
                for i,m in enumerate(('goal','hybrid')):
                    a=v['arms'][m]
                    np.testing.assert_allclose([a[x] for x in ('top1','top3','regret')],
                                               official[k]['worldMeans'][i][:3],atol=1e-12)
            if k=='all' or k.startswith('signal/'):
                g=v['arms']['goal']
                print(k,v['count'],round(g['top1']*100,3),g['top1Diff'],g['wins'],g['losses'])
    result=dict(split='development',lock=lock,runs=runs,overall=official['overall'])
    dest=EVIDENCE/'goal-selection.json'
    cases=DEST/'changes.json'
    if check:assert json.loads(cases.read_bytes())==examples
    else:cases.write_text(json.dumps(examples,allow_nan=False))
    if check:assert json.loads(dest.read_bytes())==result
    else:dest.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')

if __name__=='__main__':main('--check' in sys.argv)
