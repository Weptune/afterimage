"""Exploratory post-forecast controls. Unlike the primary study, these spend extra menus."""
import json
import sys
from collections import defaultdict,Counter
import numpy as np
from protocol import EVIDENCE,digest,jobs
from goal_predictions import DEST
from goal_select import SIGNAL
from evaluate import evaluate
from baseline_report import paired
from build import verify

MODES=('hybrid','goal','veto','equal','trust','trustGoal','two','twoGoal','physics')

def decide(scores,errors,goals,choices,account=None):
    # Each model predicts a regret vector on the same menu. The outcome is
    # always one model's first choice, never a new command or a mixed ranking.
    n=len(goals)
    gap=scores.max(-1,keepdims=True)-scores
    scale=gap.max(-1,keepdims=True)
    risk=np.divide(gap,scale,out=np.zeros_like(gap),where=scale>.01)
    leaders=scores.argmax(-1)
    old=np.array(choices['hybrid'])
    goal=np.array(choices['goal'])
    base=np.mean(errors['hybrid'],axis=1)
    def unit(x):return x/max(x.mean(),1e-12)
    def weights(x):
        w=1./np.maximum(1e-12,x)
        return w/w.sum()
    def choose(j,loss,candidates=range(3)):
        # Prefer the original model when the risk is identical.
        return min(candidates,key=lambda m:(loss[leaders[m,j]],m!=old[j],base[m],m))
    routes=dict(hybrid=old,goal=goal,veto=old.copy(),equal=[],trust=[],trustGoal=[],two=[],twoGoal=[],physics=[])
    best_two=np.argsort(base,kind='stable')[:2]
    skip={'two':[],'twoGoal':[]}
    for j,k in enumerate(goals):
        r=risk[:,j]
        signal=SIGNAL.get(k)
        feature=k if signal=='velocity' else signal
        prior=unit(base)
        blend=prior+unit(np.mean(errors[feature],axis=1)) if feature else prior
        routes['equal'].append(choose(j,r.mean(0)))
        routes['trust'].append(choose(j,weights(prior)@r))
        routes['trustGoal'].append(choose(j,weights(blend)@r))
        for key,idx,evidence in [('two',best_two,prior),('twoGoal',best_two,blend),
                                 ('physics',np.array([0,1]),prior)]:
            w=weights(evidence[idx])
            model=choose(j,w@r[idx],idx)
            routes[key].append(model)
            if key in skip:
                # Under a second model's [0,1] normalized loss, no other action can
                # improve by more than w[1]. Only consult the first menu for this test.
                first_gap=np.partition(r[idx[0]],1)[1]
                certain=first_gap*w[0]>w[1]+1e-12
                if certain:assert model==idx[0]
                skip[key].append(certain)
        a,b=old[j],goal[j]
        if a!=b:
            # Require a smaller normalized downside across just these two models.
            penalty=r[[a,b]].mean(0)
            if penalty[leaders[b,j]]<penalty[leaders[a,j]]:routes['veto'][j]=b
    assert all(len(route)==n for route in routes.values())
    if account is not None:
        account['requests']+=n
        account['episodes']+=1
        for k,flags in skip.items():
            account[k+'SingleMenuRequests']+=int(sum(flags))
            account[k+'SingleMenuEpisodes']+=int(all(flags))
    return routes

def select_forecasts(check):
    counts=defaultdict(Counter)
    savings=defaultdict(Counter)
    rows=defaultdict(list)
    for engine in ('rapier','mujoco'):
        with (DEST/(engine+'.jsonl')).open() as f:
            for rec in map(json.loads,f):
                scores=np.array(rec['scores'])
                routes=decide(scores,rec['signals'],rec['goals'],rec['choices'],savings[engine])
                for method in MODES:
                    selected=scores[routes[method],np.arange(len(rec['goals']))]
                    rows[method].append(dict(id=rec['id'],scores=selected.tolist()))
                    menus=len(set(routes['goal'])) if method in ('veto','goal') else dict(hybrid=1,two=2,twoGoal=2,physics=2).get(method,3)
                    counts[engine][method]+=menus
    paths={}
    for m,records in rows.items():
        out=DEST/(m+'.jsonl')
        payload=''.join(json.dumps(row,allow_nan=False)+'\n' for row in records).encode()
        if check or m in ('hybrid','goal'):assert out.read_bytes()==payload
        else:out.write_bytes(payload)
        paths[m]=out
    return paths,counts,savings

def main(check):
    paths,counts,savings=select_forecasts(check)
    from evaluate import read_submission,quality,labels
    predictions=[read_submission(paths[m]) for m in MODES]
    groups=defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
    for row in labels('development'):
        scores=np.array([p.pop(row['id']) for p in predictions])
        for i,(target,k) in enumerate(zip(row['cost'],row['rules'],strict=True)):
            c=np.asarray(target)
            if np.ptp(c)<=.01:continue
            results=np.array([quality(c,x) for x in scores[:,i]])
            for group in ('all','goal/'+k,'environment/'+row['environment'],'mechanism/'+row['mechanism']):
                groups[row['engine']][group][row['source']].append(results)
    assert all(not p for p in predictions)
    result=dict(lock=digest(verify('development')),runs={})
    for engine,tests in groups.items():
        summaries={}
        order=[digest(j['source']+'/scene') for j in jobs('development') if j['engine']==engine]
        assert set(order)==set(tests['all'])
        for group,worlds in tests.items():
            means=np.array([np.mean(worlds[key],axis=0) for key in order if key in worlds])
            summary={}
            for i,m in enumerate(MODES):
                stats=means[:,i].mean(0)
                summary[m]=dict(top1=float(stats[0]),top3=float(stats[1]),regret=float(stats[2]),
                                diff=paired(means[:,i,0],means[:,0,0]),
                                regretDiff=paired(means[:,i,2],means[:,0,2]))
            for lhs,rhs in [('trustGoal','trust'),('trust','two'),('two','physics'),('twoGoal','two')]:
                x,y=[MODES.index(m) for m in (lhs,rhs)]
                summary[lhs]['versus'+rhs.title()]=dict(top1=paired(means[:,x,0],means[:,y,0]),
                                                        regret=paired(means[:,x,2],means[:,y,2]))
            summaries[group]=summary
        result['runs'][engine]=dict(menus=dict(counts[engine]),bounds=dict(savings[engine]),groups=summaries)
        print(engine,counts[engine])
        for k,v in summaries['all'].items():
            print(k,np.round([100*v[x] for x in ('top1','top3','regret')],3),
                  np.round(100*np.array(v['diff']['interval95']),3),
                  np.round(100*np.array(v['regretDiff']['interval95']),3))
    for method in ('veto','trust','trustGoal'):
        result[method]=evaluate('development',[paths[method],paths['hybrid']])['groups']['overall']
    dest=EVIDENCE/'goal-risk.json'
    if check:assert result==json.loads(dest.read_bytes())
    else:dest.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')

if __name__=='__main__':main('--check' in sys.argv)
