"""Offline paired scoring. Only this stage compares recommendations with the hidden laws."""
from collections import Counter
from contextlib import ExitStack
import json
import sys
import numpy as np
from protocol import digest
from external_run import load_panel,public,filehash,PANEL
from external_sources import ROOT,EVIDENCE,verify
from future_benchmark import versions
from future_menus import menu,OUT,COUNT
from gpu_planner import priority

BUDGETS=(12,24,48,96,192,256)
PRIMARY=('simulation','ranking','generation','calibration','verification','seedWait',
         'prepared','ms','reachMs')
TIMES=PRIMARY+('native','nativePrepared','reachTotal','ms48','ms96','prepared48','prepared96')


def stats(x):
    return dict(mean=float(np.mean(x)),median=float(np.median(x)),p90=float(np.percentile(x,90)),
                maximum=float(np.max(x)),under200=int(np.sum(np.array(x)<=200)),
                under500=int(np.sum(np.array(x)<=500)))


def metrics(costs,selected):
    span=np.ptp(costs,1)
    best=costs.min(1)
    loss=np.array([costs[np.arange(len(s)),s]-best for s in selected.values()])
    good=span>.01
    return good,np.stack((loss<=.01,loss==0,loss/np.where(good,span,1)),axis=-1)


def aggregate(blocks,names):
    # Each independent unit here is a world. All goals and paired variants stay together.
    x=np.array([np.concatenate(group,axis=1).mean(axis=1) for group in blocks])
    ix=np.random.default_rng(7918).integers(0,len(x),(10000,len(x)))
    result={}
    for i,key in enumerate(names):
        a=x[:,i]
        value=dict(zip(('top','exact','regret'),a.mean(0).tolist()))
        for tag in ('full','first24','first12'):
            if tag not in names:continue
            d=a[:,0]-x[:,names.index(tag),0]
            value['vs_'+tag]=dict(delta=float(d.mean()),interval=np.percentile(d[ix].mean(1),[2.5,97.5]).tolist())
        result[key]=value
    return result


def score():
    lock=verify()
    sources=versions()
    files=[]
    methods=Counter()
    grouped={name:[] for name in ('matched','hidden','reachMatched','reachHidden')}
    changes=Counter()
    informative=Counter()
    contact=Counter()
    endpoints=[]
    alltime=[]
    for e in load_panel():
        if e['engine']!='rapier':continue
        name=e['id']
        paths=[OUT/(name+'-'+k+'.npz') for k in ('reference','truth','screen','budgets')]
        with ExitStack() as stack:
            ref,truth,actual,budgets=[stack.enter_context(np.load(path)) for path in paths]
            assert actual['source']==budgets['source']==digest(sources)
            assert actual['device']==budgets['device']
            device=str(actual['device'])
            f=dict(id=name,triangles=e['triangles'],setup=float(actual['registration']),
                   gpuSetup=float(actual['gpuSetup']),peak=int(actual['peak']),reserved=int(actual['reserved']),
                   artifacts=[filehash(p) for p in paths],episodes=[])
            per={k:[] for k in grouped}
            private=ROOT/(name+'-private.json')
            assert filehash(private)==e['private']
            labels=json.loads(private.read_bytes())
            for j,row in enumerate(public(e)):
                k=str(j)
                for data in (ref,truth,actual):
                    assert row['id']==data[k+'id'] and digest(menu(row))==data[k+'menu']
                assert ref[k+'program']==actual[k+'program'] and ref[k+'method']==actual[k+'method']
                method=str(ref[k+'method'])
                methods[method]+=1
                costs=ref[k+'cost']
                hidden=truth[k+'cost']
                np.testing.assert_array_equal(hidden[:,:12],labels[j]['cost'])
                estimate=actual[k+'cost']
                assert costs.shape==hidden.shape==estimate.shape==(11,COUNT)
                assert all(np.isfinite(v).all() for v in (costs,hidden,estimate))
                order=priority(estimate)
                choices=actual[k+'choices']
                assert np.array_equal(choices,np.sort(order[:24]))
                np.testing.assert_array_equal(costs[:,choices],actual[k+'verified'])
                single=actual[k+'reachChoices']
                assert np.array_equal(single,np.sort(priority(estimate[:1],0)[:6]))
                np.testing.assert_array_equal(costs[0,single],actual[k+'reachCosts'])
                def pick(idx):
                    ids=np.sort(idx)
                    return ids[costs[:,ids].argmin(1)]
                selections=dict(first12=costs[:,:12].argmin(1),first24=costs[:,:24].argmin(1),
                                gpu=estimate.argmin(1),screen=pick(choices),full=costs.argmin(1))
                for b in BUDGETS:
                    selections['budget'+str(b)]=pick(order[:b])
                assert np.array_equal(selections['screen'],actual[k+'selected'])
                assert np.all(costs[:,choices].min(1)<=costs[:,:12].min(1))
                reach={m:s[:1] for m,s in selections.items() if m in ('first12','first24','gpu','screen','full')}
                reach['six']=pick(single)[:1]
                assert int(reach['six'][0])==actual[k+'reach']
                for target,values,decisions in [('matched',costs,selections),('hidden',hidden,selections),
                                                ('reachMatched',costs[:1],reach),('reachHidden',hidden[:1],reach)]:
                    good,q=metrics(values,decisions)
                    per[target].append(q[:,good,:])
                    informative[target]+=int(good.sum())
                    if target=='hidden':
                        ok=q[:,:,0].astype(bool)
                        for base in ('first12','first24','full'):
                            b=ok[list(decisions).index(base)]
                            a=ok[list(decisions).index('screen')]
                            changes[base+'Wins']+=int((good&a&~b).sum())
                            changes[base+'Losses']+=int((good&~a&b).sum())
                impact=[g['kind'] for g in row['packet']['goals']].index('impact')
                hit,guess=costs[impact]==0,estimate[impact]==0
                contact.update(dict(positive=int(hit.sum()),predicted=int(guess.sum()),correct=int((hit&guess).sum())))
                p=actual[k+'frames']
                native=ref[k+'frames']
                assert p.shape==native.shape and np.isfinite(p).all()
                err=np.linalg.norm(p[:,-1,0]-native[:,-1,0],axis=-1)
                endpoints.extend(err.tolist())
                times={key:float(actual[k+key]) for key in PRIMARY}
                for count in (48,96):
                    tag=k+'_'+str(count)+'_'
                    assert budgets[tag+'id']==row['id'] and budgets[tag+'menu']==ref[k+'menu']
                    assert budgets[tag+'program']==ref[k+'program']
                    np.testing.assert_array_equal(budgets[tag+'estimated'],estimate)
                    idx=np.sort(order[:count])
                    np.testing.assert_array_equal(budgets[tag+'choices'],idx)
                    np.testing.assert_array_equal(budgets[tag+'scores'],costs[:,idx])
                    times['ms'+str(count)]=float(budgets[tag+'elapsed'])
                    times['prepared'+str(count)]=float(budgets[tag+'prepared'])
                times.update(native=float(ref[k+'ms']),nativePrepared=float(ref[k+'ms']-ref[k+'calibration']),
                             reachTotal=times['calibration']+times['reachMs'])
                assert all(np.isfinite(x) and x>=0 for x in times.values())
                alltime.append(times)
                f['episodes'].append(dict(id=row['id'],seconds=row['packet']['seconds'],method=method,
                    timing=times,verified=choices.tolist(),selected=selections['screen'].tolist(),
                    reach=int(reach['six'][0]),best=selections['full'].tolist(),endError=float(np.median(err))))
            for key,g in per.items():
                grouped[key].append(g)
                f[key]=dict(zip(reach if key.startswith('reach') else selections,
                                np.concatenate(g,axis=1)[:,:,0].mean(1).tolist()))
            files.append(f)
    assert len(files)==16 and len(alltime)==128
    summary={key:aggregate(group,list(reach if key.startswith('reach') else selections))
             for key,group in grouped.items()}
    timing={key:stats([t[key] for t in alltime]) for key in TIMES}
    return dict(device=device,panel=filehash(PANEL),sources=sources,weights=lock['weights']['rapier'],
                methods=dict(methods),count=COUNT,informative=dict(informative),comparisons=summary,
                changes=dict(changes),timing=timing,contacts=dict(contact),
                endpointQuantiles=np.percentile(endpoints,[50,90,99]).tolist(),files=files)


if __name__=='__main__':
    d=score()
    dest=EVIDENCE/'batched-futures.json'
    if '--check' in sys.argv:
        assert d==json.loads(dest.read_bytes())
    else:
        dest.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
    for k,v in d['timing'].items():
        print(k,round(v['median'],1),round(v['mean'],1),round(v['p90'],1))
    for k,v in d['comparisons'].items():print(k,{m:round(s['top']*100,2) for m,s in v.items()})
    print('Verified 128 menus, 21,504 native shortlist checks and 768 separate reach checks.')
