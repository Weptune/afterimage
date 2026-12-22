"""Score only completed external predictions. Never used by the predictor."""
from collections import defaultdict,Counter
import json
import sys
import numpy as np
from external_sources import ROOT,verify,LOCK,EVIDENCE
from external_run import load_panel,public,DEST,PANEL,subset,SEED,shape_scene,additional_order
from protocol import digest
from build import filehash
from evaluate import quality

NAMES=('hybrid','adaptive','two')
METRICS=('top1','top3','regret')
LAWS=('mass','quadratic drag','bounce + friction','shear')
def stats(array):
    return dict(zip(METRICS,np.mean(array,axis=0).tolist()))

def check_world(e,index,order):
    name=e['id']
    truth=ROOT/(name+'-private.json')
    assert filehash(truth)==e['private']
    forecast=DEST/(name+'.json')
    saved=json.loads(forecast.read_bytes())
    assert saved['panel']==filehash(PANEL) and saved['id']==name
    measured=DEST/'timings'/(name+'.json')
    full=json.loads(measured.read_bytes())
    assert all(full[k]==saved[k] for k in ('id','panel','device'))
    predictions=full['predictions']
    order.update(additional_order(index))
    rows=public(e)
    assert len(predictions)==len(rows)==len(saved['predictions'])==8
    # Expected random assignment, preserving second-menu counts by file and horizon.
    horizons=[row['packet']['seconds'] for row in rows]
    rates={h:np.mean([p['methods']['adaptive']['second'] for p,s in zip(predictions,horizons)
                      if s==h]) for h in set(horizons)}
    info=[]
    changes=Counter()
    timings=[]
    pairs=[]
    twins={}
    episodes=[]
    for j,(r,label,f) in enumerate(zip(rows,json.loads(truth.read_bytes()),predictions,strict=True)):
        assert r['id']==label['id']==f['id']==digest([name,j//2,j%2])
        assert (label['start'],label['side'])==divmod(j,2)
        methods=f['methods']
        assert sorted(methods)==sorted(NAMES)
        selected=methods['adaptive']['second']
        assert selected in (0,1) and methods['hybrid']['second']==0 and methods['two']['second']==1
        assert methods['adaptive']['scores']==methods['two' if selected else 'hybrid']['scores']
        packet=r['packet']
        goals=[g['kind'] for g in packet['goals']]
        actual=np.array(label['cost'])
        scores=np.array([methods[m]['scores'] for m in NAMES])
        assert actual.shape==(len(goals),12) and scores.shape==(3,len(goals),12)
        assert np.isfinite(actual).all() and np.isfinite(scores).all()
        initial=saved['predictions'][j]
        if j in subset(index):assert f==initial
        else:
            assert f['id']==initial['id']
            for m,v in methods.items():
                assert initial['methods'][m]==dict(scores=v['scores'],second=v['second'])
        assert list(methods)==order[j]
        ms=np.array([methods[m]['ms'] for m in NAMES])
        assert (ms>0).all() and np.isfinite(ms).all()
        timings.append(dict(index=j,seconds=packet['seconds'],second=selected,order=order[j],
                            original=j in subset(index),ms=dict(zip(NAMES,ms.tolist()))))
        checks=Counter()
        for i,k in enumerate(goals):
            cost=actual[i]
            first=scores[:,i].argmax(-1)
            best=cost<=cost.min()+.01
            if j%2==0:twins[k]=best,first
            else:
                prev,picked=twins.pop(k)
                if not (prev&best).any():pairs.append(prev[picked]&best[first])
            if np.ptp(cost)<=.01:continue
            q=np.array([quality(cost,s[i])[:3] for s in scores])
            assert np.array_equal(q[:,0],best[first])
            assert np.allclose(q[:,2],(cost[first]-cost.min())/np.ptp(cost))
            diff=q[2,0]-q[0,0]
            status='gain' if diff>0 else 'loss' if diff<0 else 'same'
            changes[('ran/' if selected else 'skipped/')+status]+=1
            checks[status]+=1
            keys=['all','goal/'+k,'horizon/'+str(packet['seconds']),'decision/'+('second' if selected else 'first')]
            if e['engine']=='rapier':keys.append('mechanism/'+LAWS[j//2])
            else:keys.append('payload/'+('light' if j%2==0 else 'heavy'))
            probability=rates[packet['seconds']]
            expected=(1-probability)*q[0]+probability*q[2]
            info.append((keys,np.vstack([q,expected])))
        episodes.append(dict(second=selected,changes=dict(checks),contacts=label['contacts']))
    assert not twins and len(timings)==8
    assert sorted(horizons)==[1.5]*4+[3]*4
    result=dict(id=name,device=saved['device'],archive=filehash(forecast),timingArchive=filehash(measured),informative=len(info),
                episodes=episodes,extra=sum(r['second'] for r in episodes),timed=timings,
                top={m:stats([v[i] for _,v in info]) for i,m in enumerate(NAMES)} if info else {})
    if e['engine']=='rapier':
        # Actual size of the mesh field with the frozen transport's UTF-8 JSON format.
        # Count the mesh only, excluding commands, materials, resets and return data.
        assert filehash(ROOT/(name+'-mesh.json'))==e['mesh']
        size=len(json.dumps(shape_scene(name)['meshes'],separators=(',',':'),allow_nan=False).encode())
        result.update(triangles=e['triangles'],contactRollouts=sum(r['contacts'] for r in episodes),
                      meshBytes=size,adaptiveBytes=[size*(8+3*r['second']) for r in timings])
    return result,info,changes,pairs

def summarize(block):
    # Draw matched worlds, keeping all correlated starts, menu scores and timings together.
    a=np.stack([np.mean(group,axis=0) for group in block.values()])
    ix=np.random.default_rng(75183).integers(0,len(a),(10000,len(a)))
    summary=dict(worlds=len(a),count=sum(len(x) for x in block.values()),
                 arms={m:stats(a[:,i]) for i,m in enumerate(NAMES)})
    summary['matchedRandom']=stats(a[:,3])
    for i in (0,2,3):
        delta=a[:,1]-a[:,i]
        key='vs_'+(NAMES+('matchedRandom',))[i]
        summary[key]={k:dict(delta=float(delta[:,j].mean()),
            interval95=np.percentile(delta[ix,j].mean(1),[2.5,97.5]).tolist()) for j,k in enumerate(METRICS)}
        if len(a)>1:summary[key]['leaveOneOutTop1']={name:float(np.delete(delta[:,0],w).mean()) for w,name in enumerate(block)}
    return summary

def speed(worlds,initial=False):
    cases=[[x for x in w['timed'] if not initial or x['original']] for w in worlds]
    t=np.array([[[x['ms'][m] for m in NAMES] for x in rows] for rows in cases])
    ix=np.random.default_rng(75183).integers(0,len(t),(10000,len(t)))
    result=dict(episodes=t.shape[0]*t.shape[1],timedExtras=sum(x['second'] for rows in cases for x in rows))
    second=np.array([[x['second'] for x in rows] for rows in cases],bool)
    for use,k in ((False,'skipped'),(True,'ran')):
        subset=t[second==use]
        if len(subset):
            result[k]=dict(count=len(subset),medianAdaptiveOverHybrid=float(np.median(subset[:,1]/subset[:,0])),
                           medianAdaptiveOverTwo=float(np.median(subset[:,1]/subset[:,2])))
    for i,k in enumerate(NAMES):
        vals=t[:,:,i]
        result[k]=dict(median=float(np.median(vals)),mean=float(vals.mean()),p90=float(np.percentile(vals,90)),
                       max=float(vals.max()))
        if i==1:continue
        adaptive=t[:,:,1]
        ratios=adaptive.mean(1)[ix].mean(1)/vals.mean(1)[ix].mean(1)
        result['vs_'+k]=dict(meanRatio=float(adaptive.mean()/vals.mean()),
            interval95=np.percentile(ratios,[2.5,97.5]).tolist(),
            medianPairedDeltaMs=float(np.median(adaptive-vals)),
            medianPairedRatio=float(np.median(adaptive/vals)),faster=int((adaptive<vals).sum()))
    return result

def evaluate_panel(panel):
    rng=np.random.default_rng(SEED)
    worlds=[]
    slices=defaultdict(lambda:defaultdict(list))
    counts=Counter()
    twins=[]
    for index,e in enumerate(panel):
        order={i:rng.permutation(NAMES).tolist() for i in subset(index)}
        w,info,ch,pairs=check_world(e,index,order)
        worlds.append(w)
        counts.update(ch)
        twins.extend(pairs)
        for keys,q in info:
            for k in keys:slices[k][w['id']].append(q)
    extra=sum(w['extra'] for w in worlds)
    episodes=len(worlds)*8
    result=dict(files=worlds,groups={k:summarize(group) for k,group in sorted(slices.items())},
                changes=dict(counts),conflicts=len(twins),episodes=episodes,second=extra,
                compared=len(worlds)*8*11,
                rollouts=dict(hybrid=12*episodes,adaptive=12*(episodes+extra),two=24*episodes),
                timing=speed(worlds),initialTiming=speed(worlds,True))
    assert result['timing']['timedExtras']==extra and result['timing']['episodes']==episodes
    if twins:result['bothCorrect']=dict(zip(NAMES,np.mean(twins,axis=0).tolist()))
    if panel[0]['engine']=='rapier':
        result['contactRollouts']=sum(w['contactRollouts'] for w in worlds)
        ordered=sorted(worlds,key=lambda w:w['triangles'])
        mid=len(ordered)//2
        result['lowerHalfBySize']=speed(ordered[:mid])
        result['upperHalfBySize']=speed(ordered[mid:])
    return result

def main():
    lock=verify()
    assert list(NAMES)==lock['policies']
    panel=load_panel()
    assert len({e['id'] for e in panel})==len(panel)
    assert len({e['geometry'] for e in panel if e['engine']=='rapier'})==sum(e['engine']=='rapier' for e in panel)
    results={k:evaluate_panel([e for e in panel if e['engine']==k]) for k in ('rapier','mujoco')}
    summary=dict(freeze=filehash(LOCK),panel=filehash(PANEL),runs=results)
    for k,r in results.items():
        print(k,r['episodes'],r['second'],r['groups']['all']['count'],r['groups']['all']['arms'])
        print(r['timing'])
    path=EVIDENCE/'external-budget.json'
    if '--check' in sys.argv:assert json.loads(path.read_bytes())==summary
    else:path.write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
