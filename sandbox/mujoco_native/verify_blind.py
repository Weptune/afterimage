"""Replay every submitted action from disk and check the task without the search engine."""
from collections import defaultdict
from itertools import product
from statistics import mean, median
import math
import json
from model import mj, np
from blind_panel import OUT, ARMS, BUDGET, SEEDS, SHIFTS, TASKS, manifest, path
from demo_physics import Demo


def private_model(rec):
    m=mj.MjModel.from_xml_path(str(path(rec['world'])))
    draw=rec['draw']
    for b,ratio in zip(draw['ids'],draw['mass'],strict=True):
        m.body_mass[b]*=ratio
        m.body_inertia[b]*=ratio
    m.geom_friction[:,0]*=draw['friction']
    m.opt.gravity[2]*=draw['gravity']
    mj.mj_setConst(m,mj.MjData(m))
    return m


def demo_check(m,rec):
    d=mj.MjData(m)
    scratch=mj.MjData(m)
    observed=[]
    tick=0
    for t,ctrl in zip(rec['ticks'],rec['controls'],strict=True):
        d.ctrl[:]=ctrl
        while tick<t:
            mj.mj_step(m,d)
            tick+=1
        mj.mj_copyData(scratch,m,d)
        mj.mj_forward(m,scratch)
        observed.append(scratch.xipos[rec['draw']['ids']].copy())
    np.testing.assert_allclose(observed,rec['positions'],rtol=0,atol=1e-10)
    demo=Demo(np.array(rec['ticks'],dtype=int),np.array(rec['controls']),np.array(rec['positions']))
    assert demo.digest()==rec['demo'] and abs(tick*m.opt.timestep-1.5)<1e-8


def independent(m,row):
    proof=row['proof']
    world,g=row['world'],row['goal']
    steps=TASKS[world][g][0]
    recipe=row['recipe']
    assert recipe['mode']=='direct'
    u=recipe['values']
    changes={r['tick']:r['values'] for r in recipe['schedule']}
    assert len(changes)==len(recipe['schedule']) and all(0<t<steps for t in changes)
    d=mj.MjData(m)
    v=mj.MjData(m)
    mj.mj_forward(m,v)
    start=v.xpos.copy()
    check_height=world in ('ant','walker2d_v5') and g==1
    minimum=v.body('torso').xpos[2] if check_height else None
    for t in range(steps):
        u=changes.get(t,u)
        d.ctrl[:]=u
        mj.mj_step(m,d)
        if check_height or t+1==steps:
            mj.mj_copyData(v,m,d)
            mj.mj_forward(m,v)
            if check_height:
                minimum=min(minimum,v.body('torso').xpos[2])
    if proof.get('unstable'):
        assert np.any(d.warning.number) and not row['ok']
        return 0.
    assert not np.any(d.warning.number)
    err=max(float(np.max(abs(getattr(d,k)-proof[k]),initial=0)) for k in ('qpos','qvel'))
    assert err<=1e-9
    def dx(name,axis=0):
        return v.body(name).xpos[axis]-start[m.body(name).id,axis]
    def angle(j,t):
        return abs(math.degrees(d.joint(j).qpos[0])-t)<=5
    # Direct task checks deliberately independent of the parser and Monitor.
    predicates={
        'inverted_pendulum':[lambda:abs(d.joint('slider').qpos[0]-.18)<=.01,lambda:angle('hinge',-30)],
        'inverted_double_pendulum':[lambda:abs(dx('cart')-.25)<=.01,lambda:angle('hinge2',30)],
        'reacher':[lambda:angle('joint1',-55),lambda:np.linalg.norm(v.body('fingertip').xpos-v.body('target').xpos)<=.06],
        'pusher_v5':[lambda:angle('r_shoulder_pan_joint',20),lambda:dx('tips_arm',1)>=.08],
        'swimmer':[lambda:angle('motor1_rot',35),lambda:dx('torso')>=.03],
        'half_cheetah':[lambda:angle('bthigh',30),lambda:abs(dx('torso')-.2)<=.01],
        'ant':[lambda:angle('hip_1',20),lambda:dx('torso')>=.08 and minimum>.25],
        'hopper':[lambda:angle('foot_joint',25),lambda:abs(dx('torso')-.08)<=.008],
        'walker2d_v5':[lambda:angle('thigh_joint',-30),lambda:dx('torso')>=.08 and minimum>.8],
        'humanoid':[lambda:angle('right_knee',-30),lambda:abs(dx('torso')-.05)<=.005]
    }
    assert bool(predicates[world][g]())==row['ok']==proof['outcome']['ok'],row
    return err


def describe(rows,est):
    ok=sum(r['ok'] for r in rows)
    costs=[e['ms'] for e in est]
    query=[r['searchMs']+r['executeMs'] for r in rows]
    first=[r['total'] for r in rows]
    full=sum(costs)+sum(query)
    result=dict(wins=ok,n=len(rows),submitted=sum(r['predicted'] for r in rows),
                hold=sum(r['ok'] and r['predictedHold'] for r in rows),
                warningTrials=sum(r['warnings'] for r in rows),
                warningDrafts=sum(r['draftWarnings'] for r in rows),
                warningExecutions=sum(bool((r['proof'] or {}).get('unstable')) for r in rows),
                calibrationMedianMs=median(costs),searchMedianMs=median(r['searchMs'] for r in rows),
                warmMedianMs=median(query),firstMedianMs=median(first),firstMeanMs=mean(first),
                batchSeconds=full/1000,batchSolvesPerSec=1000*ok/full,
                batchMeanMs=full/len(rows),firstSolvesPerSec=1000*ok/sum(first))
    for metric in ['demoRMSE','probeRMSE','massLogMAE','gravityError','frictionMAE']:
        data=[e[metric] for e in est if e[metric] is not None]
        result[metric]=dict(n=len(data),median=median(data),mean=mean(data))
    return result


def compare(pairs,arm):
    both=[p for p in pairs.values() if p['v2']['ok'] and p[arm]['ok']]
    gaps=[]
    for w in TASKS:
        subset=[p for key,p in pairs.items() if key[0]==w]
        gaps.append(mean(int(p['v2']['ok'])-int(p[arm]['ok']) for p in subset))
    rng=np.random.default_rng(702)
    bootstrap=rng.choice(gaps,size=(20000,len(TASKS)),replace=True).mean(1)*100
    return dict(v2Only=sum(p['v2']['ok'] and not p[arm]['ok'] for p in pairs.values()),
                otherOnly=sum(p[arm]['ok'] and not p['v2']['ok'] for p in pairs.values()),
                pairedDifferencePP=mean(gaps)*100,worldBootstrap95PP=np.quantile(bootstrap,[.025,.975]).tolist(),
                both=len(both),v2FasterOnCommon=sum(p['v2']['total']<p[arm]['total'] for p in both),
                actionChanged=sum(p['v2']['recipe']!=p[arm]['recipe'] for p in pairs.values()),
                commonMedianFirstMs={a:median(p[a]['total'] for p in both) for a in ['v2',arm]})


def verify(strategy):
    panel=manifest()
    report=json.loads((OUT/(strategy+'-runs.json')).read_bytes())
    assert report['strategy']==strategy
    checkpoint=json.loads((OUT.parent/'afterimage-gen2-factorial/d24p0w384r5.json').read_bytes())
    clips={(rec['world'],rec['shift']):rec for rec in report['calibrations']}
    assert len(clips)==len(report['calibrations']) and set(clips)==set(product(panel,SHIFTS))
    errors=[]
    pairs=defaultdict(dict)
    for key,c in clips.items():
        m=private_model(c)
        demo_check(m,c)
        for a in ('v2','v2_null'):
            assert c['estimates'][a]['weights']==checkpoint['weights']
            # Without the ballistic prior, the frozen head bounds its log mass
            # correction to [-1.6, 1.6]. A feature-floor leak violates this bound.
            assert c['estimates'][a]['maxMassChange']<=math.expm1(1.6)+1e-5
        for r in report['runs']:
            if (r['world'],r['shift'])!=key:
                continue
            arm=r['method']
            assert r['demo']==c['demo'] and r['trials']<=r['proposed']<=BUDGET
            assert r['predicted']==(r['recipe'] is not None)==(r['proof'] is not None)
            if r['predicted']:
                errors.append(independent(m,r))
            else:
                assert not r['ok']
            if arm=='informed':
                assert r['ok']==r['predicted']
            r['total']=c['estimates'][arm]['ms']+r['searchMs']+r['executeMs']
            pair=pairs[(*key,r['goal'],r['seed'])]
            assert arm not in pair
            pair[arm]=r
    assert set(pairs)==set(product(panel,SHIFTS,range(2),SEEDS))
    assert all(set(p)==set(ARMS) for p in pairs.values())
    summary=dict(cold=report['cold'],cases=len(pairs),replays=len(errors),error=max(errors),methods={})
    active=[p for p in pairs.values() if not p['informed']['predictedHold']]
    summary['nontrivial']=dict(cases=len(active),wins={a:sum(p[a]['ok'] for p in active) for a in ARMS})
    summary['uniformMass']=[dict(world=c['world'],actualScale=c['draw']['mass'][0],
       v2MaxChange=c['estimates']['v2']['maxMassChange']) for c in clips.values() if c['shift']=='mass']
    for arm in ARMS:
        rows=[p[arm] for p in pairs.values()]
        estimates=[c['estimates'][arm] for c in clips.values()]
        s=summary['methods'][arm]=describe(rows,estimates)
        for name,options in [('world',panel),('shift',SHIFTS),('seed',SEEDS)]:
            s[name]={key:sum(r['ok'] for r in rows if r[name]==key) for key in options}
        print(arm,s['wins'],s['submitted'],*[round(s[k],3) for k in ('firstMedianMs','batchSeconds','batchSolvesPerSec')],
              s['shift'],s['seed'],flush=True)
    summary['paired']={a:compare(pairs,a) for a in ARMS if a!='v2'}
    if strategy=='coarse' and (OUT/'native-runs.json').exists():
        native=json.loads((OUT/'native-runs.json').read_bytes())
        assert {k:c['demo'] for k,c in clips.items()}=={
            (c['world'],c['shift']):c['demo'] for c in native['calibrations']}
    (OUT/(strategy+'-summary.json')).write_text(json.dumps(summary,indent=2)+'\n')
    print('Replayed',len(errors),'max error',max(errors))


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--strategy',default='native',choices=['native','coarse'])
    verify(p.parse_args().strategy)

