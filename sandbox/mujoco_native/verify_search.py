"""Independent terminal-state and task checks using the original files on disk."""
from collections import defaultdict
from statistics import median
import math
import sys

import mujoco as mj
import numpy as np

from search_panel import OUT, PANEL, ARMS, SEEDS, STAGES, BUDGET, CACHE, sources, json


def check(r,m):
    proof=r['proof']
    recipe=proof['recipe']
    assert recipe['mode']=='direct'
    assert proof['verification']['ok'] and proof['verification']['goal']['ok']
    schedule={row['tick']:row['values'] for row in recipe['schedule']}
    u=recipe['values']
    d=mj.MjData(m)
    view=mj.MjData(m)
    mj.mj_forward(m,view)
    start=view.xpos.copy()
    tip=view.site('tip').xpos[2] if r['world']=='acrobot' else None
    heights={'acrobot':'site tip','humanoid':'head','quadruped':'torso','humanoid_CMU':'root'}
    def height():
        obj=heights.get(r['world'])
        if not obj:
            return 0.
        return view.site('tip').xpos[2] if obj=='site tip' else view.body(obj).xpos[2]
    minimum=height()
    contact=False
    for t in range(r['steps']):
        u=schedule.get(t,u)
        d.ctrl[:]=u
        mj.mj_step(m,d)
        mj.mj_copyData(view,m,d)
        mj.mj_forward(m,view)
        minimum=min(minimum,height())
        if r['world']=='manipulator':
            # Bodies 1..9 are the arm chain, body 10 is the ball.
            for c in view.contact:
                a,b=sorted(m.geom_bodyid[c.geom])
                if c.dist<=0 and 1<=a<=9 and b==10:
                    contact=True
    assert not np.any(d.warning.number)
    err=max(float(np.max(abs(getattr(d,k)-proof[k]),initial=0.)) for k in ['qpos','qvel','act'])
    assert err<=1e-9
    def angle(name,degrees):
        return abs(math.degrees(d.joint(name).qpos[0])-degrees)<=5
    def slide(name,v):
        return abs(d.joint(name).qpos[0]-v)<=.01
    def dx(name):
        return view.body(name).xpos[0]-start[m.body(name).id,0]
    def move(name,value):
        return abs(dx(name)-value)<=min(.01,.1*value)
    # Same ordering as the locked prompts. No use of compiler rules or worker monitor here.
    tests={
        'acrobot':[lambda:angle('elbow',40),lambda:abs(tip-view.site('tip').xpos[2]-.30)<=.01,
                   lambda:angle('shoulder',-20) and minimum>2],
        'point_mass':[lambda:move('pointmass',.06),lambda:slide('root_y',-.08),
                      lambda:slide('root_x',.05) and slide('root_y',-.04)],
        'fish':[lambda:angle('tail1',25),lambda:dx('torso')>=.02,
                lambda:angle('tail_twist',-15) and angle('finleft_pitch',20)],
        'manipulator':[lambda:move('hand',.15),lambda:angle('arm_elbow',35),lambda:contact],
        'stacker':[lambda:angle('arm_wrist',-40),lambda:dx('hand')>=.2,
                   lambda:np.linalg.norm(view.body('hand').xpos-view.body('box0').xpos)<=.15],
        'humanoid':[lambda:move('torso',.05),lambda:angle('right_knee',-35),lambda:dx('torso')>=.05 and minimum>1.25],
        'quadruped':[lambda:dx('torso')>=.05,lambda:angle('knee_front_left',30),lambda:move('torso',.08) and minimum>.25],
        'humanoid_CMU':[lambda:angle('ltibiarx',30),lambda:move('root',.05),lambda:dx('root')>=.05 and minimum>.7]
    }
    index=PANEL[r['world']].index((r['steps'],r['prompt']))
    assert tests[r['world']][index](),(r['world'],r['prompt'])
    return err


def summarize(rows):
    times=[r['ms'] for r in rows]
    wins=sum(r['solved'] for r in rows)
    return dict(solved=wins,total=len(rows),seconds=round(sum(times)/1000,3),
                medianMs=round(median(times),2),meanMs=round(sum(times)/len(times),2),
                solvesPerSec=round(1000*wins/sum(times),3),nativeTrials=sum(r['verifiedTrials'] for r in rows),
                screened=sum(r['screen']['screened'] for r in rows if r['screen']))


def main():
    sources()
    prefix='properties-' if 'properties-' in sys.argv else ''
    report=json.loads((OUT/(prefix+'runs.json')).read_bytes())
    plan=report['plan']
    assert plan==json.loads(json.dumps(dict(panel=PANEL,arms=ARMS,seeds=SEEDS,budget=BUDGET,stages=STAGES)))
    rows=report['runs']
    checkpoint=json.loads((OUT.parent/'afterimage-gen2-factorial/d24p0w384r5.json').read_bytes())
    warm=[r for r in rows if not r['cold']]
    models={k:mj.MjModel.from_xml_path(str(CACHE/(k+'.xml'))) for k in PANEL}
    pairs=defaultdict(dict)
    errors=[]
    for r in rows:
        assert r.get('method',r['strategy'])==('properties' if prefix and r['strategy']=='v2' else r['strategy'])
        assert r['verifiedTrials']<=r['proposed']<=BUDGET and r['seed'] in SEEDS
        assert (r['steps'],r['prompt']) in PANEL[r['world']]
        assert r['solved']==('proof' in r)
        if r['strategy']=='native':
            assert r['screen'] is None and r['verifiedTrials']==r['proposed']
        elif not r['hold']:
            s=r['screen']
            assert s['screened']+1==r['proposed']
            if r['strategy']=='v2':
                assert s['weights']==checkpoint['weights']
                assert (s['maxForce'] is None)==bool(prefix)
            else:
                assert 'weights' not in s
        if r['solved']:
            errors.append(check(r,models[r['world']]))
        if not r['cold']:
            pairs[r['world'],r['prompt'],r['seed']][r['strategy']]=r
    assert len(pairs)==len(SEEDS)*sum(map(len,PANEL.values())) and all(set(v)==set(ARMS) for v in pairs.values())
    assert len(rows)==len(ARMS)*(len(pairs)+len(PANEL))
    assert all(len({r['hold'] for r in pair.values()})==1 for pair in pairs.values())
    assert all({r['strategy'] for r in rows if r['cold'] and r['world']==name}==set(ARMS) for name in PANEL)
    summary=dict(verified=len(errors),maxError=max(errors),held=sum(r['hold'] for r in warm if r['strategy']=='native'))
    for k,group in [('warm',warm),('first',[r for r in rows if r['cold']])]:
        summary[k]={a:summarize([r for r in group if r['strategy']==a]) for a in ARMS}
    summary['worlds']={w:{a:summarize([r for r in warm if r['strategy']==a and r['world']==w]) for a in ARMS} for w in PANEL}
    summary['bySeed']={seed:{a:sum(r['solved'] for r in warm if r['strategy']==a and r['seed']==seed)
                             for a in ARMS} for seed in SEEDS}
    summary['unstableScreens']={a:sum(r['screen']['discardedUnstable'] for r in warm if r['strategy']==a
                                      and r['screen']) for a in ARMS}
    summary['nativeWarnings']=sum(r['unstable'] for r in rows)
    for a in ('native','coarse'):
        both=[p for p in pairs.values() if p[a]['solved'] and p['v2']['solved']]
        summary['vs_'+a]=dict(v2Only=sum(p['v2']['solved'] and not p[a]['solved'] for p in pairs.values()),
            baselineOnly=sum(p[a]['solved'] and not p['v2']['solved'] for p in pairs.values()),both=len(both),
            commonMedianMs={k:median(p[k]['ms'] for p in both) for k in [a,'v2']},
            fasterOnCommon=sum(p['v2']['ms']<p[a]['ms'] for p in both))
    info=[r['screen'] for r in warm if r['strategy']=='v2' and r['screen']]
    summary.update(modelMedianMs=median(s['modelMs'] for s in info),peakMiB=max(s['peakMiB'] for s in info),
                   firstRankChanged=sum(p['v2']['screen']['firstRanking']!=p['coarse']['screen']['firstRanking']
                                        for p in pairs.values() if p['v2']['screen']))
    (OUT/(prefix+'summary.json')).write_text(json.dumps(summary,indent=2)+'\n')
    print({k:v for k,v in summary.items() if k!='worlds'})


if __name__=='__main__':
    main()

