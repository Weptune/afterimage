"""Score the second-recording study against its stopping rule and replay every submitted plan.

Goal checks here are written separately from the planner's Monitor and read positions from a clean MuJoCo loop.
"""
from collections import defaultdict
import json
from pathlib import Path
import sys

from blind_panel import SEEDS, SHIFTS, TASKS, hidden, manifest, path
from model import mj, np

D=Path(__file__).resolve().parents[2]/'docs/evidence/afterimage-second-demo'
RANDOM=['random'+str(k) for k in range(4)]


def met(m,steps,rules,plan):
    d,v=mj.MjData(m),mj.MjData(m)
    changes={0:plan['values'],**{s['tick']:s['values'] for s in plan['schedule']}}
    def look():
        v.qpos[:]=d.qpos
        mj.mj_kinematics(m,v)
        return np.concatenate([v.xpos,v.geom_xpos,v.site_xpos])
    home=look()
    keep=[r for r in rules if r.get('always')]
    low={id(r):r['sign']*home[r['a'],2] for r in keep}
    for t in range(steps):
        if t in changes:
            d.ctrl[:]=changes[t]
        mj.mj_step(m,d)
        if keep:
            p=look()
            for r in keep:
                low[id(r)]=min(low[id(r)],r['sign']*p[r['a'],2])
    if d.warning.number.any() or not np.isfinite(d.qpos).all():
        return False
    p=look()
    for r in rules:
        k,a,x=r['kind'],r['a'],r['value']
        if k=='joint':
            ok=abs(d.qpos[m.jnt_qposadr[a]]-x)<=r['tolerance']
        elif k in ('move','displace'):
            delta=p[a]-home[a]
            s=r['axis']
            s=np.linalg.norm(delta) if not s else np.sign(s)*delta[abs(s)-1]
            ok=s>=x if k=='move' else abs(s-x)<=min(.01,.1*x)
        elif k=='near':
            ok=np.linalg.norm(p[a]-p[r['b']])<=x
        elif k=='height':
            ok=low[id(r)]>r['sign']*x if r['always'] else r['sign']*(p[a,2]-x)>0
        else:
            raise ValueError(k)
        if not ok:
            return False
    return True


def replay(rows):
    tasks=manifest()
    count=wrong=0
    for r in rows:
        m=mj.MjModel.from_xml_path(str(path(r['world'])))
        hidden(m,r['index']+1001*r['rep'],r['shift'])
        for a in r['attempts']:
            if a['plan'] is None:
                assert not a['ok']
                continue
            t=tasks[r['world']]['tasks'][a['goal']]
            count+=1
            wrong+=met(m,t['steps'],t['rules'],a['plan'])!=a['ok']
    return dict(replayed=count,disagreements=wrong)


def table(rows,reps):
    want={(w,s,r) for w in TASKS for s in SHIFTS for r in reps}
    got=[(r['world'],r['shift'],r['rep']) for r in rows]
    assert len(got)==len(want) and set(got)==want,'Missing or repeated worlds'
    wins=defaultdict(lambda:np.zeros(len(TASKS)))
    split=defaultdict(int)
    names=list(TASKS)
    for r in rows:
        assert len(r['attempts'])==6*(5+len(RANDOM))
        for a in r['attempts']:
            wins[a['arm']][names.index(r['world'])]+=a['ok']
            split[(r['shift'],'random' if a['arm'] in RANDOM else a['arm'])]+=a['ok']/(4 if a['arm'] in RANDOM else 1)
    wins['random']=sum(wins.pop(k) for k in RANDOM)/4
    return dict(wins),split


def compare(wins,a,b,n):
    """Percentage points, resampling whole models."""
    x=100*(wins[a]-wins[b])/n
    draw=np.random.default_rng(20261222).integers(len(x),size=(20000,len(x)))
    return dict(points=round(float(x.mean()),2),interval=np.percentile(x[draw].mean(1),[2.5,97.5]).round(2).tolist())


def report():
    out={}
    for name,reps in (('archived',[0]),('fresh',[1,2,3,4])):
        rows=json.loads((D/(name+'.json')).read_bytes())
        wins,split=table(rows,reps)
        n=6*len(SHIFTS)*len(reps)
        err=lambda k:round(float(np.median([np.mean(r['massError'][k]) for r in rows])),4)
        out[name]=dict(attempts=n*len(TASKS),wins={k:float(v.sum()) for k,v in wins.items()},
            byWorld={w:{k:float(v[i]) for k,v in wins.items()} for i,w in enumerate(TASKS)},
            byShift={s:{k:split[(s,k)] for k in wins} for s in SHIFTS},
            chosenMinusRandom=compare(wins,'goal','random',n),generalMinusRandom=compare(wins,'general','random',n),
            randomMinusOne=compare(wins,'random','one',n),informedMinusRandom=compare(wins,'informed','random',n),
            massError={k:err(k) for k in ('one','random','goal','general')},
            chooseSeconds=round(float(np.median([r['seconds']['choose'] for r in rows])),2),replay=replay(rows))
    f,a=out['fresh']['chosenMinusRandom'],out['archived']['chosenMinusRandom']
    out['rule']=dict(gain=f['points']>=3,interval=f['interval'][0]>0,archived=a['points']>=0)
    out['verdict']='PASS' if all(out['rule'].values()) else 'STOP'
    (D/'summary.json').write_text(json.dumps(out,indent=2)+'\n')
    return out


if __name__=='__main__':
    print(json.dumps(report(),indent=1))
