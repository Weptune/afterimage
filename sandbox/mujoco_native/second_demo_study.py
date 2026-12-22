"""One recording, a random second or a chosen second. Same estimator, search and goals in every arm.

python second_demo_study.py OUT.json --reps 0 --noise 0        the archived 30 hidden worlds
python second_demo_study.py OUT.json --reps 1,2,3 --noise .005  fresh hidden worlds
"""
import argparse
from copy import copy
import json
from multiprocessing import Pool
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

from blind_panel import SEEDS, SHIFTS, STAGES, TASKS, manifest
from blind_search import measure, search
from model import mj, np
from scenario import Search
from second_demo import Body, World, fit, goal_gradient, rank
from worker import controller, state

RANDOM=4
EXTRA=8
NAMES=list(TASKS)


def assess(m,task,recipe):
    q=dict(start=0,steps=task['steps'],mode='direct',kp=42,kd=9,budget=1,stages=STAGES,rules=task['rules'])
    return Search(SimpleNamespace(m=m,samples={0:state(m,mj.MjData(m))}),q,controller).assess(recipe)


def run(job):
    i,shift,rep,noise,extra=job
    begin=perf_counter()
    w=World(NAMES[i],i,shift,rep,noise)
    body=Body(w.base,w.ids)
    tasks=manifest()[w.name]['tasks']
    sigma=max(noise,.001)
    first=w.record(0)
    draw=np.r_[np.log(w.draw['mass']),np.log(w.draw['gravity']),np.log(w.draw['friction'])]
    attempts=[]
    seconds={}

    def solve(arm,m,goals=(0,1)):
        plans={}
        for g in goals:
            for seed in SEEDS:
                plan,_=search(m,tasks[g],seed,'native')
                plans.setdefault(g,plan)
                if plans[g] is None:
                    plans[g]=plan
                proof=measure(w.truth,tasks[g],plan)
                attempts.append(dict(arm=arm,goal=g,seed=seed,plan=plan,
                                     ok=bool(proof and proof.get('outcome',{}).get('ok'))))
        return plans

    solve('nominal',w.base)
    solve('informed',w.truth)
    t=perf_counter()
    x1=fit(body,[first],sigma)
    seconds['fitOne']=perf_counter()-t
    m1=copy(body.set(x1))
    plans=solve('one',m1)
    G=[goal_gradient(body,x1,tasks[g],plans[g],assess) if plans[g] else None for g in (0,1)]
    t=perf_counter()
    table=rank(body,x1,w,first,sigma,G)
    seconds['choose']=perf_counter()-t
    options=[r[0] for r in table]
    general=max(table,key=lambda r:r[1])[0]
    goal=[max(table,key=lambda r:(r[2][g],r[1]))[0] for g in (0,1)]
    rng=np.random.default_rng([7,i,rep,SHIFTS.index(shift)])
    chance=rng.choice(options,RANDOM,replace=False).tolist()
    many=rng.choice(options,EXTRA,replace=False).tolist()
    # Every request is fixed above, before any second recording exists.
    cache={}
    errors={'one':float(abs(x1-draw)[:-2].mean())}
    def model(p):
        if p not in cache:
            clip=w.record(p)
            t=perf_counter()
            x=fit(body,[first,clip],sigma,x1) if clip else x1      # A failed recording teaches nothing.
            seconds.setdefault('fitTwo',[]).append(perf_counter()-t)
            cache[p]=(copy(body.set(x)),float(abs(x-draw)[:-2].mean()))
        return cache[p]
    solve('general',model(general)[0])
    errors['general']=model(general)[1]
    for g in (0,1):
        solve('goal',model(goal[g])[0],(g,))
    errors['goal']=[model(p)[1] for p in goal]
    for k,p in enumerate(chance):
        solve('random'+str(k),model(p)[0])
    errors['random']=[model(p)[1] for p in chance]
    if extra:
        x=fit(body,[first]+[c for c in map(w.record,many) if c],sigma,x1)
        errors['many']=float(abs(x-draw)[:-2].mean())
        solve('many',body.set(x))
    seconds['total']=perf_counter()-begin
    return dict(world=w.name,index=i,shift=shift,rep=rep,noise=noise,general=general,goal=goal,random=chance,
                many=many,table=table,massError=errors,seconds=seconds,attempts=attempts)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--reps',default='0')
    p.add_argument('--noise',type=float,default=0.)
    p.add_argument('--extra',action='store_true',help='Also fit eight random extra recordings')
    p.add_argument('--workers',type=int,default=2)
    a=p.parse_args()
    # Slow bodies first keeps both workers busy.
    jobs=[(i,s,int(r),a.noise,a.extra) for r in a.reps.split(',') for i in reversed(range(len(NAMES))) for s in SHIFTS]
    rows=json.loads(a.out.read_text()) if a.out.exists() else []
    done={(r['index'],r['shift'],r['rep']) for r in rows}
    jobs=[j for j in jobs if (j[0],j[1],j[2]) not in done]
    with Pool(a.workers) as pool:
        for r in pool.imap_unordered(run,jobs):
            rows.append(r)
            part=a.out.with_suffix('.partial')
            part.write_text(json.dumps(rows,separators=(',',':')))
            part.replace(a.out)
            print(len(rows),r['world'],r['shift'],r['rep'],round(r['seconds']['total'],1),flush=True)
