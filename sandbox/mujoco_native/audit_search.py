"""Diagnostic only. Score the same open-loop bank with and without V2.
Exact outcomes are measured after rankings are generated and never supplied as feedback.
"""
from copy import copy
import json
from model import np
from scenario import Search, build_recipe
from screen import Screen
from search_panel import OUT, SEEDS, STAGES, BUDGET, PANEL, CACHE, sources
from test_scenarios import package, Session, compile_prompt
from worker import controller


def audit(session,steps,prompt):
    rules=compile_prompt(session,prompt)['goal']['rules']
    job=Search(session,dict(strategy='v2',steps=steps,budget=BUDGET,stages=STAGES,start=0,
                            mode='direct',kp=42,kd=9,rules=rules,seed=SEEDS[0]),controller)
    job.baseline=job.assess(job.hold)
    job.tried=1
    if job.baseline['ok']:
        return dict(hold=True)
    m=session.m
    before=[a.copy() for a in (m.body_mass,m.body_inertia,m.geom_friction,m.opt.gravity)]
    v2=Screen(job)
    job.strategy='coarse'
    fast=Screen(job)
    # Isolate the effect of estimated mass, gravity and friction from the external field.
    props=copy(v2)
    props.forces=None
    field=copy(fast)
    field.forces=v2.forces
    methods={'coarse':fast,'propertiesOnly':props,'forcesOnly':field,'v2':v2}
    plans=[job.first]
    seen={job.first.tobytes()}
    while len(plans)<BUDGET-1:
        a=next(job.generator)
        if a.tobytes() not in seen:
            plans.append(a)
            seen.add(a.tobytes())
    def rank(draft):
        winners=[]
        unstable=0
        for i in range(0,len(plans),12):
            block=list(draft.direct(plans[i:i+12]))
            unstable+=sum(r is None for r in block)
            losses=[r['loss'] if r else float('inf') for r in block]
            winners.extend([i+j for j in sorted(range(len(block)),key=losses.__getitem__)[:3]])
        return winners,unstable
    rankings={k:rank(v) for k,v in methods.items()}
    order={k:v[0] for k,v in rankings.items()}
    for a,b in zip(before,(m.body_mass,m.body_inertia,m.geom_friction,m.opt.gravity)):
        assert np.array_equal(a,b)
    exact=[job.assess(build_recipe(a,steps,job.params)) for a in plans]
    solved=[i for i,r in enumerate(exact) if r and r['ok']]
    return dict(hold=False,solutions=solved,shortlists=order,unstable={k:v[1] for k,v in rankings.items()},
                retained={k:len(set(ids)&set(solved)) for k,ids in order.items()})


if __name__=='__main__':
    sources()
    rows=[]
    for name,cases in PANEL.items():
        s=Session(package(CACHE/(name+'.xml'),sorted((CACHE/'common').glob('*.xml'))))
        for steps,prompt in cases:
            rows.append(dict(world=name,prompt=prompt,**audit(s,steps,prompt)))
        print(name,[r.get('retained') for r in rows[-3:]],flush=True)
    valid=[r for r in rows if not r['hold']]
    agg=dict(tested=len(valid),solvable=sum(bool(r['solutions']) for r in valid),
             nativeSolutions=sum(len(r['solutions']) for r in valid))
    for k in valid[0]['retained']:
        agg[k]=dict(tasks=sum(bool(r['retained'][k]) for r in valid),
                    unstable=sum(r['unstable'][k] for r in valid),
                    hits=sum(r['retained'][k] for r in valid))
    (OUT/'audit.json').write_text(json.dumps(dict(summary=agg,rows=rows),indent=2)+'\n')
    print(agg)

