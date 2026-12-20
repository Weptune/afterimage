"""Paired, one-shot native scenario search with withheld physical properties."""
from copy import copy
from hashlib import sha256
import json
from time import perf_counter
from types import SimpleNamespace

from blind_panel import (ARMS, BUDGET, OUT, SEEDS, SHIFTS, STAGES, excitation, hidden, manifest, path, source)
from demo_physics import Demo, adapt, residual, track
from model import mj, np
from scenario import Search
from v2_adapter import moving_bodies
from worker import controller, state


def fingerprint(m):
    h=sha256()
    for a in [m.body_mass,m.body_inertia,m.opt.gravity,m.geom_friction]:
        h.update(a.tobytes())
    return h.hexdigest()


def search(m,task,seed,strategy):
    """Standard Afterimage search on the estimated model only. Return at most one action."""
    session=SimpleNamespace(m=m,samples={0:state(m,mj.MjData(m))})
    q=dict(start=0,steps=task['steps'],mode='direct',kp=42,kd=9,budget=BUDGET,stages=STAGES,
           rules=task['rules'],seed=seed,strategy=strategy)
    job=Search(session,q,controller)
    r=job.batch()
    while not r['done']:
        r=job.batch()
    assert r['proposed']<=BUDGET
    return job.winner,dict(predicted=r['found'],trials=r['tried'],proposed=r['proposed'],
                          draftWarnings=r['screen']['discardedUnstable'] if r['screen'] else 0,
                          warnings=r['unstable'],predictedHold=bool(r['baseline'] and r['baseline']['ok']),
                          best=r['best'])


def measure(truth,task,recipe):
    # Single sealed execution after committing. The result never goes back to search.
    if recipe is None:
        return None
    session=SimpleNamespace(m=truth,samples={0:state(truth,mj.MjData(truth))})
    q=dict(start=0,steps=task['steps'],mode='direct',kp=42,kd=9,budget=1,stages=STAGES,rules=task['rules'])
    check=Search(session,q,controller)
    result=check.assess(recipe)
    return dict(outcome=result,qpos=check.d.qpos.tolist(),qvel=check.d.qvel.tolist()) if result else dict(unstable=True)


def diagnose(m,truth,demo,probe,ids):
    obs=track(m,demo.ticks,demo.commands,ids)
    pred=track(m,demo.ticks,probe[0],ids)
    return dict(massLogMAE=float(np.mean(abs(np.log(m.body_mass[ids]/truth.body_mass[ids])))),
                gravityError=float(abs(m.opt.gravity[2]-truth.opt.gravity[2])),
                frictionMAE=float(abs(m.geom_friction[:,0]-truth.geom_friction[:,0]).mean()),
                demoRMSE=residual(obs,demo.positions) if obs is not None else None,
                probeRMSE=residual(pred,probe[1]) if pred is not None else None)


def benchmark(strategy='native',only=None):
    panel=manifest()
    report=dict(strategy=strategy,calibrations=[],runs=[])
    dst=OUT/(strategy+'-runs.json')
    if only:
        assert only in panel
        report=json.loads(dst.read_bytes())
        for key in ('calibrations','runs'):
            report[key]=[row for row in report[key] if row['world']!=only]
        report['rerun']=only
    for i,(world,meta) in enumerate(panel.items()):
        if only and world!=only:
            continue
        base=source(world).m
        ids=moving_bodies(base)
        public=fingerprint(base)
        ticks,u=excitation(base,i)
        probe_ticks,test_u=excitation(base,i,1)
        assert np.array_equal(ticks,probe_ticks) and not np.array_equal(test_u,u)
        for j,shift in enumerate(SHIFTS):
            truth=mj.MjModel.from_xml_path(str(path(world)))
            assert fingerprint(truth)==public
            draw=hidden(truth,i,shift)
            private=fingerprint(truth)
            assert public!=private
            demo=Demo(ticks,u,track(truth,ticks,u,ids))
            digest=demo.digest()
            order=np.roll(ARMS,(i+j)%len(ARMS)).tolist()
            models={}
            estimates={}
            if (not i or only) and not j:
                # Separate first GPU load. No search outcome or demonstration is cached.
                _,report['rerunCold' if only else 'cold']=adapt(base,demo,'v2')
            for method in order:
                if method in ('nominal','informed'):
                    m=copy(truth if method=='informed' else base)
                    info=dict(ms=0.,simulations=0)
                else:
                    m,info=adapt(base,demo,method)
                models[method]=m
                estimates[method]=info
                assert fingerprint(base)==public and fingerprint(truth)==private and demo.digest()==digest
            # All models are now frozen, each reused for both goals and all search seeds.
            for g,task in enumerate(meta['tasks']):
                for k,seed in enumerate(SEEDS):
                    for method in np.roll(order,g*len(SEEDS)+k).tolist():
                        start=perf_counter()
                        recipe,info=search(models[method],task,seed,strategy)
                        decision=perf_counter()
                        proof=measure(truth,task,recipe)
                        end=perf_counter()
                        ok=bool(proof and proof.get('outcome',{}).get('ok'))
                        report['runs'].append(dict(world=world,shift=shift,goal=g,seed=seed,method=method,
                            demo=digest,recipe=recipe,proof=proof,ok=ok,**info,
                            searchMs=round((decision-start)*1000,4),executeMs=round((end-decision)*1000,4)))
            # Collect diagnostics only after every plan for this environment has been submitted.
            test_y=track(truth,ticks,test_u,ids)
            assert test_y is not None
            for method,m in models.items():
                estimates[method].update(diagnose(m,truth,demo,(test_u,test_y),ids))
            assert fingerprint(base)==public and fingerprint(truth)==private and demo.digest()==digest
            report['calibrations'].append(dict(world=world,shift=shift,draw=draw,estimates=estimates,
                demo=digest,ticks=ticks.tolist(),controls=u.tolist(),positions=demo.positions.tolist()))
            count=len(meta['tasks'])*len(SEEDS)*len(ARMS)
            print(world,shift,' '.join(a+'='+str(sum(x['ok'] for x in report['runs'][-count:] if x['method']==a))
                                     for a in ARMS),flush=True)
        partial=dst.with_suffix('.partial')
        partial.write_text(json.dumps(report,allow_nan=False,separators=(',',':'))+'\n')
    partial.replace(dst)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--strategy',choices=['native','coarse'],default='native')
    parser.add_argument('--only',help='Replace all conditions and arms of one model in a complete run')
    args=parser.parse_args()
    benchmark(args.strategy,args.only)

