"""Fixed demonstration-only selectors. No outcomes, trained parameters, or case identifiers."""
import numpy as np
from objectives import trajectory_costs

ARMS=('nominal','analytic','frozen')
SIGNAL=dict(reach='endpoint',travel='endpoint',**{'return':'endpoint'},
            brake='velocity',settle='velocity',impact='contact',transfer='contact')
METHODS=('hybrid','goal','endpoint','velocity','contact','unblended','unanimous','surface','cost',
         'pair','margin','cross','crossGoal','crossAgreement')

def contacts(demo,moving,dynamic):
    """First touch per actor-counterpart pair, in native ticks."""
    first={}
    actor=moving[0]
    for tick,a,b,began in demo['contacts']:
        if began and actor in (a,b):
            other=b if a==actor else a
            if dynamic and other not in moving:continue
            first[other]=min(first.get(other,tick),tick)
    return first

def timing(a,b,ticks):
    keys=a.keys()|b.keys()
    # Distinguish no event from an event exactly at the end of a replay.
    return sum(abs(a[k]-b[k])/ticks if k in a and k in b else 1. for k in keys)/max(len(keys),1)

def measure(observations,replays,moving,seconds,goals):
    assert len(observations)==2
    truth=np.asarray([d['frames'] for d in observations],float)[...,:3]
    tests=[dict(frames=p,contacts=d['contacts']) for d,p in zip(observations,truth)]
    def objective_values(rows):
        return trajectory_costs(dict(engine='native'),dict(tests=rows,demos=observations,seconds=seconds),
                                goals,moving)
    target=objective_values(tests)
    reference={k:[contacts(o,moving,k=='contact') for o in observations] for k in ('contact','surface')}
    errors=[]
    for name in ARMS:
        pair=replays[name]
        p=np.asarray([r['frames'] for r in pair],float)
        assert p.shape==truth.shape
        delta=p-truth
        velocity=np.linalg.norm(12*np.diff(delta[:,:,0],axis=1),axis=-1)
        start=3*p.shape[1]//4
        predicted=objective_values(pair)
        gap=target[:,0]-target[:,1]
        forecast=predicted[:,0]-predicted[:,1]
        e=dict(hybrid=np.linalg.norm(delta[:,1:],axis=-1).mean((1,2)),
               endpoint=np.linalg.norm(delta[:,-1,0],axis=-1),
               brake=velocity[:,-1],settle=velocity[:,start:].mean(1),
               cost=np.abs(target-predicted),margin=np.abs(gap-forecast),
               mismatch=((np.abs(gap)>.01)&(forecast*np.sign(gap)<=.01)).astype(float))
        for key,observed in reference.items():
            e[key]=[timing(a,contacts(r,moving,key=='contact'),120*seconds)
                    for a,r in zip(observed,pair,strict=True)]
        errors.append(e)
    return {key:np.array([e[key] for e in errors]) for key in errors[0]}

def select(errors,losses,goals,cross):
    base=np.array([losses[m] for m in ARMS])
    np.testing.assert_allclose(errors['hybrid'].mean(1),base,atol=1e-12,rtol=1e-12)
    assert all(np.isfinite(x).all() and x.min()>=0 for e in (errors,cross) for x in e.values())
    old=int(base.argmin())
    def relative(x):
        # Divide by the across-model mean to keep distances, velocities and ticks comparable.
        return x/max(x.mean(),1e-12)
    prior=relative(base)
    other=relative(cross['hybrid'].mean(1))
    def pick(x):
        return int(min(range(3),key=lambda k:(x[k],base[k],k)))
    routes={method:[] for method in METHODS}
    for i,goal in enumerate(goals):
        kind=goal['kind']
        group=SIGNAL.get(kind)
        feature=kind if group=='velocity' else group
        x=errors[feature] if feature else errors['hybrid']
        mean=x.mean(1)
        candidate=pick(prior+relative(mean)) if feature else old
        cross_pick=pick(other+relative(cross[feature].mean(1))) if feature else pick(other)
        # If no model can reproduce a decisive demo preference, retain the hybrid.
        match=errors['mismatch'][:,i]
        consistent=pick(np.where(match==0,prior,np.inf)) if not match.all() else old
        choices=dict(hybrid=old,goal=candidate,unblended=pick(mean) if feature else old,
                     pair=consistent,margin=pick(prior+relative(errors['margin'][:,i])),
                     cross=pick(other),crossGoal=cross_pick,
                     crossAgreement=candidate if candidate==cross_pick else old,
                     unanimous=candidate if (x[candidate]<x[old]).all() else old,
                     surface=pick(prior+relative(errors['surface'].mean(1))) if group=='contact' else candidate,
                     cost=pick(prior+relative(errors['cost'][:,i].mean(1))))
        for key in ('endpoint','velocity','contact'):
            choices[key]=candidate if group==key else old
        for key in METHODS:routes[key].append(choices[key])
    return routes
