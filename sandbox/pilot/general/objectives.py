"""Physical scoring rules. Smaller costs are better. Never derive a goal from a rollout."""
import numpy as np
from protocol import seed, GOALS

def goals(job,start):
    engine=job['engine']
    if engine=='imports':
        return [dict(kind='reach',a=[0.,0.,0.],b=[0.,0.,0.],radius=.65)]
    rng=np.random.default_rng(seed(job['source']+'/goal/'+str(start)))
    if engine=='rapier':
        a=[rng.uniform(1.2,2.5),-.25,rng.uniform(-.85,.85)]
        b=[rng.uniform(3.,5.),-.25,rng.uniform(-1.,1.)]
        radius=.65
    else:
        side=rng.choice([-1.,1.])
        a=[side*rng.uniform(.07,.15),.02,0.]
        b=[-side*rng.uniform(.09,.23),.06,0.]
        radius=.08
    return [dict(kind=k,a=a,b=b,radius=radius) for k in GOALS[0]+(GOALS[job['tier']] if job['tier'] else [])]

def costs(job,row,objectives,moving):
    assert len(row['tests'])==12
    return trajectory_costs(job,row,objectives,moving)

def trajectory_costs(job,row,objectives,moving):
    """Same units and rules for a menu of candidates or a pair of demonstrations."""
    states=np.asarray([r['frames'] for r in row['tests']])
    assert states.shape==(len(row['tests']),int(row['seconds']*12)+1,len(moving),3)
    assert np.isfinite(states).all() and np.abs(states).max()<1e5
    np.testing.assert_allclose(states[:,0],np.broadcast_to(np.array(row['demos'][0]['frames'][0])[:,:3],states[:,0].shape),atol=1e-6)
    norm=lambda x:np.linalg.norm(x,axis=-1)
    if job['engine']=='imports':
        return norm(states[:, -1, 0]-states[:, -1, 1])[None]
    path=states[:,:,0]-states[:,0:1,0]
    n=path.shape[1]
    a,b,r=[objectives[0][k] for k in ('a','b','radius')]
    da,db=norm(path-a),norm(path-b)
    travel=norm(path)
    speed=norm(np.diff(path,axis=1))*12
    # A moving waypoint, defined before the run, distinct from the physical
    # objects whose motion is observed during the demonstration.
    track=np.linspace(a,b,n)
    moving_gap=norm(path-track)
    late=slice(3*n//4,None)
    first=slice(1,n//2+1)
    other=norm(states[:,:,1:]-states[:,0:1,1:]).max((1,2)) if len(moving)>1 else np.zeros(len(states))
    impact=[]
    relay=[]
    for test in row['tests']:
        hit=None
        cascade=False
        for tick,i,j,on in test['contacts']:
            if not on or i not in moving or j not in moving:continue
            if moving[0] in (i,j):
                if hit is None:hit=(tick,j if i==moving[0] else i)
            elif hit and tick>hit[0] and hit[1] in (i,j):cascade=True
        impact.append(float(hit is None))
        relay.append(float(not cascade))
    # Travel/rise/transfer maximize excursions. All others minimize a cost.
    rules=dict(reach=db[:,-1],travel=-travel[:,-1],rise=-path[:,:,1].max(1),
               brake=speed[:,-1],waypoint=da[:,1:].min(1),impact=impact,
               midpoint=da[:,n//2],avoid=-da[:,1:].min(1),transfer=-other,
               settle=speed[:,late].mean(1),**{'return':travel[:,-1]-travel[:,first].max(1)},
               track=moving_gap[:,1:].mean(1),intercept=moving_gap[:,1:].min(1),
               detour=db[:,-1]+3*np.maximum(0,r-da[:,1:].min(1)),
               hold=db[:,late].max(1),sequence=da[:,first].min(1)+db[:,n//2+1:].min(1),relay=relay)
    return np.array([rules[g['kind']] for g in objectives])
