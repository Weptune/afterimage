"""Physical observations for candidate scoring. No checkpoint or simulator dependencies."""
import numpy as np

KINDS=('Ball','Box','Cylinder','Mesh','Plane','Link')
MODES=('impulse','velocity','motor')
GOALS=('reach','travel','rise','brake','waypoint','impact','midpoint','avoid','return','settle',
       'transfer','track','intercept','detour','hold','sequence','relay')

# (measurement, reduction, target, time window, sign). Shared primitives
# communicate held-out goal semantics even when the class ID never appeared.
# Measurements: distance, speed, elevation, direct hit, relay, secondary travel.
# Reductions: endpoint, min, max, mean, clearance deficit at closest approach.
# Targets: initial, a, b, moving a->b. Windows are fractions of the horizon.
RULES={
    'reach':[(0,0,2,1,1,1)],'travel':[(0,0,0,1,1,-1)],'rise':[(2,2,0,0,1,-1)],
    'brake':[(1,0,0,1,1,1)],'waypoint':[(0,1,1,0,1,1)],'impact':[(3,2,0,0,1,-1)],
    'midpoint':[(0,0,1,.5,.5,1)],'avoid':[(0,1,1,0,1,-1)],
    'return':[(0,0,0,1,1,1),(0,2,0,0,.5,-1)],'settle':[(1,3,0,.75,1,1)],
    'transfer':[(5,2,0,0,1,-1)],'track':[(0,3,3,0,1,1)],'intercept':[(0,1,3,0,1,1)],
    'detour':[(0,0,2,1,1,1),(0,4,1,0,1,3)],'hold':[(0,2,2,.75,1,1)],
    'sequence':[(0,1,1,0,.5,1),(0,1,2,.5,1,1)],'relay':[(4,2,0,0,1,-1)]}

def require(condition,message):
    if not condition:
        raise ValueError(message)

def commands(plans,ticks):
    out=np.zeros((len(plans),3,5),np.float32)
    for i,plan in enumerate(plans):
        require(1<=len(plan)<=3,'Invalid action length')
        last=-1
        for k,(at,*v) in enumerate(plan):
            require(last<at<ticks and at==int(at) and 1<=len(v)<=3,'Invalid timed control')
            last=at
            out[i,k,:2+len(v)]=[1,at/120,*v]
    return out

def encode(world,packet):
    """P probes x T frames x N moving shapes. +Y up, metres, seconds, xyzw.
    Raw surface and body transitions remain available at 120 Hz. Coordinates
    are relative to the controlled shape's initial center, preserving motion.
    """
    require(set(packet)=={'seconds','mode','drives','observations','candidates','goals'},'Unexpected packet fields')
    bodies=world['bodies']
    ids=[i for i,b in enumerate(bodies) if b['dynamic']]
    n=len(ids)
    obs=packet['observations']
    seconds=packet['seconds']
    require(n>0 and len(obs)>0 and 0<seconds<=10 and seconds*12==int(seconds*12),'Invalid window')
    frames=1+int(seconds*12)
    poses=np.asarray([d['frames'] for d in obs],np.float32)
    require(poses.shape==(len(obs),frames,n,13),'Missing synchronized pose or velocity')
    require(np.allclose(poses[:,0],poses[0,0],atol=1e-5),'Demonstrations must share one reset')
    require(np.allclose(np.linalg.norm(poses[...,3:7],axis=-1),1,atol=1e-4),'Invalid quaternion')
    origin=poses[0,0,0,:3].copy()
    poses[...,:3]-=origin
    p,v=poses[...,:3],poses[...,7:10]
    # Directed edge i -> j. Positive radial velocity means separating.
    delta=p[:,:,:,None]-p[:,:,None,:]
    dv=v[:,:,:,None]-v[:,:,None,:]
    gap=np.linalg.norm(delta,axis=-1,keepdims=True)
    radial=(dv*delta).sum(-1,keepdims=True)/np.maximum(gap,1e-7)
    relative=np.concatenate((-delta,-dv,gap,radial),axis=-1)
    # Separate onset, release, occupancy and exact first onset within a
    # sample interval for static surface and dynamic body contacts.
    contacts=np.zeros((len(obs),frames,n,8),np.float32)
    events=[]
    movers={i:k for k,i in enumerate(ids)}
    for i,d in enumerate(obs):
        require(set(d)=={'frames','contacts','plan'},'Unexpected observation fields')
        active=np.zeros((n,2),np.int32)
        last=0
        for tick,a,b,began in d['contacts']:
            require(1<=tick<=120*seconds and tick>=last and 0<=a<b<len(bodies) and began in (0,1),'Bad contact')
            last=tick
            events.append([i,tick,a,b,began])
            frame=(tick+9)//10
            for x,y in ((a,b),(b,a)):
                if x not in movers:continue
                j=movers[x]
                kind=int(y in movers)
                bucket=contacts[i,frame,j,4*kind:4*kind+4]
                bucket[1-began]+=1
                if began and not bucket[3]:bucket[3]=tick/120
                active[j,kind]=max(0,active[j,kind]+(1 if began else -1))
                contacts[i,frame:,j,4*kind+2]=active[j,kind]
    shapes=[]
    for i,b in enumerate(bodies):
        static=np.zeros(3) if b['dynamic'] else np.array(b.get('pos',[0]*3))-origin
        shapes.append([*np.eye(len(KINDS))[KINDS.index(b['kind'])],b['dynamic'],*b['size'],
                       b['mass'],b['friction'],b['bounce'],*static,*b.get('rot',[0]*3),
                       b.get('rigid',i),b.get('parent',-1),b.get('shape',-1)])
    goals=np.asarray([[*np.eye(len(GOALS))[GOALS.index(g['kind'])],*g['a'],*g['b'],g['radius']]
                      for g in packet['goals']],np.float32)
    rules=np.zeros((len(goals),2,7),np.float32)
    for i,g in enumerate(packet['goals']):
        for j,term in enumerate(RULES[g['kind']]):rules[i,j]=[1,*term]
    systems=world.get('systems',{})
    joints=[[int(j['a']),int(j['b']),int(j['type']=='hinge'),*j['anchorA'],*j['anchorB'],
             *j.get('axis',[0,0,0])] for j in systems.get('joints',[])]
    links=[[j['rigid'],j['type'],*j['axis'],*j['anchor']] for j in world.get('joints',[])]
    mesh=world.get('meshes',{}).get('terrain',{})
    fields=[[*list(np.array(f['center'])-origin),*f['size'],*f['acceleration']]
            for f in systems.get('fields',[]) if f['enabled']]
    agents=[[int(c['body']),int(c['target']),c['axis'],c['limit']] for c in systems.get('agents',[])]
    result=dict(states=poses,relative=relative,contacts=contacts,events=np.asarray(events,np.int32).reshape(-1,5),
                rules=rules,joints=np.asarray(joints,np.float32).reshape(-1,12),
                links=np.asarray(links,np.float32).reshape(-1,8),tendon=np.asarray(world.get('tendon',[]),np.float32),
                surfaceVertices=np.asarray(mesh.get('vertices',[]),np.float32).reshape(-1,3),
                surfaceTriangles=np.asarray(mesh.get('indices',[]),np.int32).reshape(-1,3),
                agents=np.asarray(agents,np.float32).reshape(-1,4),fields=np.asarray(fields,np.float32).reshape(-1,9),
                objects=np.asarray(shapes,np.float32),moving=np.array(ids,np.int32),
                times=np.arange(frames,dtype=np.float32)/12,
                gravity=np.array([0,-world['gravity'],0],np.float32),goals=goals,
                mode=np.eye(3,dtype=np.float32)[MODES.index(packet['mode'])],
                probes=commands([d['plan'] for d in obs],seconds*120),
                actions=commands(packet['candidates'],seconds*120),
                drives=np.asarray([[d['joint'],*d['limit'],*d['gain'],d['gear'],*d['bias'],d['tau']]
                                   for d in packet['drives']],np.float32).reshape(-1,11))
    require(all(np.isfinite(a).all() for a in result.values()),'Non-finite physical measurement')
    return result

def launch_scores(x,*,surface=True,relative=True):
    """Parameter-free diagnostic, for a velocity launch toward a moving target.
    Estimate final separation by transporting the closest probe tracks. Stop
    extrapolating at full speed after a surface impact. No candidate rollouts.
    """
    require(x['mode'][1]==1 and x['states'].shape[2]==2,'Expected two-body launches')
    controls=x['actions'][:,0,2:]
    reference=x['probes'][:,0,2:]
    change=controls[:,None]-reference
    weights=(.04+(change**2).sum(-1))**-2
    weights/=weights.sum(1,keepdims=True)
    time=x['times'][None,:,None]
    onset=x['contacts'][:,:,0,3]
    stop=np.where(onset>0,onset,time.max()).min(1)[:,None,None]
    dt=time-.65*np.maximum(time-stop,0) if surface else time
    if relative:
        offset=-x['relative'][:,:,0,1,:3]
    else:
        offset=x['states'][:,:,0,:3]-x['states'][:,0:1,1,:3]
    paths=offset[None]+change[:,:,None,:]*dt[None]
    pred=(paths*weights[:,:,None,None]).sum(1)
    return -np.linalg.norm(pred[:,-1],axis=-1)
