"""One planar arena, paired hidden dynamics. No torch, goals or learned parameters."""
import numpy as np

FRAMES = 20
DT = .05
SOURCE = ("mass", "drag", "bounce")
REGIMES = {"familiar": SOURCE, "extreme": SOURCE,
           "composition": ("combined",), "new_law": ("dry", "curl")}
# Coefficients are mass (kg), viscous decay (/s), restitution, dry deceleration
# (m/s^2), signed angular velocity of the velocity vector (rad/s).
NOMINAL = (1., .48, .70, 0., 0.)
BANDS = {
    "familiar": (((.78,.92), (1.18,1.40)), ((.12,.26), (.92,1.35)), ((.28,.46), (.82,.94))),
    "extreme": (((.58,.68), (1.60,1.85)), ((.01,.06), (1.65,2.05)), ((.05,.15), (.96,.995))),
    "dry": ((.35,.55), (1.85,2.45)), "curl": ((-3.7,-2.), (2.,3.7)),
}


def coefficients(rng, regime, factor, n):
    if factor not in REGIMES[regime]:
        raise ValueError("Invalid physics split")
    params = np.tile(NOMINAL, (n,2,1))
    def vary(i, bands):
        values = np.stack([rng.uniform(*interval, n) for interval in bands], 1)
        flip = rng.random(n)<.5
        values[flip] = values[flip, ::-1]
        params[..., i] = values
    if factor in SOURCE:
        i = SOURCE.index(factor)
        vary(i, BANDS[regime][i])
    elif factor == "combined":
        for i, bands in enumerate(BANDS["familiar"]):
            vary(i, bands)
    else:
        if factor == "dry":
            params[..., 1] = 0.
        vary(3 if factor == "dry" else 4, BANDS[factor])
    return params


def layout(rng, n):
    """Public geometry only. Unknown dynamics always use the same placeholders."""
    u = rng.uniform
    origin = u(-.14,.14,(n,2))
    half = u([.625,.50],[.825,.67],(n,2))
    b = np.zeros((n,8,11))
    b[:,0,:2] = origin+u([-.20,-.14],[-.10,.14],(n,2))
    b[:,0,6:10] = [.055,0,1.,.70]
    for i in range(4):
        axis, sign = i//2, (-1 if i%2==0 else 1)
        wall = b[:,i+1]
        wall[:,:2] = origin
        wall[:,axis] += sign*(half[:,axis]+.02)
        wall[:,6+axis] = .04
        wall[:,7-axis] = 2*half[:,1-axis]+.08
        wall[:,9] = 1.
    demo = b.copy()
    demo[:,0,0] += u(.045,.09,n)
    demo[:,0,1] += rng.choice([-1,1],n)*u(.05,.095,n)
    s = np.zeros((n,13))
    s[:,1] = 1.
    grid = np.array([(x,y) for x in np.linspace(.35,2.50,5) for y in np.linspace(-1.35,1.35,5)])
    a = grid + u(-.035,.035,(n,25,2))
    commands = np.array([[2.72,.02],[.72,1.47],[.72,-1.47]])+u(-.035,.035,(n,3,2))
    def shuffle(x):
        return x[np.arange(n)[:,None], rng.random(x.shape[:2]).argsort(1)]
    # Two goals from geometry alone. No simulated outcomes are consulted.
    goals = np.empty((n,2,5))
    for k in (0,1):
        goals[...,2*k:2*k+2] = origin[:,None]+half[:,None]*u(
            [-.18,-.72],[.84,.72],(n,2,2))
    goals[...,4] = shuffle(np.tile([.22,.91],(n,1)))
    return dict(bodies=b, scene=s, actions=shuffle(a), demo_bodies=demo,
                demo_actions=shuffle(commands)), goals


def bounds(b):
    radius = b[:,0,6,None]
    lo = np.stack((b[:,1,0]+b[:,1,6]/2,b[:,3,1]+b[:,3,7]/2),1)+radius
    hi = np.stack((b[:,2,0]-b[:,2,6]/2,b[:,4,1]-b[:,4,7]/2),1)-radius
    return lo, hi


def simulate(b, actions, params, substeps=12):
    """Batched frictionless rails. Commands are impulses, not velocity changes.

    Linear drag commutes with axis reflections in effective time. For dry
    friction or turning, split into short free flights and mirror overshoot.
    """
    lo, hi = bounds(b)
    if np.any(params[:,0]<=0) or np.any((params[:,2]<0)|(params[:,2]>1)):
        raise ValueError("Invalid mass or restitution")
    if np.any(b[:,0,:2]<=lo) or np.any(b[:,0,:2]>=hi):
        raise ValueError("Puck starts outside arena")
    x = np.broadcast_to(b[:,0,None,:2], actions.shape).copy()
    mass, drag, bounce, dry, curl = (params[:,i,None,None] for i in range(5))
    v = actions/mass
    nonlinear = bool(params[:,3:].any())
    count = substeps if nonlinear else 1
    dt = DT/count
    if np.any(np.linalg.norm(v,axis=-1).max(1)*dt >= (hi-lo).min(1)):
        raise ValueError("Step too large for single reflection")
    decay = np.exp(-drag*dt)
    travel = np.divide(-np.expm1(-drag*dt),drag,out=np.full_like(drag,dt),where=drag!=0)
    c, s = np.cos(curl*dt/2), np.sin(curl*dt/2)
    def rotate(y):
        return y*c + np.stack((-y[...,1],y[...,0]),-1)*s
    path = []
    for _ in range(FRAMES):
        for _ in range(count):
            if nonlinear:
                # Dry deceleration stops exactly at rest. Curl uses a midpoint turn.
                v = rotate(v)
                speed = np.linalg.norm(v,axis=-1,keepdims=True)
                end = np.maximum(0.,speed-dry*dt)
                ratio = end/np.maximum(speed,1e-16)
                duration = np.minimum(dt, speed/np.maximum(dry,1e-16))
                distance = np.where(dry>0, .5*(1+ratio)*duration, travel)
                x = x+v*distance
                v = v*decay*ratio
            else:
                x = x+v*travel
                v = v*decay
            edge = np.clip(x,lo[:,None],hi[:,None])
            v = np.where(edge!=x,-bounce*v,v)
            x = edge-bounce*(x-edge)
            if nonlinear:
                v = rotate(v)
        path.append(x)
    return np.stack(path,axis=2).astype(np.float32)
