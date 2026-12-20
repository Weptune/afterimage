"""Single-mechanism puck dynamics for the scaling study. Units are SI."""
import numpy as np

from .hidden_physics import BANDS as LEGACY, DT, FRAMES, NOMINAL, bounds
from .scaling_plan import FAMILIES

LAWS = sum(FAMILIES, ())
BANDS = {
    "mass": LEGACY["familiar"][0],
    "axis_gain": ((.64,.78), (1.22,1.36)),
    "saturating_impulse": ((1.45,1.85), (4.5,7.0)),
    "rotated_impulse": ((-.32,-.17), (.17,.32)),
    "viscous": LEGACY["familiar"][1],
    "quadratic_drag": ((.04,.13), (.58,.88)),
    "constant_wind": ((-1.5,-.85), (.85,1.5)),
    "center_spring": ((.20,.65), (3.2,4.8)),
    "restitution": LEGACY["familiar"][2],
    "tangent_loss": ((.02,.14), (.61,.83)),
    "speed_bounce": ((-.54,-.34), (.19,.29)),
    "axis_bounce": ((.29,.43), (.83,.97)),
}
assert tuple(BANDS) == LAWS


def twin_values(law, quantiles, flip):
    """Two hidden values from common random numbers, with randomized side."""
    bands = np.asarray(BANDS[law])
    pair = bands[:,0]+quantiles*(bands[:,1]-bands[:,0])
    return np.where(flip[:,None],pair[:,::-1],pair)


def launch(a, law, h):
    if law=="mass":
        return a/h
    if law=="axis_gain":
        return a*np.concatenate((h,2-h),axis=-1)
    if law=="saturating_impulse":
        return a/np.sqrt(1+(a*a).sum(-1,keepdims=True)/h**2)
    if law=="rotated_impulse":
        return a*np.cos(h)+np.stack((-a[...,1],a[...,0]),-1)*np.sin(h)
    return a.copy()


def rough_step(x, v, lo, hi, travel, loss):
    """Resolve up to two ordered rail hits in linear-drag effective time."""
    remaining = travel
    hit = np.zeros(x.shape[:-1],bool)
    for _ in range(2):
        distance = np.where(v>=0,hi-x,x-lo)
        times = np.divide(distance,abs(v),out=np.full_like(v,np.inf),where=v!=0)
        first = times.min(-1,keepdims=True)
        dt = np.minimum(first,remaining)
        collision = (first<=remaining) & (times==first)
        hit |= collision.any(-1)
        x = np.clip(x+v*dt,lo,hi)
        # A simultaneous corner contact applies both normal reflections.
        v = v*np.where(collision,-NOMINAL[2],1.)*np.where(collision[...,::-1],1-loss,1.)
        remaining = remaining-dt
    return x+v*remaining,v,hit


def simulate(bodies, actions, law, values, substeps=12):
    """Return [row,action,frame,xy] and whether a rail was reached by each launch.

    Each row has one scalar hidden coefficient. Only the selected law varies.
    Acceleration and speed-dependent drag use symmetric half steps around
    an exact linear-drag drift. The launch and contact laws need one drift.
    """
    if law not in BANDS or not isinstance(substeps,int) or substeps<1:
        raise ValueError("Invalid law or substeps")
    actions = np.asarray(actions,dtype=np.float64)
    values = np.asarray(values,dtype=np.float64)
    if (actions.ndim!=3 or actions.shape[0]!=len(bodies) or actions.shape[2]!=2
            or values.shape!=(len(bodies),) or not np.isfinite(values).all()
            or not np.isfinite(actions).all()):
        raise ValueError("Expected one scalar per row and a finite XY impulse menu")
    if ((values<min(BANDS[law][0]))|(values>max(BANDS[law][1]))).any():
        raise ValueError("Coefficient outside simulator envelope")
    lo,hi = (y[:,None] for y in bounds(bodies))
    x = np.broadcast_to(bodies[:,0,None,:2],actions.shape).astype(np.float64)
    if (x<=lo).any() or (x>=hi).any():
        raise ValueError("Invalid start")
    h = values[:,None,None]
    v = launch(actions,law,h)
    decay_rate = h if law=="viscous" else (0. if law=="quadratic_drag" else NOMINAL[1])
    bounce = NOMINAL[2]
    if law=="restitution":
        bounce = h
    elif law=="axis_bounce":
        bounce = np.concatenate((h,1.26-h),axis=-1)
    nonlinear = law in ("quadratic_drag","constant_wind","center_spring")
    steps = substeps if nonlinear else 1
    dt = DT/steps
    decay = np.exp(-decay_rate*dt)
    travel = dt if law=="quadratic_drag" else -np.expm1(-decay_rate*dt)/decay_rate
    center = (lo+hi)*.5

    def kick(z):
        if law=="constant_wind":
            z[...,1:] += h*(dt*.5)
        elif law=="center_spring":
            z -= h*(x-center)*(dt*.5)
        elif law=="quadratic_drag":
            z /= 1+h*np.sqrt((z*z).sum(-1,keepdims=True))*(dt*.5)

    path = np.empty((*actions.shape[:2],FRAMES,2),np.float32)
    contact = np.zeros(actions.shape[:2],bool)
    # A drift must never traverse a full arena on either axis.
    if (abs(v)*dt >= hi-lo).any():
        raise ValueError("Excessive impulse")
    for frame in range(FRAMES):
        for _ in range(steps):
            if nonlinear:
                kick(v)
            if law=="tangent_loss":
                x,v,hit = rough_step(x,v,lo,hi,travel,h)
                contact |= hit
            else:
                proposal = x+v*travel
                edge = np.clip(proposal,lo,hi)
                collision = proposal!=edge
                if law=="speed_bounce":
                    # At the rail |v_hit| = |v_start| - k * distance_to_rail.
                    speed = abs(v)-decay_rate*abs(edge-x)
                    bounce = NOMINAL[2]+h*np.clip(speed/2.4,0.,1.)
                x = edge-bounce*(proposal-edge)
                v = np.where(collision,-bounce*v,v)
                contact |= collision.any(-1)
            v *= decay
            if nonlinear:
                kick(v)
        path[:,:,frame] = x
    if (path<lo[:,:,None]-1e-6).any() or (path>hi[:,:,None]+1e-6).any() or not np.isfinite(path).all():
        raise ValueError("Invalid trajectory")
    return path,contact
