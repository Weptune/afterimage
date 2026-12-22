"""Training-free calibration. Planners see a nominal model and one public motor recording."""
from copy import copy
from dataclasses import dataclass
import hashlib
from time import perf_counter

from model import mj, np, require
from v2_adapter import moving_bodies, calibrate


@dataclass(frozen=True)
class Demo:
    ticks: np.ndarray
    commands: np.ndarray
    positions: np.ndarray

    def __post_init__(self):
        for a in (self.ticks,self.commands,self.positions):
            a.flags.writeable=False

    def digest(self):
        h=hashlib.sha256()
        # Fixed width, so Windows (32-bit default) and Linux (64-bit) give the same hash.
        for a in (self.ticks.astype('<i4'),self.commands,self.positions):
            h.update(a.tobytes())
        return h.hexdigest()


def track(m,ticks,commands,ids):
    """Sample actual post-integration COMs. No privileged state in the returned clip."""
    d=mj.MjData(m)
    view=mj.MjData(m)
    positions=[]
    last=0
    for t,u in zip(ticks,commands,strict=True):
        d.ctrl[:]=u
        mj.mj_step(m,d,nstep=int(t)-last)
        if np.any(d.warning.number):
            return None
        view.qpos[:]=d.qpos
        view.mocap_pos[:]=d.mocap_pos
        view.mocap_quat[:]=d.mocap_quat
        mj.mj_fwdPosition(m,view)
        positions.append(view.xipos[ids].copy())
        last=int(t)
    out=np.stack(positions)
    return out if np.isfinite(out).all() else None


def residual(a,b):
    return float(np.sqrt(np.mean(np.sum((a-b)**2,axis=-1))))


def identify(base,ids,demo,ref,method):
    """Finite physical probes only. No gradient steps, weight changes or cross-world fitting."""
    m=copy(base)
    scratch=mj.MjData(m)
    scales=np.zeros(3+min(3,len(ids)))
    largest=np.argsort(-base.body_mass[ids])[:len(scales)-3]
    def apply(x):
        mass=np.full(len(ids),x[0])
        mass[largest]+=x[3:]
        mass=np.exp(mass.clip(-.9,.9))
        m.body_mass[ids]=base.body_mass[ids]*mass
        m.body_inertia[ids]=base.body_inertia[ids]*mass[:,None]
        m.opt.gravity[2]=base.opt.gravity[2]*np.exp(x[1])
        m.geom_friction[:,0]=base.geom_friction[:,0]*np.exp(x[2])
        mj.mj_resetData(m,scratch)
        mj.mj_setConst(m,scratch)
    probes=1
    best=residual(demo.positions,ref)
    def probe(x):
        nonlocal probes,best,scales
        apply(x)
        probes+=1
        y=track(m,demo.ticks,demo.commands,ids)
        if y is not None:
            err=residual(demo.positions,y)
            if err<best:
                best=err
                scales=x.copy()
        return y
    if method=='linear':
        # Single local inverse from three log-parameter sensitivities.
        cols=[]
        for delta in np.eye(len(scales))[:3]*.04:
            y=probe(delta)
            cols.append(((y-ref)/.04).flatten() if y is not None else np.zeros(ref.size))
        x=np.zeros_like(scales)
        x[:3]=np.linalg.lstsq(np.stack(cols,axis=1),(demo.positions-ref).flatten(),rcond=1e-4)[0].clip(-.7,.7)
        probe(x)
    else:
        assert method=='physics'
        # Two predeclared resolutions, also probing individual large links.
        for radius in (.45,.17):
            for j in range(len(scales)):
                center=scales.copy()
                for sign in (1,-1):
                    x=center.copy()
                    x[j]+=radius*sign
                    probe(x)
    apply(scales)
    return m,dict(simulations=probes)


def adapt(base,demo,method,*,motor=None):
    """No goals, private parameter draws, held-out actions or outcomes enter identification."""
    start=perf_counter()
    ids=moving_bodies(base)
    require(demo.positions.shape==(18,len(ids),3) and demo.commands.shape==(18,base.nu)
            and demo.ticks.shape==(18,) and (np.diff(demo.ticks)>0).all() and demo.ticks[0]>0,
            'Expected aligned input and 18 position samples.')
    if method in ('motor_v2','motor_v2_local'):
        from motor_adapter import MotorV2
        from motor_replay import Schedule
        runtime = motor if motor is not None else MotorV2()
        model,info=runtime.infer(base,Schedule.held(demo.ticks,demo.commands),demo.positions,
                                 local_mass=method=='motor_v2_local')
        info.update(ms=(perf_counter()-start)*1000)
        return model,info
    require(method in ('v2','v2_null','linear','physics'),'Unknown calibration method.')
    ref=track(base,demo.ticks,demo.commands,ids)
    require(ref is not None,'Unstable nominal demonstration.')
    if method in ('v2','v2_null'):
        model=copy(base)
        d=mj.MjData(model)
        mj.mj_forward(model,d)
        observed=demo.positions if method=='v2' else ref
        _,info=calibrate(model,d,ids,observed,ref,float(demo.ticks[-1]*base.opt.timestep),use_field=False)
        info.update(simulations=1)
    else:
        model,info=identify(base,ids,demo,ref,method)
    info.update(ms=(perf_counter()-start)*1000)
    return model,info

