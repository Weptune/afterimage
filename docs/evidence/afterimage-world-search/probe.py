"""Time a single headless 3D search. Independent of the neural scaling study."""
import json
from pathlib import Path
from time import perf_counter

import mujoco as mj
from mujoco import rollout
import numpy as np


ROOT = Path(__file__).resolve().parent
STEPS = 300
STATE = mj.mjtState.mjSTATE_FULLPHYSICS


def initial(model, speed, angle):
    state = np.zeros((len(speed),mj.mj_stateSize(model,STATE)))
    state[:,1:model.nq+1] = model.qpos0
    vel = state[:,model.nq+1:]
    vel[:,0] = speed*np.cos(np.deg2rad(angle))
    vel[:,1] = speed*np.sin(np.deg2rad(angle))
    vel[:,3] = -vel[:,1]/.08
    vel[:,4] = vel[:,0]/.08
    return state


def score(state):
    # A fallen block has its local Z axis within ~20 degrees of horizontal.
    # The blue block must remain upright and within 2 cm of its initial center.
    pose = state[:,:,1:29].reshape(len(state),STEPS,4,7)
    vertical = 1-2*(pose[...,4]**2+pose[...,5]**2)
    fallen = vertical[:,-1,1:3] < .35
    blue = np.linalg.norm(pose[:,:,3,:3]-[.5,0,.16],axis=-1)
    protected = ((blue<.02) & (vertical[:,:,3]>.98)).all(1)
    return fallen.all(1), protected


def search(model,starts,threads):
    t = perf_counter()
    data = [mj.MjData(model) for _ in range(threads)]
    result = []
    for k in range(0,len(starts),128):
        trace,_ = rollout.rollout(model,data,starts[k:k+128],nstep=STEPS)
        assert np.isfinite(trace).all()
        np.testing.assert_allclose(trace[:,-1,0],STEPS*model.opt.timestep)
        result.append(np.stack(score(trace),axis=1))
    return np.concatenate(result),perf_counter()-t


def main():
    model = mj.MjModel.from_xml_path(str(ROOT/"blocks.xml"))
    speed,angle = np.meshgrid(np.linspace(1,6,32),np.linspace(-10,10,33))
    speed,angle = speed.ravel(),angle.ravel()
    starts = initial(model,speed,angle)
    times = {1:[],4:[]}
    ref = None
    for n in (1,4,4,1,1,4):
        result,t = search(model,starts,n)
        if ref is None:
            ref = result
        np.testing.assert_array_equal(result,ref)
        times[n].append(t)
    hits = np.flatnonzero(ref.all(1))
    # Take the lowest-speed successful shot, then the smallest absolute angle.
    example = None
    if len(hits):
        k = min(hits,key=lambda i:(speed[i],abs(angle[i])))
        data = mj.MjData(model)
        mj.mj_setState(model,data,starts[k],STATE)
        trace = np.zeros((1,STEPS,starts.shape[1]))
        for j in range(STEPS):
            mj.mj_step(model,data)
            mj.mj_getState(model,data,trace[0,j],STATE)
        assert all(v.item() for v in score(trace))
        ds,da = np.meshgrid(np.linspace(.97,1.03,9),np.linspace(-1,1,9))
        nearby = initial(model,speed[k]*ds.ravel(),angle[k]+da.ravel())
        trials,_ = search(model,nearby,4)
        example = dict(speed_m_s=speed[k],degrees=angle[k],replayed=True,
                       nearby_passed=int(trials.all(1).sum()),nearby_total=len(trials))
    report = dict(mujoco=mj.__version__,futures=len(starts),seconds_per_future=STEPS*model.opt.timestep,
                  steps=STEPS,wall_seconds=times,median_seconds={k:float(np.median(v)) for k,v in times.items()},
                  both_red=int(ref[:,0].sum()),both_red_blue_protected=len(hits),example=example)
    print(json.dumps(report,indent=2))
    (ROOT/"probe.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    main()
