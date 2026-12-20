"""One local native session. No model training or executable user callbacks."""
import json
import os
import sys
import time
from types import SimpleNamespace

from model import compile_files, describe, motor_joint, require, mj, np
from scenario import Search, Monitor, validate

STATE = mj.mjtState.mjSTATE_INTEGRATION


def state(m, d):
    out = np.empty(mj.mj_stateSize(m, STATE))
    mj.mj_getState(m, d, out, STATE)
    return out


def initial(m, key):
    d = mj.MjData(m)
    if key != -1:
        require(type(key) is int and 0 <= key < m.nkey, 'Invalid keyframe.')
        mj.mj_resetDataKeyframe(m, d, key)
    return d


def frame(m, d, view, tick):
    # mj_step leaves some derived fields at the pre-integration pose. Compute
    # post-step poses and sensors on a separate copy to leave warm starts intact.
    mj.mj_copyData(view, m, d)
    mj.mj_forward(m, view)
    poses = np.column_stack((view.xpos, view.xquat))
    require(np.isfinite(poses).all() and np.isfinite(view.sensordata).all(), 'Nonfinite poses or sensors.')
    return dict(tick=tick, time=d.time, qpos=d.qpos.tolist(), qvel=d.qvel.tolist(), act=d.act.tolist(),
                ctrl=d.ctrl.tolist(), force=view.actuator_force.tolist(), sensors=view.sensordata.tolist(),
                contacts=view.ncon, poses=poses.tolist())


def numbers(values, n):
    require(isinstance(values, list) and len(values) == n and all(type(v) in (int,float) for v in values),
            'Expect one numeric command per actuator.')
    a = np.asarray(values, dtype=float)
    require(np.isfinite(a).all() and (np.abs(a)<=1e8).all(), 'Invalid command magnitude.')
    return a


def controller(m, recipe, steps):
    # All schedule offsets are integer solver ticks relative to the branch.
    schedule = recipe.get('schedule', [])
    require(isinstance(schedule, list) and len(schedule) <= steps, 'Invalid control schedule.')
    commands = {0:numbers(recipe['values'],m.nu)}
    last = -1
    for row in schedule:
        t = row['tick']
        require(type(t) is int and last<t<steps, 'Schedule ticks must increase and lie within the run.')
        commands[t] = numbers(row['values'],m.nu)
        last = t
    mode = recipe['mode']
    require(mode in ('direct','pd'), 'Use direct control or joint PD.')
    motors = []
    if mode == 'pd':
        kp,kd = numbers([recipe['kp'],recipe['kd']],2)
        require(min(kp,kd)>=0, 'Negative feedback gains.')
        for i in range(m.nu):
            j = motor_joint(m,i)
            if j is not None:
                motors.append((i,m.jnt_qposadr[j],m.jnt_dofadr[j],m.actuator_gear[i,0]*m.actuator_gainprm[i,0]))
        require(motors, 'PD requires a hinge or slide with a direct motor.')
    limited = np.flatnonzero(m.actuator_ctrllimited)
    lo,hi = m.actuator_ctrlrange[limited].T
    target = commands[0]

    def apply(d, tick):
        nonlocal target
        if tick in commands:
            target = commands[tick]
        d.ctrl[:] = target
        for i,q,v,gain in motors:
            d.ctrl[i] = (kp*(target[i]-d.qpos[q])-kd*d.qvel[v])/gain
        d.ctrl[limited] = np.clip(d.ctrl[limited],lo,hi)
    return apply


def verify(m, key, controls, samples, frames, goal=None):
    # No browser poses, snapshots or controller code supply the reference state.
    d = initial(m,key)
    scratch = mj.MjData(m)
    peaks = dict(integration=0.,pose=0.,sensor=0.)
    discrepancies = 0
    if goal:
        judge=Monitor(m,goal.rules)
        if not goal.start:
            judge.begin(d)
    def compare(a,b,k):
        peaks[k] = max(peaks[k],float(np.max(np.abs(np.asarray(a)-b),initial=0.)))
    for tick,u in enumerate(controls,1):
        d.ctrl[:] = u
        mj.mj_step(m,d)
        if goal:
            if tick==goal.start:
                judge.begin(d)
            elif tick>goal.start:
                judge.observe(d,tick-goal.start,tick==len(controls))
        if tick not in samples:
            continue
        compare(state(m,d),samples[tick],'integration')
        mj.mj_copyData(scratch,m,d)
        mj.mj_forward(m,scratch)
        f = frames[tick]
        compare(scratch.xpos,np.asarray(f['poses'])[:,:3],'pose')
        compare(scratch.xquat,np.asarray(f['poses'])[:,3:],'pose')
        compare(scratch.sensordata,f['sensors'],'sensor')
        discrepancies += int(scratch.ncon != f['contacts'])
    check=dict(ok=not discrepancies and max(peaks.values())<=1e-9, ticks=len(controls),
               samples=len(samples)-1, maxError=peaks, contactMismatches=discrepancies)
    if goal:
        check['goal']=judge.result()
    return check


class Session:
    def __init__(self, package):
        self.m,self.name,self.used = compile_files(package['root'],package['files'])
        self.view = mj.MjData(self.m)
        self.reset(-1)

    def reset(self, key):
        self.search=None
        d = initial(self.m,key)
        f = frame(self.m,d,self.view,0)
        self.key,self.samples,self.frames,self.controls = key,{0:state(self.m,d)},{0:f},[]
        return dict(frames=[f],key=key)

    def run(self, start, steps, recipe, stride, goal=None):
        self.search=None
        m = self.m
        require(type(start) is int and start in self.samples,'Choose a recorded frame.')
        require(type(steps) is int and steps>0 and start+steps<=30000,'Keep each timeline within 30,000 solver steps.')
        require(type(stride) is int and stride>0,'Invalid sample interval.')
        apply = controller(m,recipe,steps)
        samples = {k:v for k,v in self.samples.items() if k<=start}
        frames = {k:v for k,v in self.frames.items() if k<=start}
        controls = self.controls[:start]
        count = len(samples)+(steps+stride-1)//stride
        width = m.nbody*7+m.nq+m.nv+m.na+m.nsensordata+2*m.nu+8
        require(count<=2401 and width*count<=1200000 and (start+steps)*m.nu<=2000000,
                'Timeline too large. Reset or reduce the duration or sample rate.')
        d = mj.MjData(m)
        mj.mj_setState(m,d,samples[start],STATE)
        begin = time.perf_counter()
        for k in range(steps):
            apply(d,k)
            controls.append(d.ctrl.copy())
            mj.mj_step(m,d)
            if np.any(d.warning.number):
                raise ValueError('MuJoCo reported a numerical or capacity warning. Reduce the command or check the model.')
            if (k+1)%stride==0 or k+1==steps:
                t = start+k+1
                samples[t] = state(m,d)
                require(np.isfinite(samples[t]).all(),'Unstable native state.')
                frames[t] = frame(m,d,self.view,t)
        ms = (time.perf_counter()-begin)*1000
        check = verify(m,self.key,controls,samples,frames,goal)
        if goal:
            require(check['ok'] and check['goal']['ok'],'Candidate failed native replay. Original timeline preserved.')
        self.samples,self.frames,self.controls = samples,frames,controls
        return dict(frames=list(frames.values()),verification=check,ms=ms,key=self.key)

    def dispatch(self, q):
        if q['op']=='plan':
            self.search=None
            self.search=Search(self,q,controller)
            return self.search.batch()
        if q['op']=='more':
            require(self.search is not None,'Start a new search.')
            return self.search.batch()
        if q['op']=='stop':
            self.search=None
            return dict(stopped=True)
        if q['op']=='accept':
            job=self.search
            require(job is not None and job.winner,'No successful candidate.')
            result=self.run(job.start,job.steps,job.winner,q['stride'],goal=job)
            return dict(**result,recipe=job.winner)
        if q['op']=='reset':
            return self.reset(q['key'])
        if q['op']=='run':
            return self.run(q['start'],q['steps'],q['controller'],q['stride'])
        if q['op']=='trace':
            return dict(key=self.key,ctrl=[u.tolist() for u in self.controls])
        if q['op']=='check':
            goal=SimpleNamespace(start=q['start'],rules=q['rules'])
            require(type(goal.start) is int and 0<=goal.start<len(self.controls) and
                    len(self.controls)-goal.start<=6000,'Invalid saved scenario interval.')
            validate(self.m,goal.rules,len(self.controls)-goal.start)
            return verify(self.m,self.key,self.controls,self.samples,self.frames,goal)
        raise ValueError('Unknown native operation.')


if __name__=='__main__':
    # Native libraries can write diagnostics to stdout. Keep JSON on a separate descriptor.
    output = os.fdopen(os.dup(1),'w',encoding='utf-8')
    os.dup2(2,1)
    session = None
    for line in sys.stdin:
        try:
            q = json.loads(line)
            if q['op']=='open':
                candidate = Session(q)
                result = dict(model=describe(candidate.m),name=candidate.name,used=candidate.used,
                              frames=list(candidate.frames.values()),key=-1)
                session = candidate
            else:
                require(session is not None,'Reopen the MuJoCo model.')
                result = session.dispatch(q)
            message = json.dumps(result, allow_nan=False, separators=(',',':'))
        except Exception as e:
            message = json.dumps(dict(error=str(e)[:400]))
        print(message,file=output,flush=True)
