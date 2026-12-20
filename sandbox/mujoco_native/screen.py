"""Bounded coarse ranking only. The source model and its integration state stay read-only."""
from copy import copy
from time import perf_counter

from mujoco.rollout import Rollout

from scenario import Monitor, STATE, build_recipe
from model import mj, np, require
from v2_adapter import moving_bodies, calibrate

FULL=mj.mjtState.mjSTATE_FULLPHYSICS
USER=mj.mjtState.mjSTATE_USER


def packed(m,d,kind):
    a=np.empty(mj.mj_stateSize(m,kind))
    mj.mj_getState(m,d,a,kind)
    return a


class Screen:
    def __init__(self,job):
        start=perf_counter()
        fine=job.m
        self.steps=n=max(job.stages,(job.steps+3)//4)
        require(fine.nbody<=161 and fine.ngeom<=1500,'Screen exceeds the body or geometry budget. Use native physics.')
        require(n*(mj.mj_stateSize(fine,STATE)+fine.nsensordata)*12<=8000000,
                'Screen too large. Reduce duration or use native physics.')
        self.m=m=copy(fine)
        m.opt.timestep*=job.steps/n
        self.snapshot=job.snapshot
        self.controller=job.controller
        self.params=job.params
        self.d=d=mj.MjData(m)
        mj.mj_setState(m,d,self.snapshot,STATE)
        self.info=dict(steps=n,screened=0,discardedUnstable=0,screenMs=0.,firstRanking=[])
        self.forces=None
        if job.strategy in ('v2','properties'):
            ids=moving_bodies(m)
            require(len(ids)>0 and job.baseline is not None,'No stable moving-body demonstration. Use native physics.')
            # Pair observations from the already charged hold trial with the same
            # controls on the coarse clock, interpolated to the observation times.
            ref=mj.MjData(m)
            mj.mj_setState(m,ref,self.snapshot,STATE)
            apply=job.controller(m,job.hold,n)
            mj.mj_forward(m,d)
            nominal=[d.xipos[ids].copy()]
            for t in range(n):
                apply(ref,t)
                mj.mj_step(m,ref)
                mj.mj_fwdPosition(m,ref)
                nominal.append(ref.xipos[ids].copy())
            require(not np.any(ref.warning.number),'Unstable coarse reference. Use native physics.')
            times=np.asarray(job.clip_ticks)*n/job.steps
            lo=np.floor(times).astype(int)
            f=(times-lo)[:,None,None]
            nominal=np.stack(nominal)
            predicted=(1-f)*nominal[lo]+f*nominal[np.minimum(lo+1,n)]
            forces,model=calibrate(m,d,ids,np.stack(job.clip)[:,ids],predicted,job.steps*fine.opt.timestep,
                                   use_field=job.strategy=='v2')
            self.info.update(model)
            if forces is not None:
                self.forces=forces[np.minimum(len(forces)-1,np.arange(n)*len(forces)//n)]
        mj.mj_setState(m,d,self.snapshot,STATE)
        self.initial=packed(m,d,FULL)
        self.warm=d.qacc_warmstart.copy()
        self.user=packed(m,d,USER)
        self.judge=Monitor(m,job.rules)
        if self.params['mode']=='direct':
            self.pool=Rollout(nthread=4)
            self.workers=[mj.MjData(m) for _ in range(4)]
        self.info['setupMs']=round((perf_counter()-start)*1000,3)

    def direct(self,plans):
        m,n=self.m,self.steps
        controls=np.broadcast_to(self.user,(len(plans),n,len(self.user))).copy()
        for row,values in zip(controls,plans):
            # Match the integer stage boundaries in build_recipe.
            idx=((np.arange(n)+1)*len(values)-1)//n
            row[:,:m.nu]=values[idx]
        if self.forces is not None:
            off=m.nu+m.nv
            controls[:,:,off:off+6*m.nbody]+=self.forces.reshape(n,-1)
        paths,_=self.pool.rollout(m,self.workers,self.initial,controls,control_spec=USER.value,
                                  initial_warmstart=self.warm)
        d=self.d
        for path,commands in zip(paths,controls):
            if not np.isfinite(path).all() or abs(path[-1,0]-self.initial[0]-m.opt.timestep*n)>1e-7:
                yield None
                continue
            mj.mj_setState(m,d,self.snapshot,STATE)
            self.judge.begin(d)
            for t in (range(n) if self.judge.continuous else [n-1]):
                mj.mj_setState(m,d,path[t],FULL)
                mj.mj_setState(m,d,commands[t],USER)
                self.judge.observe(d,t+1,t+1==n)
            yield self.judge.result()

    def feedback(self,plans):
        m,d=self.m,self.d
        for values in plans:
            mj.mj_resetData(m,d)
            mj.mj_setState(m,d,self.snapshot,STATE)
            self.judge.begin(d)
            apply=self.controller(m,build_recipe(values,self.steps,self.params),self.steps)
            base=d.xfrc_applied.copy()
            for t in range(self.steps):
                if self.forces is not None:
                    d.xfrc_applied[:]=base+self.forces[t]
                apply(d,t)
                mj.mj_step(m,d)
                if np.any(d.warning.number):
                    break
                self.judge.observe(d,t+1,t+1==self.steps)
            yield None if np.any(d.warning.number) else self.judge.result()

    def shortlist(self,plans):
        start=perf_counter()
        method=self.direct if self.params['mode']=='direct' else self.feedback
        results=list(method(plans))
        order=sorted(range(len(plans)),key=lambda i: results[i]['loss'] if results[i] else float('inf'))
        if not self.info['firstRanking']:
            self.info['firstRanking']=order
        self.info['screened']+=len(plans)
        self.info['discardedUnstable']+=sum(x is None for x in results)
        self.info['screenMs']+=round((perf_counter()-start)*1000,3)
        # Include the earliest proposals if every coarse trajectory diverges.
        return [plans[i] for i in order[:(len(plans)+3)//4]]

