"""Typed outcomes and bounded, deterministic native control search. No fitting."""
import math
import time

from model import driven_bodies, motor_joint, require, mj, np

STATE = mj.mjtState.mjSTATE_INTEGRATION


def number(x):
    return type(x) in (int,float) and math.isfinite(x) and abs(x)<=1e8


def location(m,d,i):
    if i<m.nbody:
        return d.xpos[i]
    if i<m.nbody+m.ngeom:
        return d.geom_xpos[i-m.nbody]
    return d.site_xpos[i-m.nbody-m.ngeom]


def geometry(m,i):
    if i>=m.nbody:
        return {i-m.nbody}
    bodies = driven_bodies(m) if i==0 else [i]
    return {j for j,b in enumerate(m.geom_bodyid) if b in bodies}


def validate(m,rules,steps):
    require(isinstance(rules,list) and 1<=len(rules)<=6,'Expected one to six conditions.')
    limit = m.nbody+m.ngeom+m.nsite
    for i,r in enumerate(rules):
        k,a,b = r['kind'],r['a'],r.get('b')
        require(type(a) is int,'Missing target.')
        if k in ('touch','avoid'):
            require(type(b) is int and 0<=a<m.nbody+m.ngeom and 0<b<m.nbody+m.ngeom and a!=b,
                    'Invalid contact pair.')
            left,right = geometry(m,a),geometry(m,b)
            require(left and right and not left.intersection(right),'Choose distinct collidable targets.')
            if 'after' in r:
                require(k=='touch' and i>0 and r['after']==i-1 and rules[i-1]['kind']=='touch','Invalid event order.')
            if 'deadline' in r:
                require(k=='touch' and number(r['deadline']) and 0<r['deadline']<=steps*m.opt.timestep+1e-10,
                        'Increase the duration to include the requested deadline.')
            continue
        require(number(r.get('value')),'Invalid numeric target.')
        if k=='joint':
            require(0<=a<m.njnt and int(m.jnt_type[a]) in (mj.mjtJoint.mjJNT_HINGE,mj.mjtJoint.mjJNT_SLIDE),
                    'Choose a hinge or slide.')
            tol=math.pi/36 if m.jnt_type[a]==mj.mjtJoint.mjJNT_HINGE else .01
            require(number(r['tolerance']) and abs(r['tolerance']-tol)<1e-9,'Invalid tolerance.')
        elif k=='sensor':
            require(0<=a<m.nsensor and m.sensor_dim[a]==1,'Choose a scalar sensor.')
        else:
            require(0<a<limit,'Invalid body or point.')
            if k=='topple':
                require(a<m.nbody and r['value']==60,'Invalid tilt goal.')
            elif k in ('move','displace'):
                require(type(r.get('axis')) is int and r['axis'] in range(-3,4) and r['value']>=1e-8,
                        'Invalid displacement.')
            elif k in ('near','reach','stayNear'):
                require(type(b) is int and 0<b<limit and a!=b and r['value']>0,'Invalid proximity.')
            elif k=='still':
                require(r['value']>0,'Invalid motion limit.')
            else:
                require(k=='height','Unsupported condition.')
        if k in ('height','sensor'):
            require(r['sign'] in (-1,1) and type(r['always']) is bool,'Invalid threshold.')


class Monitor:
    """Read derived quantities at the actual post-step state without perturbing the solver."""
    def __init__(self,m,rules):
        self.m,self.rules=m,rules
        self.view=mj.MjData(m)
        self.pairs={i:(geometry(m,r['a']),geometry(m,r['b'])) for i,r in enumerate(rules)
                    if r['kind'] in ('touch','avoid')}
        self.sensor=any(r['kind']=='sensor' for r in rules)
        self.continuous=any(r['kind'] in ('touch','avoid','still','reach','stayNear') or r.get('always') for r in rules)

    def begin(self,d):
        self.fired=[None]*len(self.rules)
        self.values=[None]*len(self.rules)
        self.closest=[float('inf')]*len(self.rules)
        self.origins={}
        self.observe(d,0,False)

    def observe(self,d,tick,last):
        if not (self.continuous or last or tick==0):
            return
        m,v=self.m,self.view
        if self.sensor:
            mj.mj_copyData(v,m,d)
            mj.mj_forward(m,v)
        else:
            v.qpos[:]=d.qpos
            v.mocap_pos[:]=d.mocap_pos
            v.mocap_quat[:]=d.mocap_quat
            v.eq_active[:]=d.eq_active
            mj.mj_fwdPosition(m,v)
        if self.pairs:
            contacts=[(int(c.geom1),int(c.geom2)) for c in v.contact if c.dist<=0]
        for i,r in enumerate(self.rules):
            k,a=r['kind'],r['a']
            if i in self.pairs:
                b=r['b']
                left,right=self.pairs[i]
                hit=any((x in left and y in right) or (y in left and x in right) for x,y in contacts)
                if hit and self.fired[i] is None:
                    self.fired[i]=tick
                if tick%8==0 and self.fired[i] is None:
                    p=location(m,v,b)
                    dist=min(np.linalg.norm(v.geom_xpos[j]-p) for j in left)
                    self.closest[i]=min(self.closest[i],dist)
                continue
            if k in ('move','displace','still','topple') and not tick:
                self.origins[i]=(v.xmat[a].reshape(3,3)[:,2] if k=='topple' else location(m,v,a)).copy()
            if not last and not r.get('always') and k not in ('still','stayNear','reach'):
                continue
            if k in ('move','displace','still'):
                delta=location(m,v,a)-self.origins[i]
                axis=r.get('axis',0)
                x=delta[abs(axis)-1]*np.sign(axis) if axis else np.linalg.norm(delta)
            elif k=='topple':
                cosine=self.origins[i]@v.xmat[a].reshape(3,3)[:,2]
                x=math.degrees(math.acos(max(-1.,min(1.,cosine))))
            elif k in ('near','stayNear','reach'):
                x=np.linalg.norm(location(m,v,a)-location(m,v,r['b']))
            elif k=='joint':
                x=d.qpos[m.jnt_qposadr[a]]
            elif k=='sensor':
                x=v.sensordata[m.sensor_adr[a]]
            else:
                x=location(m,v,a)[2]
            prev=self.values[i]
            if prev is not None:
                if k=='reach' or r.get('sign')==1:
                    x=min(prev,x)
                else:
                    x=max(prev,x)
            self.values[i]=float(x)

    def result(self, *, margins=False):
        rows=[]
        penalty=0.
        for i,r in enumerate(self.rules):
            k,x,t=r['kind'],self.values[i],self.fired[i]
            if k in ('touch','avoid'):
                seconds=t*self.m.opt.timestep if t is not None else None
                ok=(t is None) if k=='avoid' else (t is not None and seconds<=r.get('deadline',math.inf)+1e-12)
                loss=1 if k=='avoid' else (min(self.closest[i],5.) if seconds is None else max(0,seconds-r.get('deadline',0)))
                if 'after' in r:
                    prev=self.fired[r['after']]
                    if t is not None and (prev is None or t<=prev):
                        ok=False
                        loss=1. if prev is None else (prev-t+1)*self.m.opt.timestep
                x=seconds
            else:
                require(math.isfinite(x),'Nonfinite scenario observation.')
                target=r['value']
                if k=='joint':
                    loss=(abs(x-target)-r['tolerance'])/r['tolerance']
                elif k=='displace':
                    tol=min(.01,target*.1)
                    loss=(abs(x-target)-tol)/tol
                elif k in ('still','stayNear','near','reach'):
                    loss=(x-target)/target
                else:
                    loss=(target-x)*r.get('sign',1)/max(.05,abs(target))
                ok=loss<0 if k in ('height','sensor') else loss<=0
            rows.append(dict(ok=bool(ok),value=x,tick=t))
            if margins:
                # Event predicates have no signed geometric tolerance. Preserve
                # their exact boolean semantics, including ordering and deadlines.
                if k in ('touch','avoid'):
                    margin = 1. if ok else -1.
                else:
                    margin = -float(loss)
                    if not ok and margin == 0:
                        margin = -1e-12
                rows[-1]['margin'] = margin
            if not ok:
                # Preserve the ranking of misses even far outside a narrow tolerance.
                penalty+=1+math.log1p(max(0.,float(loss)))
        return dict(ok=all(row['ok'] for row in rows),rows=rows,loss=penalty)


def bounds(m,d,mode):
    # Center at zero input or the current joint position. Unbounded control
    # channels have a bounded exploratory range, never an unlimited command.
    mid=np.zeros(m.nu)
    low=np.full(m.nu,-1.)
    high=np.ones(m.nu)
    for i in range(m.nu):
        j=motor_joint(m,i) if mode=='pd' else None
        if j is not None:
            mid[i]=d.qpos[m.jnt_qposadr[j]]
            if m.jnt_limited[j]:
                low[i],high[i]=m.jnt_range[j]
            else:
                extent=math.pi if m.jnt_type[j]==mj.mjtJoint.mjJNT_HINGE else .25
                low[i],high[i]=mid[i]-extent,mid[i]+extent
        elif m.actuator_ctrllimited[i]:
            low[i],high[i]=m.actuator_ctrlrange[i]
    return low,np.clip(mid,low,high),high


def build_recipe(values,steps,params):
    return dict(**params,values=values[0].tolist(),
                schedule=[dict(tick=i*steps//len(values),values=v.tolist()) for i,v in enumerate(values) if i])


def proposals(m,d,params,stages,rules,elite,seed=3181):
    """Axis sweeps, then correlated action sequences and mutations of low-error trials."""
    rng=np.random.default_rng(seed)
    low,mid,high=bounds(m,d,params['mode'])
    span=high-low
    for r in rules:
        if r['kind']=='joint' and params['mode']=='pd':
            for i in range(m.nu):
                if motor_joint(m,i)==r['a']:
                    v=mid.copy()
                    v[i]=np.clip(r['value'],low[i],high[i])
                    yield v[None,:]
    for power in (1.,.4,.1):
        for i in range(min(m.nu,10)):
            for limit in (high,low):
                v=mid.copy()
                v[i]+=power*(limit[i]-mid[i])
                yield v[None,:]
        if m.nu>3:
            break
    while True:
        if elite and rng.random()<.65:
            parent=elite[int(rng.integers(len(elite)))][1]
            if len(parent)==1:
                parent=np.repeat(parent,stages,0)
            seq=parent.copy()
            mask=rng.random(seq.shape)<rng.uniform(.2,1)
            seq+=mask*rng.normal(size=seq.shape)*span*rng.choice([.025,.08,.2])
        else:
            size=stages if rng.random()<.8 else 1
            seq=mid+(rng.uniform(low,high,(size,m.nu))-mid)*rng.choice([.1,.4,1.])
        yield np.clip(seq,low,high)


class Search:
    """The live timeline is immutable until a winning schedule passes a fresh replay."""
    def __init__(self,session,q,controller):
        self.start,self.steps,self.budget=q['start'],q['steps'],q['budget']
        self.rules=q['rules']
        self.m=m=session.m
        require(m.nu>0,'No actuators in this model. Import an actuated model for control search.')
        require(type(self.start) is int and self.start in session.samples,'Choose a recorded starting frame.')
        require(type(self.steps) is int and 1<=self.steps<=6000 and self.start+self.steps<=30000,
                'Use 1–6,000 solver steps and stay inside the timeline limit.')
        require(type(self.budget) is int and 1<=self.budget<=512,'Use 1 to 512 candidates.')
        require(type(q['stages']) is int and 1<=q['stages']<=8,'Use 1 to 8 control stages.')
        validate(m,self.rules,self.steps)
        self.snapshot=session.samples[self.start]
        self.d=mj.MjData(m)
        mj.mj_setState(m,self.d,self.snapshot,STATE)
        self.params=dict(mode=q['mode'],kp=q['kp'],kd=q['kd'])
        self.controller=controller
        self.monitor=Monitor(m,self.rules)
        self.tried=self.unstable=0
        self.elapsed=0.
        self.elite=[]
        self.seen=set()
        self.winner=self.best=self.baseline=None
        self.hold=dict(mode='direct',values=self.d.ctrl.tolist(),schedule=[])
        self.strategy=q.get('strategy','native')
        require(self.strategy in ('native','coarse','v2','properties','proposal'),'Unknown search strategy.')
        seed=q.get('seed',3181)
        require(type(seed) is int and 0<=seed<2**32,'Invalid seed.')
        self.stages=min(self.steps,q['stages'])
        self.generator=proposals(m,self.d,self.params,self.stages,self.rules,self.elite,seed)
        self.screen=None
        self.queue=[]
        self.clip=[]
        self.clip_ticks=[]
        if self.strategy in ('v2','properties') and self.steps>=2:
            self.clip_ticks=np.rint(np.linspace(0,self.steps,min(self.steps,18)+1)[1:]).astype(int).tolist()
        # Generator initialization reads the starting joint targets before the hold rollout.
        self.first=next(self.generator)
        self.proposal=None
        if self.strategy=='proposal':
            from proposal_planner import cursor_candidates
            self.queue,self.proposal=cursor_candidates(self,seed)
        self.finished=False

    def assess(self,recipe,*,contact_trace=None):
        d,m=self.d,self.m
        apply=self.controller(m,recipe,self.steps)
        mj.mj_resetData(m,d)
        mj.mj_setState(m,d,self.snapshot,STATE)
        self.monitor.begin(d)
        capture=self.clip_ticks if self.tried==0 else []
        def record():
            view=self.monitor.view
            view.qpos[:]=d.qpos
            view.mocap_pos[:]=d.mocap_pos
            view.mocap_quat[:]=d.mocap_quat
            mj.mj_fwdPosition(m,view)
            self.clip.append(view.xipos.copy())
        if recipe['mode']=='direct' and not self.monitor.continuous and contact_trace is None:
            # Only endpoint predicates, so let the native loop advance whole stages.
            changes=[0,*capture] if capture else [0,*[row['tick'] for row in recipe['schedule']],self.steps]
            for a,b in zip(changes,changes[1:]):
                apply(d,a)
                mj.mj_step(m,d,nstep=b-a)
                if capture:
                    record()
            self.monitor.observe(d,self.steps,True)
        else:
            for t in range(self.steps):
                apply(d,t)
                mj.mj_step(m,d)
                if contact_trace is not None:
                    contact_trace[t] = bool(d.ncon and d.contact.dist.min() <= 0)
                self.monitor.observe(d,t+1,t+1==self.steps)
                if t+1 in capture:
                    record()
        if np.any(d.warning.number) or not np.isfinite(d.qpos).all():
            return None
        return self.monitor.result(margins=contact_trace is not None)

    def candidate(self):
        if self.proposal is not None:
            return self.queue.pop(0) if self.queue else None
        if not self.queue:
            left=self.budget-1-len(self.seen)
            if left<=0:
                return None
            block=[]
            size=1 if self.strategy=='native' else 12
            for _ in range(min(left,size)):
                for attempt in range(128):
                    values=self.first if self.first is not None else next(self.generator)
                    self.first=None
                    key=values.tobytes()
                    if key not in self.seen:
                        self.seen.add(key)
                        block.append(values)
                        break
                else:
                    break
            if not block:
                return None
            if self.strategy=='native' or self.steps<2:
                self.queue=block
            else:
                if self.screen is None:
                    from screen import Screen
                    self.screen=Screen(self)
                self.queue=self.screen.shortlist(block)
        return self.queue.pop(0)

    def batch(self):
        require(not self.finished,'Search already complete.')
        begin=time.perf_counter()
        for _ in range(12):
            if self.tried==0:
                recipe=self.hold
            else:
                values=self.candidate()
                if values is None:
                    self.finished=True
                    break
                recipe=build_recipe(values,self.steps,self.params)
            result=self.assess(recipe)
            self.tried+=1
            if self.tried==1:
                self.baseline=result
            if result is None:
                self.unstable+=1
            else:
                if self.best is None or result['loss']<self.best['loss']:
                    self.best=result
                if result['ok']:
                    self.winner=recipe
                if self.tried>1:
                    self.elite.append((result['loss'],values))
                    self.elite.sort(key=lambda e:e[0])
                    del self.elite[6:]
            if self.winner or self.tried>=self.budget:
                self.finished=True
                break
            if time.perf_counter()-begin>.35:
                break
        self.elapsed+=time.perf_counter()-begin
        return dict(tried=self.tried,unstable=self.unstable,done=self.finished,found=bool(self.winner),
                    strategy=self.strategy,proposed=self.tried if self.proposal else 1+len(self.seen),
                    proposal=self.proposal,screen=self.screen.info if self.screen else None,
                    best=self.best,baseline=self.baseline,ms=round(self.elapsed*1000))

