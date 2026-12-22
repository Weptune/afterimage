"""Does a chosen second recording help more than a random one? Conventional estimation only."""
from copy import copy

from blind_panel import excitation, hidden, path, source
from demo_physics import track
from model import mj, np
from v2_adapter import moving_bodies

POOL=range(2,34)          # Motor sequences a planner may request. 0 is the shared first clip, 1 is held out.
PRIOR=(.4,.4,.6)          # Assumed spread of log link mass, log gravity and log friction around the file values.


class World:
    """Public model, its motor sequences and one private simulator that only returns recordings."""
    def __init__(self,name,index,shift,rep=0,noise=0.):
        self.name,self.index,self.shift,self.rep,self.noise=name,index,shift,rep,noise
        self.base=source(name).m
        self.ids=moving_bodies(self.base)
        self.truth=mj.MjModel.from_xml_path(str(path(name)))
        self.draw=hidden(self.truth,index+1001*rep,shift)

    def commands(self,probe):
        """Even requests are gentle like the first clip. Odd ones use nearly the full motor range."""
        t,u=excitation(self.base,self.index,probe)
        if probe in POOL and probe%2:
            mid=self.base.actuator_ctrlrange.mean(1)
            u=mid+3*(u-mid)
        return t,u

    def record(self,probe):
        t,u=self.commands(probe)
        y=track(self.truth,t,u,self.ids)
        if y is None:
            return None
        if self.noise:
            y=y+np.random.default_rng([self.index,self.rep,ord(self.shift[1]),probe]).normal(0,self.noise,y.shape)
        return t,u,y


class Body:
    """Editable copy of the public model with log ratios for every link mass, gravity and friction."""
    def __init__(self,base,ids):
        self.base,self.ids=base,ids
        self.m=copy(base)
        self.d=mj.MjData(self.m)
        self.n=len(ids)+2
        self.sd=np.r_[np.full(len(ids),PRIOR[0]),PRIOR[1:]]
        self.simulations=0

    def set(self,x):
        b,m,ids=self.base,self.m,self.ids
        mass=np.exp(x[:-2])
        m.body_mass[ids]=b.body_mass[ids]*mass
        m.body_inertia[ids]=b.body_inertia[ids]*mass[:,None]
        m.opt.gravity[2]=b.opt.gravity[2]*np.exp(x[-2])
        m.geom_friction[:,0]=b.geom_friction[:,0]*np.exp(x[-1])
        mj.mj_resetData(m,self.d)
        mj.mj_setConst(m,self.d)
        return m

    def run(self,x,ticks,u):
        self.simulations+=1
        return track(self.set(x),ticks,u,self.ids)


def rms(ys,clips):
    if any(y is None for y in ys):
        return np.inf
    return float(np.sqrt(np.mean([np.mean(np.sum((y-c[2])**2,-1)) for y,c in zip(ys,clips)])))


def coarse(body,clips):
    """The archived thorough estimator, scored on all supplied recordings together."""
    big=np.argsort(-body.base.body_mass[body.ids])[:min(3,len(body.ids))]
    def expand(s):
        x=np.zeros(body.n)
        x[:-2]=s[0]
        x[big]+=s[3:]
        x[:-2]=x[:-2].clip(-.9,.9)
        x[-2:]=s[1:3]
        return x
    s=np.zeros(3+len(big))
    best=rms([body.run(expand(s),*c[:2]) for c in clips],clips)
    for radius in (.45,.17):
        for j in range(len(s)):
            center=s.copy()
            for sign in (1,-1):
                t=center.copy()
                t[j]+=radius*sign
                e=rms([body.run(expand(t),*c[:2]) for c in clips],clips)
                if e<best:
                    best,s=e,t
    return expand(s)


def jacobian(body,x,clips,ys,h=.01):
    cols=[]
    for j in range(body.n):
        e=x.copy()
        e[j]+=h
        parts=[]
        for c,y in zip(clips,ys):
            z=body.run(e,*c[:2])
            parts.append((z-y).ravel()/h if z is not None else np.zeros(y.size))
        cols.append(np.concatenate(parts))
    return np.stack(cols,1)


def refine(body,clips,x,sigma,rounds=12,enough=0.):
    """Damped least squares on every parameter, with the weak prior above. Stops once the error is below enough."""
    def total(x):
        ys=[body.run(x,*c[:2]) for c in clips]
        if any(y is None for y in ys):
            return np.inf,None
        r=np.concatenate([(y-c[2]).ravel() for y,c in zip(ys,clips)])
        return float(r@r/sigma**2+np.sum((x/body.sd)**2)),ys
    f,ys=total(x)
    damp=1e-2
    for _ in range(rounds):
        if f<enough:
            break
        r=np.concatenate([(y-c[2]).ravel() for y,c in zip(ys,clips)])
        J=jacobian(body,x,clips,ys)
        H=J.T@J/sigma**2+np.diag(body.sd**-2)
        g=J.T@r/sigma**2+x/body.sd**2
        old=f
        for _ in range(6):
            step=np.linalg.solve(H+damp*np.diag(np.diag(H)),-g).clip(-.5,.5)
            new=(x+step).clip(-1.5,1.5)
            q,z=total(new)
            if q<f:
                x,f,ys=new,q,z
                damp=max(damp/5,1e-7)
                break
            damp*=6
        else:
            break
        if old-f<1e-3*max(1.,f):
            break
    return x


def goal_gradient(body,x,task,recipe,assess,h=.02):
    """How the predicted goal measurements of the current plan move with each physical parameter."""
    def values(x):
        r=assess(body.set(x),task,recipe)
        return np.array([row['value']/tolerance(rule) for row,rule in zip(r['rows'],task['rules'])]) if r else None
    zero=values(x)
    if zero is None:
        return None
    G=[]
    for j in range(body.n):
        e=x.copy()
        e[j]+=h
        v=values(e)
        G.append((v-zero)/h if v is not None else np.zeros_like(zero))
    return np.stack(G,1)


def tolerance(rule):
    return rule.get('tolerance') or min(.01,.1*abs(rule['value'])) or .01


def rank(body,x,world,first,sigma,gradients=()):
    """Score every possible second recording on the estimated model only. No private result is read.

    general  expected information about all parameters
    goal     expected cut in the variance of what the current plan would achieve, one entry per gradient
    """
    prior=np.diag(body.sd**-2)
    J=jacobian(body,x,[first],[body.run(x,*first[:2])])
    cov=np.linalg.inv(J.T@J/sigma**2+prior)
    before=[np.trace(G@cov@G.T) if G is not None else 0. for G in gradients]
    rows=[]
    for p in POOL:
        t,u=world.commands(p)
        y=body.run(x,t,u)
        if y is None:
            continue
        K=jacobian(body,x,[(t,u,y)],[y])
        info=K.T@K/sigma**2
        after=np.linalg.inv(np.linalg.inv(cov)+info)
        gain=np.linalg.slogdet(np.eye(body.n)+cov@info)[1]
        rows.append((p,float(gain),[float(b-np.trace(G@after@G.T)) if G is not None else 0. for b,G in zip(before,gradients)]))
    return rows


def fit(body,clips,sigma,start=None,horizons=(3,6,9,12,15,18)):
    """Match the opening of every recording first, then extend. Contacts make the full error surface jagged.

    Tries the file values, the coarse estimate and an earlier estimate, and keeps the best full match.
    """
    def score(x):
        ys=[body.run(x,*c[:2]) for c in clips]
        if any(y is None for y in ys):
            return np.inf
        r=np.concatenate([(y-c[2]).ravel() for y,c in zip(ys,clips)])
        return float(r@r/sigma**2+np.sum((x/body.sd)**2))
    size=sum(c[2].size for c in clips)
    found=[]
    starts=[start] if start is not None else []
    starts+=[np.zeros(body.n),None]
    for x in starts:
        x=coarse(body,clips) if x is None else x.copy()
        found.append((score(x),x))
        for h in horizons:
            part=[(t[:h],u[:h],y[:h]) for t,u,y in clips]
            # Short openings only need to reach the noise. The full recordings get the complete polish.
            x=refine(body,part,x,sigma,*(4,1.3*sum(c[2].size for c in part)) if h<18 else (12,))
            found.append((score(x),x))
        best=min(found,key=lambda r:r[0])
        if best[0]<1.5*size:          # Already at the noise level.
            break
    return min(found,key=lambda r:r[0])[1]
