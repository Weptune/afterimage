"""Feasibility check, not a study. Hidden forces that the shared first recording cannot see.

Thresholds are placed just outside what the first recording reaches, using private access to the world.
Mass, gravity and friction are the public file values here. Rewrite this properly before relying on it.
"""
import json,sys
from multiprocessing import Pool
from second_demo import *
from blind_panel import TASKS,SEEDS,manifest
from blind_search import search,measure
P=manifest(); names=list(TASKS)
class Mech:
    """Extra generalised force, active only past a threshold."""
    def __init__(s,kind,**k): s.kind=kind; s.__dict__.update(k); s.hit=0
    def __call__(s,m,d):
        if s.kind=='wind':
            x=s.side*(d.xipos[s.body,s.axis]-s.x0)
            if x>0:
                s.hit+=1; f=np.zeros(3); f[s.axis]=-s.side*s.F; mj.mj_applyFT(m,d,f,np.zeros(3),d.xipos[s.body],s.body,d.qfrc_passive);
            return
        q=d.qpos[s.qa]; v=d.qvel[s.da]
        if s.kind=='governor':
            if abs(v)>s.x0: s.hit+=1; d.qfrc_passive[s.da]-=s.F*(v-np.sign(v)*s.x0)/s.x0
        elif s.side*(q-s.x0)>0:
            s.hit+=1
            d.qfrc_passive[s.da]-= s.F*(q-s.x0)/s.w if s.kind=='tether' else s.F*v/s.v
def on(f,mech):
    mj.set_mjcb_passive(mech); mech.hit=0
    try: r=f()
    finally: mj.set_mjcb_passive(None)
    return r,mech.hit>0
def trace(m,t,u):
    d=mj.MjData(m); Q=[];V=[];X=[];F=[]; l=0
    for a,c in zip(t,u):
        d.ctrl[:]=c
        for _ in range(int(a)-l): mj.mj_step(m,d); Q.append(d.qpos.copy());V.append(d.qvel.copy());X.append(d.xipos.copy());F.append(d.qfrc_actuator.copy())
        l=int(a)
    return map(np.array,(Q,V,X,F))
def job(a):
    i,kind,rep=a; rng=np.random.default_rng([99,i,rep,len(kind)]); w=World(names[i],i,'mass',0); m=w.base
    t,u=w.commands(0); Q,V,X,_=trace(m,t,u); Qs,Vs,Xs,Fs=trace(m,*w.commands(3))
    js=[j for j in range(m.njnt) if m.jnt_type[j] in (2,3) and np.ptp(Q[:,m.jnt_qposadr[j]])>1e-3]
    j=int(rng.choice(js)); qa=int(m.jnt_qposadr[j]); da=int(m.jnt_dofadr[j]); side=int(rng.choice([-1,1])); q=Q[:,qa]; w0=np.ptp(q)
    F=max(np.abs(Fs[:,da]).max(),.3*np.abs(Fs).max())
    if kind=='wind':
        b=int(rng.choice(w.ids)); ax=0; x=X[:,b,0]; k=Mech(kind,body=b,axis=ax,side=side,x0=side*(side*x).max()+side*.05*max(np.ptp(x),.02),F=1.*9.81*m.body_mass[w.ids].sum()*.5)
    elif kind=='governor': k=Mech(kind,qa=qa,da=da,x0=1.05*np.abs(V[:,da]).max(),F=F,side=1)
    else: k=Mech(kind,qa=qa,da=da,side=side,x0=side*(side*q).max()+side*.05*w0,w=max(w0*.3,.02),v=max(np.abs(V[:,da]).max()*.3,.05),F=F)
    same,_=on(lambda:track(m,t,u,w.ids),k); base=track(m,t,u,w.ids)
    ident=bool(same is not None and np.array_equal(same,base)); trig={}
    for p in POOL:
        c=w.commands(p); y0=track(m,*c,w.ids); y1,h=on(lambda:track(m,*c,w.ids),k)
        if y0 is None or y1 is None: continue
        trig[p]=float(np.sqrt(((y0-y1)**2).sum(-1).mean()))
    naive=inf=n=0
    for g in P[names[i]]['tasks']:
        for s in SEEDS:
            n+=1
            r,_=search(m,g,s,'native'); pr,_h=on(lambda:measure(m,g,r),k); naive+=bool(pr and pr.get('outcome',{}).get('ok'))
            (r,_z),_h=on(lambda:search(m,g,s,'native'),k); pr,_h=on(lambda:measure(m,g,r),k); inf+=bool(pr and pr.get('outcome',{}).get('ok'))
    return dict(world=names[i],kind=kind,ident=ident,trig=trig,naive=naive,inf=inf,n=n)
if __name__=='__main__':
    J=[(i,k,r) for i in range(9) for k in ('tether','stick','governor','wind') for r in (0,1,2)]; R=[]
    with Pool(2) as p:
        for r in p.imap_unordered(job,J): R.append(r); json.dump(R,open(sys.argv[1],'w'))
