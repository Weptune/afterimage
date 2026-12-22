"""MJCF dynamics, converted by a proper rotation from Z-up to Y-up."""
import sys
import json
from pathlib import Path
from protocol import ROOT, seed, digest
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'sandbox/mujoco_native'))
import numpy as np
import mujoco as mj
from xml.etree import ElementTree as ET
from motor_study_data import xml_for

def observe_demo(m,q,v,plan,positions,reference,local):
    """CPU-only inverse probe, independently runnable for either demonstration."""
    from motor_replay import Schedule
    from motor_adapter import observe
    u=np.repeat(np.asarray([r[1:] for r in plan])*m.actuator_ctrlrange[:,1],60,axis=0)
    sc=Schedule(np.arange(10,181,10),u,initial=(q,v))
    native=positions[1:19][...,[0,2,1]]*[1,-1,1]
    e=observe(m,sc,native,local_mass=local)
    np.testing.assert_allclose(e.trace.positions,reference[1:19][...,[0,2,1]]*[1,-1,1],atol=1e-6)
    return e

def up(v):
    return [float(v[0]),float(v[2]),-float(v[1])]

def menu(key,nu):
    rng=np.random.default_rng(seed(key))
    return [[[i*60,*row] for i,row in enumerate(rng.uniform(-.85,.85,(3,nu)))]
            for _ in range(14)]

def run(m,d,q,v,plan,seconds,full):
    mj.mj_resetData(m,d)
    d.qpos[:]=q
    d.qvel[:]=v
    frames,contacts,active=[],[],set()
    controls={row[0]:row[1:] for row in plan}
    vel=np.empty(6)
    quat=np.empty(4)
    for tick in range(int(120*seconds)+1):
        if tick%10==0:
            mj.mj_forward(m,d)
            frame=[]
            for g in range(m.ngeom):
                if m.geom_bodyid[g]==0:continue
                p=up(d.geom_xpos[g])
                if full:
                    mj.mju_mat2Quat(quat,d.geom_xmat[g])
                    mj.mj_objectVelocity(m,d,mj.mjtObj.mjOBJ_GEOM,g,vel,0)
                    p+=up(quat[1:])+[float(quat[0])]+up(vel[3:])+up(vel[:3])
                frame.append(p)
            frames.append(frame)
        if tick==int(seconds*120):break
        if tick in controls:
            d.ctrl[:]=controls[tick]*m.actuator_ctrlrange[:,1]
        if tick==180:d.ctrl[:]=0.
        mj.mj_step(m,d)
        if d.ncon or active:
            now=set()
            for c in d.contact:
                if c.dist<=0:now.add(tuple(sorted(map(int,c.geom))))
            contacts.extend([tick+1,*pair,int(pair in now)] for pair in sorted(active^now))
            active=now
    assert not d.warning.number.any() and np.isfinite(d.qpos).all()
    return dict(frames=frames,contacts=contacts)

def nominal(j,act):
    xml=xml_for(j['family'],act,np.random.default_rng(seed(j['source'])))
    if j['family'] in ('sled','spring_pair'):
        tree=ET.fromstring(xml)
        box=tree.find(".//worldbody//geom[@type='box']")
        w,d=np.random.default_rng(seed(j['source']+'/shape')).uniform(.78,1.22,2)
        box.set('size',f'{.12*w} {.08*d} .06')
        xml=ET.tostring(tree,encoding='unicode')
    return mj.MjModel.from_xml_string(xml)

def reset(m,key):
    rng=np.random.default_rng(seed(key))
    return m.qpos0+rng.uniform(-.085,.085,m.nq),rng.uniform(-.14,.14,m.nv)

def generate(j,emit):
    models={}
    for start,spec in enumerate(j['starts']):
        key=j['source']+'/'+str(start)
        for cell,(act,) in spec.items():
            if act not in models:
                m=nominal(j,act)
                # A compound link can have several geoms. Contact ids and
                # sampled poses both index geoms. Keep rigid membership explicit.
                bodies=[dict(dynamic=bool(b),kind='Plane' if not b else 'Link',size=up_size.tolist(),
                             rigid=int(b),parent=int(m.body_parentid[b]),shape=int(m.geom_type[g]),
                             mass=float(m.body_mass[b]),friction=float(m.geom_friction[g,0]),bounce=0.)
                        for g,b in enumerate(m.geom_bodyid) for up_size in [m.geom_size[g]]]
                if not models:
                    geom=digest([m.geom_size.tolist(),m.body_pos.tolist(),m.geom_pos.tolist()])
                    joints=[dict(rigid=int(m.jnt_bodyid[k]),type=int(m.jnt_type[k]),
                                 axis=up(m.jnt_axis[k]),anchor=up(m.jnt_pos[k]))
                            for k in range(m.njnt)]
                    emit(dict(geometry=geom,world=dict(bodies=bodies,gravity=9.81,joints=joints,
                              tendon=m.tendon_stiffness.tolist())))
                models[act]=m
            m=models[act]
            q,v=reset(m,key)
            plans=menu(key+'/actions',m.nu)
            seconds=j['seconds'][start]
            for side in range(2):
                # Hidden payload variation. Poses, control range and nominal
                # body descriptors stay fixed across the two demonstrations.
                d=mj.MjData(m)
                mass,inertia=m.body_mass[-1].copy(),m.body_inertia[-1].copy()
                factor=(.72,1.44)[side]
                m.body_mass[-1]*=factor
                m.body_inertia[-1]*=factor
                mj.mj_setConst(m,d)
                try:
                    rows=[run(m,d,q,v,p,seconds,i<2) for i,p in enumerate(plans)]
                    assert rows[-1]==run(m,d,q,v,plans[-1],seconds,False)
                    drives=[dict(joint=int(m.actuator_trnid[k,0]),limit=m.actuator_ctrlrange[k].tolist(),
                                 gain=m.actuator_gainprm[k,:3].tolist(),gear=float(m.actuator_gear[k,0]),
                                 bias=m.actuator_biasprm[k,:3].tolist(),tau=float(m.actuator_dynprm[k,0]))
                            for k in range(m.nu)]
                    emit(dict(start=start,cell=cell,side=side,plans=plans,seconds=seconds,drives=drives,
                              demos=rows[:2],tests=rows[2:]))
                finally:
                    m.body_mass[-1]=mass
                    m.body_inertia[-1]=inertia
                    mj.mj_setConst(m,d)

if __name__=='__main__':
    for j in json.loads(Path(sys.argv[1]).read_bytes()):
        with Path(j['path']).open('w') as out:
            generate(j,lambda x:out.write(json.dumps(x,separators=(',',':'),allow_nan=False)+'\n'))
        print(j['source'],flush=True)
