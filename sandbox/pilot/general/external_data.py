"""Package external assets, native demonstrations and sealed outcomes separately."""
from copy import copy
import sys
import json
import numpy as np
from external_sources import ROOT,SOURCE,LOCK,verify,sha
from protocol import digest,EVIDENCE
from build import filehash
from objectives import goals,costs
from motors import mj,up,reset,menu,run

def imported(id):
    src=next(e for e in json.loads(SOURCE.read_bytes()) if e['id']==id)
    data=(ROOT/src['file']).read_bytes()
    assert sha(data)==src['sha256']
    m=mj.MjModel.from_xml_string(data.decode())
    original=m.opt.timestep
    m.opt.timestep=1/120
    return m,original

def motor_scene(m):
    bodies=[dict(dynamic=bool(b),kind='Link' if b else 'Plane',size=m.geom_size[g].tolist(),
                 rigid=int(b),parent=int(m.body_parentid[b]),shape=int(m.geom_type[g]),mass=float(m.body_mass[b]),
                 friction=float(m.geom_friction[g,0]),bounce=0.) for g,b in enumerate(m.geom_bodyid)]
    joints=[dict(rigid=int(m.jnt_bodyid[k]),type=int(m.jnt_type[k]),axis=up(m.jnt_axis[k]),anchor=up(m.jnt_pos[k]))
            for k in range(m.njnt)]
    return dict(bodies=bodies,gravity=float(-m.opt.gravity[2]),joints=joints,tendon=m.tendon_stiffness.tolist())

def drives(m):
    return [dict(joint=int(m.actuator_trnid[k,0]),limit=m.actuator_ctrlrange[k].tolist(),
                 gain=m.actuator_gainprm[k,:3].tolist(),gear=float(m.actuator_gear[k,0]),
                 bias=m.actuator_biasprm[k,:3].tolist(),tau=float(m.actuator_dynprm[k,0])) for k in range(m.nu)]

def motor_rows(m,id,link):
    for i in range(4):
        key='external-budget-v1/'+id+'/'+str(i)
        q,v=reset(m,key)
        plans=menu(key+'/actions',m.nu)
        seconds=3 if i%2 else 1.5
        for side,ratio in enumerate((.72,1.44)):
            hidden=copy(m)
            hidden.body_mass[link]*=ratio
            hidden.body_inertia[link]*=ratio
            data=mj.MjData(hidden)
            mj.mj_setConst(hidden,data)
            def simulate(plan,full=False):return run(hidden,data,q,v,plan,seconds,full)
            demos=[simulate(p,True) for p in plans[:2]]
            tests=[simulate(p) for p in plans[2:]]
            assert tests[-1]==simulate(plans[-1])
            yield dict(start=i,side=side,plans=plans,seconds=seconds,demos=demos,tests=tests,drives=drives(m))

def shape_scene(id):
    world=json.loads((ROOT/(id+'-mesh.json')).read_bytes())['world']
    world['meshes']['terrain']=world['meshes'].pop('level')
    world['bodies'][2]['asset']='terrain'
    for i,b in enumerate(world['bodies']):
        if b['dynamic']:
            for k in ('pos','rot','vel','spin'):del b[k]
    return world

def save(id,kind,world,rows):
    job=dict(engine=kind,tier=1,source='external-budget-v1/'+id)
    moving=[i for i,b in enumerate(world['bodies']) if b['dynamic']]
    entries=[]
    truth=[]
    for r in rows:
        i=r['start']
        plan=r['plans']
        assert len({digest(x) for x in plan})==14
        g=goals(job,i)
        if kind=='rapier':
            # Point the same objective templates toward the second object's initial heading.
            a,b=np.array(r['demos'][0]['frames'][0])[:,:3]
            angle=np.arctan2(b[2]-a[2],b[0]-a[0])
            co,si=np.cos(angle),np.sin(angle)
            for goal in g:
                for key in ('a','b'):
                    x,y,z=goal[key]
                    goal[key]=[co*x-si*z,y,si*x+co*z]
        packet=dict(seconds=r['seconds'],mode='motor' if kind=='mujoco' else 'impulse',
                    observations=[dict(plan=p,**d) for p,d in zip(plan[:2],r['demos'],strict=True)],
                    drives=r.get('drives',[]),goals=g,candidates=plan[2:])
        token=digest([id,i,r['side']])
        entries.append(dict(id=token,packet=packet))
        truth.append(dict(id=token,start=i,side=r['side'],cost=costs(job,r,g,moving).tolist(),
                          contacts=sum(any(on and moving[0] in (a,b) and (a==2 or b==2)
                                      for _,a,b,on in t['contacts']) for t in r['tests']) if kind=='rapier' else None))
    assert len(entries)==8
    for a,b in zip(entries[::2],entries[1::2]):
        for k in ('goals','candidates'):assert a['packet'][k]==b['packet'][k]
        for p,q in zip(a['packet']['observations'],b['packet']['observations']):
            assert p['plan']==q['plan'] and np.allclose(p['frames'][0],q['frames'][0])
    hashes={}
    for k,data in [('public',entries),('private',truth)]:
        path=ROOT/(id+'-'+k+'.json')
        path.write_text(json.dumps(data,allow_nan=False,separators=(',',':')))
        hashes[k]=filehash(path)
    return hashes

def main():
    lock=verify()
    panel=json.loads((ROOT/'mesh-panel.json').read_bytes())
    for e in panel:
        e.pop('starts',None)
        e['engine']='rapier'
        if 'excluded' in e:continue
        id=e['id']
        e['mesh']=filehash(ROOT/(id+'-mesh.json'))
        e.update(save(id,'rapier',shape_scene(id),json.loads((ROOT/(id+'-rows.json')).read_bytes())))
        print(id,e['triangles'],flush=True)
    for src in json.loads(SOURCE.read_bytes()):
        if not src['file'].endswith('.xml'):continue
        id=src['id']
        m,dt=imported(id)
        entry=dict(engine='mujoco',id=id,sourceDt=dt,nu=m.nu,nv=m.nv)
        panel.append(entry)
        if not np.array_equal(m.geom_bodyid[m.geom_bodyid!=0],np.flatnonzero(m.body_weldid!=0)):
            entry['excluded']='Adapter requires one observable geometry per moving link'
            continue
        assert 1<=m.nu<=3 and np.allclose(m.actuator_ctrlrange[:,0],-m.actuator_ctrlrange[:,1])
        link=2 if id.endswith('-reacher') else m.nbody-1
        entry['payloadLink']=link
        entry.update(save(id,'mujoco',motor_scene(m),motor_rows(m,id,link)))
        print(id,'ok',flush=True)
    manifest=dict(version=lock['split'],sources=filehash(SOURCE),freeze=filehash(LOCK),panel=panel)
    path=EVIDENCE/'external-panel.json'
    if path.exists():assert manifest==json.loads(path.read_bytes())
    else:path.write_text(json.dumps(manifest,indent=2)+'\n')

if __name__=='__main__':main()
