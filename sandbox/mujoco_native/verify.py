"""Integration oracle. Load original files with mj_loadXML independently of the package reader."""
import base64
import copy
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import tempfile

import mujoco as mj
import numpy as np

from worker import Session

ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT/'docs/evidence/afterimage-native-mujoco'
LIB = Path(mj.__file__).resolve().parent
GYM = LIB.parent/'gymnasium/envs/mujoco/assets'
MEASURES = ('qpos','qvel','act','ctrl','poses','sensors','force','geom_position','geom_rotation','time')


def package(p, extra=()):
    return dict(root=p.name, files=[dict(name=f.relative_to(p.parent).as_posix(),
            data=base64.b64encode(f.read_bytes()).decode()) for f in [p,*extra]])


def direct_commands(m):
    i = np.arange(m.nu)+1
    return .15*np.cos(i), -.19*np.sin(i), .11*np.cos(2*i)


def check(p, extra=(), pd=False):
    m = mj.MjModel.from_xml_path(str(p.resolve()))
    ref = mj.MjData(m)
    native = Session(package(p,extra))
    key = 0 if m.nkey and p.name in ('Sorter.xml','model.xml') else -1
    if key>=0:
        mj.mj_resetDataKeyframe(m,ref,key)
        native.reset(key)
    first,second,third = direct_commands(m)
    if pd:
        command = dict(mode='pd',values=[.72,0,0,.012],kp=42,kd=9)
        ticks = 1200
    else:
        command = dict(mode='direct',values=first.tolist(),schedule=[dict(tick=70,values=second.tolist())])
        ticks = 240
    result = native.run(0,ticks,command,1)
    assert result['verification']['ok']
    if not pd:
        # Branch from an interior tick. Earlier controls must survive the edit.
        result = native.run(100,ticks-100,dict(mode='direct',values=third.tolist()),1)
    assert result['verification']['ok']
    peak = dict.fromkeys(MEASURES,0.)
    contacts,maximum = 0,0
    def compare(key,x,y):
        error = float(np.abs(np.asarray(x)-y).max(initial=0))
        assert error<=1e-9,(p.name,key,error)
        peak[key] = max(peak[key],error)
    for k,f in enumerate(result['frames']):
        assert k==f['tick']
        if k:
            if pd:
                # The three demo hinge motors use unit gears. The slide is a position servo.
                torque = 42*(np.array([.72,0,0])-ref.qpos[:3])-9*ref.qvel[:3]
                ref.ctrl[:3] = np.clip(torque,-18,18)
                ref.ctrl[3] = .012
            else:
                u = first if k<=70 else second if k<=100 else third
                ref.ctrl[:] = u
                for i in range(m.nu):
                    if m.actuator_ctrllimited[i]:
                        ref.ctrl[i] = np.clip(u[i],*m.actuator_ctrlrange[i])
            mj.mj_step(m,ref)
        view = copy.copy(ref)
        mj.mj_forward(m,view)
        compare('time',f['time'],ref.time)
        for name in ['qpos','qvel','act','ctrl']:
            compare(name,f[name],getattr(ref,name))
        compare('poses',f['poses'],np.column_stack([view.xpos,view.xquat]))
        compare('sensors',f['sensors'],view.sensordata)
        compare('force',f['force'],view.actuator_force)
        assert f['contacts']==view.ncon
        maximum=max(maximum,view.ncon)
        contacts+=int(view.ncon>0)
        # Verify the transform composition used for drawing every rigid geom.
        if k%20==0:
            for i,b in enumerate(native.m.geom_bodyid):
                transform=np.empty(9)
                mj.mju_quat2Mat(transform,np.array(f['poses'][b][3:]))
                rot=transform.reshape(3,3)
                compare('geom_position',f['poses'][b][:3]+rot@native.m.geom_pos[i],view.geom_xpos[i])
                local=np.empty(9)
                mj.mju_quat2Mat(local,native.m.geom_quat[i])
                compare('geom_rotation',rot@local.reshape(3,3),view.geom_xmat[i].reshape(3,3))
    print(p.name,m.njnt,m.nu,contacts,max(peak.values()))
    return dict(model=p.name,sha256=sha256(p.read_bytes()).hexdigest(),ticks=ticks,dt=m.opt.timestep,
                key=key,branch=None if pd else 100,joints=m.njnt,bodies=m.nbody-1,actuators=m.nu,sensors=m.nsensor,
                controller='pd+servo' if pd else 'scheduled controls',framesWithContacts=contacts,
                peakContacts=maximum,maximumAbsoluteError=peak)


def rejected(xml):
    try:
        Session(dict(root='a.xml',files=[dict(name='a.xml',data=base64.b64encode(xml.encode()))]))
    except ValueError:
        return
    raise AssertionError('Invalid package accepted')


if __name__=='__main__':
    results=[check(ROOT/'sandbox/examples/Sorter.xml',pd=True),
             check(ROOT/'docs/evidence/afterimage-world-search/blocks.xml'),
             check(LIB/'testdata/model.xml')]
    assert (GYM/'humanoid.xml').exists()
    results.extend(check(p) for p in sorted(GYM.glob('*.xml')))
    with tempfile.TemporaryDirectory() as tmp:
        folder=Path(tmp)
        (folder/'parts').mkdir()
        (folder/'parts/body.xml').write_text('<mujocoinclude><body pos="0 0 1"><freejoint/><geom type="mesh" mesh="part"/></body></mujocoinclude>')
        (folder/'part.obj').write_text('v 0 0 0\nv .2 0 0\nv 0 .2 0\nv 0 0 .2\nf 1 3 2\nf 1 2 4\nf 1 4 3\nf 2 3 4\n')
        (folder/'assembly.xml').write_text('<mujoco><asset><mesh file="part.obj"/></asset><worldbody><geom type="plane" size="2 2 .1"/><include file="parts/body.xml"/></worldbody></mujoco>')
        results.append(check(folder/'assembly.xml',[folder/'part.obj',folder/'parts/body.xml']))
    rejected('<mujoco><include file="../outside.xml"/></mujoco>')
    rejected('<mujoco><asset><mesh file="missing.obj"/></asset></mujoco>')
    rejected('<mujoco><extension><plugin plugin="unknown"/></extension></mujoco>')
    rejected('<!DOCTYPE bad><mujoco/>')
    report=dict(mujoco=mj.__version__,gymnasium=version('gymnasium'),tolerance=1e-9,models=results,
                ticks=sum(r['ticks'] for r in results),maximum=max(max(r['maximumAbsoluteError'].values()) for r in results))
    DOC.mkdir(exist_ok=True,parents=True)
    (DOC/'parity.json').write_text(json.dumps(report,indent=2)+'\n')
    print(len(results),'files',report['ticks'],'ticks, max error',report['maximum'])
