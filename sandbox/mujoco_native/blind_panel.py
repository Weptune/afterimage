"""Scenario search transfer panel. Only the evaluation harness imports the hidden worlds."""
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
import json

from verify import GYM, package
from model import np, mj
from worker import Session
from test_scenarios import compile_prompt
from v2_adapter import moving_bodies

OUT=Path(__file__).resolve().parents[2]/'docs/evidence/afterimage-incomplete-physics'
SEEDS=[3181,8117,17431]
BUDGET=49
STAGES=3
ARMS=['nominal','linear','physics','v2','v2_null','informed']
# Native ticks, public prompts. Joint and body names come from the published XML.
TASKS={
    'inverted_pendulum':[(25,'Set slider to 18 cm'),(27,'Turn hinge to -30 degrees')],
    'inverted_double_pendulum':[(40,'Move cart 25 cm forward'),(50,'Turn hinge2 to 30 degrees')],
    'reacher':[(50,'Turn joint1 to -55 degrees'),(70,'Bring fingertip within 6 cm of target')],
    'pusher_v5':[(65,'Turn r_shoulder_pan_joint to 20 degrees'),(85,'Move tips_arm at least 8 cm left')],
    'swimmer':[(60,'Turn motor1_rot to 35 degrees'),(80,'Move torso at least 3 cm forward')],
    'half_cheetah':[(55,'Turn bthigh to 30 degrees'),(70,'Move torso 20 cm forward')],
    'ant':[(40,'Turn hip_1 to 20 degrees'),(55,'Move torso at least 8 cm forward and keep torso above 25 cm')],
    'hopper':[(175,'Turn foot_joint to 25 degrees'),(225,'Move torso 8 cm forward')],
    'walker2d_v5':[(175,'Turn thigh_joint to -30 degrees'),(225,'Move torso at least 8 cm forward and keep torso above 80 cm')],
    'humanoid':[(110,'Turn right_knee to -30 degrees'),(155,'Move torso 5 cm forward')]
}
SHIFTS=['mass','payload','mixed']


def path(name):
    return GYM/(name+'.xml')


def source(name):
    return Session(package(path(name)))


def hidden(m,index,shift):
    """Change the private simulator only. No planner receives the draw or its family."""
    ids=moving_bodies(m)
    rng=np.random.default_rng(80579+index)
    sign=1 if index%2 else -1
    scale=np.ones(len(ids))
    gravity=friction=1.
    if shift=='mass':
        scale[:]=np.exp(sign*rng.uniform(.32,.48))
    elif shift=='payload':
        # A single extra load on a substantial moving link.
        candidates=np.argsort(-m.body_mass[ids])[:min(3,len(ids))]
        scale[candidates[index%len(candidates)]]=rng.uniform(1.7,2.4)
    else:
        assert shift=='mixed'
        scale=np.exp(rng.uniform(-.44,.44,len(ids)))
        gravity=np.exp(-sign*rng.uniform(.27,.48))
        friction=np.exp(sign*rng.uniform(.43,.78))
    m.body_mass[ids]*=scale
    m.body_inertia[ids]*=scale[:,None]
    m.opt.gravity[2]*=gravity
    m.geom_friction[:,0]*=friction
    mj.mj_setConst(m,mj.MjData(m))
    return dict(ids=ids.tolist(),mass=scale.tolist(),gravity=gravity,friction=friction)


def excitation(m,index,probe=0):
    """One non-query, six-part motor command. Same inputs across all variants of a file."""
    rng=np.random.default_rng(7601+index+100*probe)
    assert m.actuator_ctrllimited.all()
    lo,hi=m.actuator_ctrlrange.T
    commands=rng.uniform(-.32,.32,(6,m.nu))*(hi-lo)/2+(lo+hi)/2
    ticks=np.rint(np.arange(1,19)*1.5/(18*m.opt.timestep)).astype(int)
    assert ticks[0]>0 and np.all(np.diff(ticks)>0)
    return ticks,np.repeat(commands,3,axis=0)


def manifest():
    OUT.mkdir(parents=True,exist_ok=True)
    rows={}
    for i,(name,tasks) in enumerate(TASKS.items()):
        s=source(name)
        rows[name]=dict(sha256=sha256(path(name).read_bytes()).hexdigest(),dt=s.m.opt.timestep,
            actions=s.m.nu,tasks=[dict(steps=t,prompt=p,rules=compile_prompt(s,p)['goal']['rules']) for t,p in tasks])
    data=dict(gymnasium=version('gymnasium'),mujoco=mj.__version__,worlds=rows,arms=ARMS,seeds=SEEDS,
              shifts=SHIFTS,budget=BUDGET,stages=STAGES)
    file=OUT/'protocol.json'
    if file.exists():
        assert data==json.loads(file.read_bytes()),'Changed panel, solver, compiler or source files'
    else:
        file.write_text(json.dumps(data,indent=2)+'\n')
    return rows


if __name__=='__main__':
    for name,info in manifest().items():
        print(name,[(t['prompt'],t['rules']) for t in info['tasks']])

