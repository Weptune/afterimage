"""End-to-end prompt/search checks on pinned external MJCFs, plus a separate oracle."""
import hashlib
import json
import math
import subprocess

from fetch_scenarios import CACHE, DOC, ROOT, MODELS
from model import describe
from verify import package
from worker import Session, mj, np

# Explicit oracle measurements below never read compiler predicates or Search.
def moved(name,axis):
    return lambda d,start: d.body(name).xpos[axis]-start.body(name).xpos[axis]


def joint(name):
    return lambda d,_: d.joint(name).qpos[0]


def contact(d,_):
    pair={d.model.body('distal').id,d.model.body('spinner').id}
    return float(any(c.dist<=0 and set(d.model.geom_bodyid[c.geom])==pair for c in d.contact))


CASES=[
    ('cartpole','Move the cart at least 25 cm forward',60,moved('cart',0),lambda x:x>=.25),
    ('cartpole','Set slider to 20 cm',100,joint('slider'),lambda x:abs(x-.20)<=.01),
    ('pendulum','Turn hinge to 45 degrees',50,joint('hinge'),lambda x:abs(x-math.pi/4)<=math.pi/36),
    ('finger','Finish sensor proximal above 0.1',70,lambda d,_:d.sensor('proximal').data[0],lambda x:x>.1),
    ('finger','Distal touches spinner',100,contact,bool),
    ('reacher','Bring finger within 8 cm of geom target',60,
     lambda d,_:np.linalg.norm(d.body('finger').xpos-d.geom('target').xpos),lambda x:x<=.08),
    ('reacher','Set wrist to -60 degrees',60,joint('wrist'),lambda x:abs(x+math.pi/3)<=math.pi/36),
    ('ball_in_cup','Raise the cup at least 10 cm',250,moved('cup',2),lambda x:x>=.1),
    ('ball_in_cup','Place ball within 5 cm of site target',250,
     lambda d,_:np.linalg.norm(d.body('ball').xpos-d.site('target').xpos),lambda x:x<=.05),
    ('walker','Move torso at least 10 cm forward',200,moved('torso',0),lambda x:x>=.1),
    ('cheetah','Move torso at least 20 cm forward',80,moved('torso',0),lambda x:x>=.2),
    ('hopper','Raise torso at least 5 cm',100,moved('torso',2),lambda x:x>=.05)
]
PRECISION=[
    ('cartpole','Move the cart 25 cm forward',60,moved('cart',0),lambda x:abs(x-.25)<=.01),
    ('ball_in_cup','Raise the cup 10 cm',250,moved('cup',2),lambda x:abs(x-.1)<=.01),
    ('walker','Move torso 10 cm forward',200,moved('torso',0),lambda x:abs(x-.1)<=.01),
    ('cheetah','Move torso 20 cm forward',80,moved('torso',0),lambda x:abs(x-.2)<=.01),
    ('hopper','Raise torso 5 cm',100,moved('torso',2),lambda x:abs(x-.05)<=.005)
]

def compile_prompt(session,prompt):
    script="""import {compileScenario} from './src/scenario.js'
import {readFileSync} from 'node:fs'
const {model,input}=JSON.parse(readFileSync(0,'utf8'))
console.log(JSON.stringify(compileScenario(input,{model,engine:'mujoco'})))"""
    model=describe(session.m)
    model.pop('meshes')
    return json.loads(subprocess.run(['node','--input-type=module','-e',script],cwd=ROOT/'sandbox',
                      input=json.dumps(dict(model=model,input=prompt)),stdout=subprocess.PIPE,
                      text=True,encoding='utf-8',check=True).stdout)


def search(session,prompt,steps,budget=96,start=0,mode='direct'):
    compiled=compile_prompt(session,prompt)
    q=dict(op='plan',rules=compiled['goal']['rules'],start=start,steps=steps,budget=budget,
           stages=3,mode=mode,kp=42,kd=9)
    result=session.dispatch(q)
    while not result['done']:
        result=session.dispatch(dict(op='more'))
    return result


def external(name,prompt,steps,metric,check):
    p=CACHE/(name+'.xml')
    s=Session(package(p,sorted((CACHE/'common').glob('*.xml'))))
    r=search(s,prompt,steps)
    data=dict(world=name,prompt=prompt,seconds=steps*s.m.opt.timestep,steps=steps,
              hold=r['baseline']['ok'],found=r['found'],trials=r['tried'],unstable=r['unstable'],
              searchMs=r['ms'],best=r['best']['rows'][0]['value'])
    m=mj.MjModel.from_xml_path(str(p))
    start=mj.MjData(m)
    mj.mj_forward(m,start)
    def replay(ctrl):
        d=mj.MjData(m)
        hit=contact(start,None) if metric is contact else 0
        view=mj.MjData(m)
        for u in ctrl:
            d.ctrl[:]=u
            mj.mj_step(m,d)
            if metric is contact:
                mj.mj_copyData(view,m,d)
                mj.mj_forward(m,view)
                hit=max(hit,contact(view,None))
        mj.mj_forward(m,d)
        return d,hit if metric is contact else float(metric(d,start))
    _,base=replay([start.ctrl]*steps)
    assert bool(check(base))==data['hold']
    data['holdMeasurement']=base
    if r['found']:
        out=s.dispatch(dict(op='accept',stride=7))
        assert out['verification']['ok'] and out['verification']['goal']['ok']
        recipe=out['recipe']
        assert recipe['mode']=='direct'
        changes={row['tick']:row['values'] for row in recipe['schedule']}
        seq=[]
        u=recipe['values']
        for i in range(steps):
            u=changes.get(i,u)
            seq.append(u)
        np.testing.assert_allclose(seq,s.controls,atol=1e-12,rtol=0)
        d,x=replay(seq)
        assert check(x),(name,prompt,x)
        final=out['frames'][-1]
        err=max(float(np.max(np.abs(vec-final[k]),initial=0.))
                for k,vec in [('qpos',d.qpos),('qvel',d.qvel),('act',d.act)])
        assert err<=1e-9
        data.update(measurement=x,maxStateError=err,actions=recipe)
    else:
        assert not s.controls and len(s.frames)==1
    print(name,prompt,r['found'],r['tried'],data['best'],data['hold'],flush=True)
    return data


def guardrails():
    s=Session(package(ROOT/'sandbox/examples/Sorter.xml'))
    s.reset(0)
    ordered='Tool touches orange parcel then orange parcel touches gold parcel'
    r=search(s,ordered,1200,budget=2,mode='pd')
    assert r['found'] and not r['baseline']['ok']
    winner=s.search.winner
    s.search.winner=s.search.hold
    try:
        s.dispatch(dict(op='accept',stride=1200))
    except ValueError as e:
        assert 'failed native replay' in str(e)
    else:
        raise AssertionError('Accepted a substituted plan')
    assert len(s.frames)==1 and not s.controls
    # Deliberately store only the two endpoints. Both contacts happen in between.
    s.run(0,1200,winner,1200)
    def check(prompt):
        rules=compile_prompt(s,prompt)['goal']['rules']
        return s.dispatch(dict(op='check',start=0,rules=rules))['goal']
    events=check(ordered)
    assert events['ok'] and 0<events['rows'][0]['tick']<events['rows'][1]['tick']<1200
    assert not check('Avoid orange parcel')['ok']
    assert not check('Touch orange parcel by 0.3 seconds')['ok']
    assert check('Touch orange parcel within 1 second and keep blue parcel still')['ok']
    assert not check('Orange parcel touches gold parcel then tool touches orange parcel')['ok']
    assert check('Knock over orange parcel without touching blue parcel')['ok']
    prior=s.dispatch(dict(op='trace'))
    r=search(s,'Move #5 100 m',1,budget=16)
    assert not r['found'] and s.dispatch(dict(op='trace'))==prior
    print('Rejected substituted plan, checked between-frame events, deadlines and preserved prior controls.')


if __name__=='__main__':
    guardrails()
    for f,digest in json.loads((DOC/'sources.json').read_bytes())['files'].items():
        assert hashlib.sha256((CACHE/f).read_bytes()).hexdigest()==digest
    assert set(MODELS)=={c[0] for c in CASES}
    results=[external(*case) for case in CASES]
    precision=[external(*case) for case in PRECISION]
    assert any(r['found'] and not r['hold'] for r in results)
    report=dict(mujoco=mj.__version__,budgetIncludingHold=96,stages=3,seed=3181,
                successes=sum(r['found'] for r in results),cases=results,precisionFollowup=precision)
    (DOC/'results.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')

