"""Development-only paired test, NumPy actor math + raw MuJoCo. No app imports."""
from pathlib import Path
import hashlib,json
import numpy as np, mujoco as mj
from copy import copy
here=Path(__file__).resolve().parent
folder=here.parents[2]/"sandbox"/"examples"/"half_cheetah_sac"
spec=json.loads((folder/"policy_spec.json").read_text())
for part in ['xml','weights']:
    assert hashlib.sha256((folder/spec[part+'_file']).read_bytes()).hexdigest()==spec[part+'_sha256']
template=mj.MjModel.from_xml_path(str(folder/spec['xml_file']))
weights=np.load(folder/spec['weights_file'])
W=[weights['w%d'%k].astype('float64') for k in range(3)]
B=[weights['b%d'%k].astype('float64') for k in range(3)]
def act(q,v):
    x=np.r_[q[1:],v]
    for i in range(2): x=np.maximum(0,W[i]@x+B[i])
    return np.tanh(W[2]@x+B[2])
def model(scale):
    m=copy(template)
    m.body_mass[1]*=scale
    m.body_inertia[1]*=scale
    mj.mj_setConst(m,mj.MjData(m))
    return m


switches=[0,1,7,8,9,10,12,15,20,25,50]
results={}
for fac in [1,2,4]:
    base=copy(template)
    heavy=model(1.5)
    base.opt.timestep/=fac
    heavy.opt.timestep/=fac
    def run_one(m,seed,switch=0,log=None):
        d=mj.MjData(m)
        rng=np.random.default_rng(seed)
        d.qpos[:]+=rng.uniform(-.1,.1,m.nq)
        d.qvel[:]+=.1*rng.standard_normal(m.nv)
        mj.mj_forward(m,d)
        start=d.xpos[1,0]
        cmds=[]
        for i in range(50):
            u=log[i] if i<switch else act(d.qpos,d.qvel)
            d.ctrl[:]=u
            cmds.append(u.copy())
            mj.mj_step(m,d,nstep=5*fac)
        mj.mj_forward(m,d)
        assert not d.warning.number.any()
        return float(d.xpos[1,0]-start),cmds
    data=[]
    baseline=[]
    for seed in range(32):
        nominal,ctrl=run_one(base,seed)
        baseline.append(nominal)
        row=[run_one(heavy,seed,i,ctrl)[0] for i in switches]
        assert row[0]==row[1]
        data.append(row)
    success=np.array(data)>=8
    results[fac*100]=dict(nominal_solved=int(sum(v>=8 for v in baseline)),handover_ms=[i*50 for i in switches],solved=success.sum(0).tolist(),nominal=baseline,displacement_by_seed_m=data)
    print(fac*100,results[fac*100]['nominal_solved'],results[fac*100]['solved'])

# Check the recorded verdicts without overwriting the archived measurements.
archived = json.loads((here / 'rates.json').read_text())
for hz, item in results.items():
    ref = archived[str(hz)]
    assert item['handover_ms'] == ref['handover_ms']
    assert item['nominal_solved'] == ref['nominal_solved']
    np.testing.assert_array_equal(
        np.asarray(item['displacement_by_seed_m']) >= 8,
        np.asarray(ref['displacement_by_seed_m']) >= 8,
        err_msg=f'Goal mismatch at {hz} Hz',
    )
print('All paired handover verdicts reproduced.')
