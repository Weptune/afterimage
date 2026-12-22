"""Development only. Native rollouts with nominal, analytic or frozen dynamics.
The predictor never opens private outcomes. Uses two demonstrations per episode.
"""
import gzip
import json
import sys
from time import perf_counter
import subprocess
import numpy as np
import torch
from protocol import HERE, ROOT, OUT, jobs, digest
from build import lines, encode, put, filehash
from motors import nominal, reset, run, mj, observe_demo
from motor_adapter import scaled
from motor_estimators import load_models
from v2_adapter import moving_bodies,encode as motor_graph
from afterimage_wm.gen2.model import ballistic_prior,Program
from afterimage_wm.gen2.scene import encode_world,impulses
from afterimage_wm.gen2_live.service import load,graph,REPORT,digest as weights

CACHE=OUT/'baseline-development'
PUBLIC=OUT/'public'/'development'
METHODS=('nominal','analytic','frozen')
SEED=1759

def positions(traces):
    return np.array([t['frames'] for t in traces],float)[..., :3]

def error(expected,traces):
    return float(np.linalg.norm(positions(traces)[:,1:]-expected[:,1:],axis=-1).mean())

def actor_world(world,packet):
    # Dynamic states were stripped from the public static scene. Restore the
    # native reset from frame zero only, including the spinner's orientation.
    shapes=[]
    state=iter(packet['observations'][0]['frames'][0])
    for b in world['bodies']:
        if b['dynamic']:
            s=next(state)
            q=np.array(s[3:7])
            # Development scenes initialize moving shapes at identity or an
            # X-axis rotation. Fail explicitly if a new reset needs more axes.
            assert np.allclose(q[1:3],0)
            angles=[float(np.degrees(2*np.arctan2(q[0],q[3]))),0,0]
            b=dict(b,pos=s[:3],rot=angles,vel=s[7:10],spin=s[10:13])
        shapes.append(b)
    return dict(world,bodies=shapes)

class Rapier:
    def __init__(self):
        self.net=load()
        self.proc=subprocess.Popen(
            ['node','baseline_solver.mjs'],cwd=HERE,text=True,stdin=subprocess.PIPE,stdout=subprocess.PIPE)
        self.models={'backbone':self.net}

    def close(self):
        self.proc.stdin.close()
        assert self.proc.wait(timeout=15)==0

    def roll(self,plans,correction=None,world=None):
        q=dict(plans=plans,seconds=self.seconds,world=world,correction=correction)
        self.proc.stdin.write(json.dumps(q,allow_nan=False,separators=(',',':'))+'\n')
        self.proc.stdin.flush()
        return json.loads(self.proc.stdout.readline())

    def prepare(self,world,p):
        self.seconds=p['seconds']
        self.world=actor_world(world,p)
        self.obs=positions(p['observations'])
        self.plans=[d['plan'] for d in p['observations']]
        self.ref=self.roll(self.plans,world=self.world)
        np.testing.assert_allclose(positions(self.ref)[:,0],self.obs[:,0],atol=1e-6)
        self.s=encode_world(self.world,'cuda')
        commands=[[dict(tick=t,impulse=v) for t,*v in plan] for plan in self.plans]
        self.u=impulses(commands,self.s,18)
        self.x=torch.tensor(self.obs[:,1:19],device='cuda',dtype=torch.float32)
        self.y=torch.tensor(positions(self.ref)[:,1:19],device='cuda',dtype=torch.float32)
        self.prepared=None

    def estimate(self,method,i):
        s=self.s
        if method=='analytic':
            ratio,acc=ballistic_prior(s,self.x[i]-self.y[i],self.u[i],1/12)
            props=s.properties.clone()
            props[:,0]/=ratio
            bias=torch.cat([acc,torch.zeros_like(acc)],-1)
            n=len(props)
            return Program(s.gravity,props,bias,bias.new_zeros(n,16,14),bias.new_zeros(n,6,16),None).export()
        assert method=='frozen'
        if self.prepared is None:self.prepared=self.net.prepare(s)
        return self.net.condition(s,self.prepared,self.x[i],self.y[i],self.u[i],prior=True).export()

class Motor:
    def __init__(self,local=True):
        self.local=local
        self.net=load_models()['residual',SEED]
        self.models={'backbone':self.net.backbone,'residual':self.net.encoder}
        self.resets={}
        # Seeded nominal MJCFs and joint resets are supplied to all three
        # approaches. Neither payload settings nor engine outcomes enter here.
        for j in jobs('development'):
            if j['engine']!='mujoco':continue
            for start,spec in enumerate(j['starts']):
                for cell,(act,) in spec.items():
                    m=nominal(j,act)
                    q,v=reset(m,j['source']+'/'+str(start))
                    for side in [0,1]:
                        self.resets[digest([digest(j['source']+'/scene'),start,cell,side])]=(m,q,v)
    def close(self):pass

    def roll(self,plans,correction=None):
        m=self.base if correction is None else scaled(self.base,self.ids,correction)
        d=mj.MjData(m)
        return [run(m,d,self.q,self.v,plan,self.seconds,False) for plan in plans]

    def prepare(self,world,p):
        self.base,self.q,self.v=world
        m=self.base
        self.seconds=p['seconds']
        self.plans=[d['plan'] for d in p['observations']]
        self.obs=positions(p['observations'])
        self.ids=moving_bodies(m)
        assert np.array_equal(m.geom_bodyid[m.geom_bodyid!=0],self.ids)
        d=mj.MjData(m)
        d.qpos[:]=self.q
        d.qvel[:]=self.v
        mj.mj_forward(m,d)
        np.testing.assert_allclose(d.geom_xpos[m.geom_bodyid!=0],d.xipos[self.ids],atol=1e-7)
        assert np.allclose(m.actuator_ctrlrange,[x['limit'] for x in p['drives']])
        self.ref=self.roll(self.plans)
        np.testing.assert_allclose(positions(self.ref)[:,0],self.obs[:,0],atol=1e-7)
        self.evidence={}
        self.prepared=None

    def probe_args(self,i):
        return (self.base,self.q,self.v,self.plans[i],self.obs[i],positions(self.ref)[i],self.local)

    def estimate(self,method,i):
        m=self.base
        if i not in self.evidence:
            self.evidence[i]=observe_demo(*self.probe_args(i))
        e=self.evidence[i]
        if method=='analytic':return np.r_[e.prior[:,0],e.prior[0,1:]]
        assert method=='frozen'
        if self.prepared is None:
            d=mj.MjData(m)
            d.qpos[:]=self.q
            d.qvel[:]=self.v
            mj.mj_forward(m,d)
            scene=graph(motor_graph(m,d,self.ids))
            self.prepared=(scene,self.net.backbone.prepare(scene))
        guess=self.net.encoder(*self.prepared,e.tensors(),use_prior=True)
        return torch.cat([guess.log_mass,guess.log_gravity[None],guess.log_friction[None]]).cpu().numpy().astype(float)

def calibrate(engine,world,row,held_out=None,workers=None):
    """Choose programs from both demos and retain the winning replay for diagnostics."""
    packet=row['packet']
    x=encode(world,packet)
    assert x['actions'].shape==(12,3,5)
    t=perf_counter()
    engine.prepare(engine.resets[row['id']] if isinstance(engine,Motor) else world,packet)
    programs={'nominal':None}
    replays={'nominal':engine.ref}
    if held_out is not None:held_out['nominal']=engine.ref
    losses={'nominal':error(engine.obs,engine.ref)}
    if workers and isinstance(engine,Motor):
        probes=[workers.pool.submit(observe_demo,*engine.probe_args(i)) for i in range(2)]
        engine.evidence={i:probe.result() for i,probe in enumerate(probes)}
    pending={}
    for method in METHODS[1:]:
        pending[method]=[]
        for i in range(2):
            correction=engine.estimate(method,i)
            task=workers.submit_demo(correction) if workers else engine.roll(engine.plans,correction)
            pending[method].append((correction,task))
    for method,tasks in pending.items():
        proposals=[]
        for correction,task in tasks:
            replay=task.result() if workers else task
            proposals.append((error(engine.obs,replay),correction,replay))
        if held_out is not None:
            # For each clip, replay the calibration inferred exclusively from the other clip.
            held_out[method]=[proposals[1-i][2][i] for i in range(2)]
        losses[method],programs[method],replays[method]=min(proposals,key=lambda a:a[0])
    # Commit to program choice before evaluating any candidate.
    assert np.isfinite(list(losses.values())).all()
    return programs,losses,replays,perf_counter()-t

def trial(engine,world,row):
    packet=row['packet']
    programs,losses,_,calibration=calibrate(engine,world,row)
    trials={}
    for method in METHODS:
        start=perf_counter()
        paths=engine.roll(packet['candidates'],programs[method])
        ms=(perf_counter()-start)*1000
        arr=positions(paths)
        assert np.isfinite(arr).all() and arr.shape==(12,1+int(packet['seconds']*12),engine.obs.shape[2],3)
        np.testing.assert_allclose(arr[:,0],np.broadcast_to(engine.obs[0,0],arr[:,0].shape),atol=1e-6)
        trials[method]=dict(paths=paths,ms=ms)
    return dict(id=row['id'],calibrationMs=1000*calibration,losses=losses,trials=trials)

@torch.inference_mode()
def main(name,smoke=False):
    assert name in ('rapier','mujoco','shared')
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    root=CACHE/name
    root.mkdir(exist_ok=True,parents=True)
    obj=Rapier() if name=='rapier' else Motor(local=name!='shared')
    before={k:weights(net.state_dict()) for k,net in obj.models.items()}
    assert before['backbone']==REPORT['weights']
    assert all(not net.training and not any(p.requires_grad for p in net.parameters()) for net in obj.models.values())
    start=perf_counter()
    hashes={}
    try:
        for j in jobs('development'):
            if j['engine']!=('mujoco' if name=='shared' else name):continue
            key=digest(j['source']+'/scene')
            source=PUBLIC/(key+'.gz')
            dest=root/source.name
            inputs=lines(source)
            world=next(inputs)
            if smoke:
                item=trial(obj,world,next(inputs))
                recorded=next(lines(dest))
                assert recorded['id']==item['id'] and recorded['losses']==item['losses']
                for method in METHODS:
                    assert recorded['trials'][method]['paths']==item['trials'][method]['paths']
                print('Exact replay',j['family'],j['index'],flush=True)
                continue
            if '--resume' not in sys.argv or not dest.exists():
                tmp=dest.with_suffix('.tmp')
                with gzip.GzipFile(tmp,'wb',compresslevel=1,mtime=0) as f:
                    for row in inputs:put(f,trial(obj,world,row))
                tmp.replace(dest)
            hashes[key]=[filehash(source),filehash(dest)]
            print(j['family'],len(hashes),round(perf_counter()-start,1),flush=True)
    finally:obj.close()
    assert before=={k:weights(net.state_dict()) for k,net in obj.models.items()}
    if smoke:
        assert before==json.loads((root/'runs.json').read_bytes())['weights']
    else:
        result=dict(weights=before,device=torch.cuda.get_device_name(),files=hashes,seconds=perf_counter()-start)
        (root/'runs.json').write_text(json.dumps(result,indent=2))

if __name__=='__main__':main(sys.argv[1],'--smoke' in sys.argv)
