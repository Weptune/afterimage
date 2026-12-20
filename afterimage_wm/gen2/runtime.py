"""Single-process inference API. One persistent Rapier worker, single scene cache."""
import json
from dataclasses import replace
from pathlib import Path
import subprocess

import torch

from .model import WorldModelV2
from .scene import encode_world, impulses

ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT/'docs/evidence/afterimage-gen2'
DATA = ROOT/'sandbox/test-output/diverse-v1'
OUTPUT = ROOT/'sandbox/test-output/gen2'


class Solver:
    def __init__(self):
        self.pipe = subprocess.Popen(['node','sandbox/pilot/gen2/solver.mjs'],cwd=ROOT,
                                     stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,encoding='utf8')

    def call(self,**params):
        self.pipe.stdin.write(json.dumps(params,separators=(',',':'),allow_nan=False)+'\n')
        self.pipe.stdin.flush()
        line = self.pipe.stdout.readline()
        if not line:
            raise RuntimeError('Solver exited')
        result = json.loads(line)
        if 'error' in result:
            raise ValueError(result['error'])
        return result

    def close(self):
        if self.pipe.stdin and not self.pipe.stdin.closed:
            self.pipe.stdin.close()
        self.pipe.wait(timeout=10)


class Runtime:
    def __init__(self,device='cuda',probe=False):
        self.device = torch.device(device)
        self.net = WorldModelV2(probe=probe).eval().to(device)
        self.solver = Solver()
        self.world = None
        self.nominal = {}
        self.choice = None

    def __enter__(self):
        return self

    def __exit__(self,*exc):
        self.solver.close()

    def install(self,world):
        self.world = None
        self.nominal.clear()
        self.s = encode_world(world,self.device)
        self.prepared = self.net.prepare(self.s)
        self.solver.call(world=world)
        self.world = world

    def observe(self,cal,fps=12):
        if self.world is None:
            raise ValueError('Install a scene first')
        clip = cal['trajectory']
        key = (fps,len(clip),json.dumps(cal['plan'],sort_keys=True))
        if key not in self.nominal:
            path = self.solver.call(actions=[cal['plan']],frames=len(clip),fps=fps)['paths'][0]
            self.nominal[key] = self.s.start.new_tensor(path)
        observed = self.s.start.new_tensor(clip)
        if not observed.isfinite().all():
            raise ValueError('Nonfinite clip')
        return observed,self.nominal[key],impulses([cal['plan']],self.s,len(clip),fps)[0]

    def select(self,prog,cal,args,fps):
        """Rank small dynamics programs on the observed shot only.

        The velocity hypothesis expresses a linear response near zero with
        the same nonlinear basis available to the future neural decoder.
        """
        obs,ref,u = args
        def loss(p):
            return float(torch.linalg.vector_norm(p-obs,dim=-1).mean())
        choices = [(loss(ref),'nominal',None)]
        def assess(name,candidate):
            path = self.solver.call(program=candidate.export(),actions=[cal['plan']],
                                    fps=fps,frames=len(obs))['paths'][0]
            choices.append((loss(obs.new_tensor(path)),name,candidate))
        assess('program',prog)
        base = replace(prog,properties=self.s.properties,gravity=self.s.gravity,
                       right=torch.zeros_like(prog.right),bias=torch.zeros_like(prog.bias))
        # Probe the first driven body at the same material values used in the
        # explicit comparison. Never use a hidden material-track hint.
        actor = int(u.square().sum((0,2)).argmax())
        for key,idx,values in [('friction',1,(.07,.92)),('bounce',2,(.05,.95))]:
            for value in values:
                properties = base.properties.clone()
                properties[actor,idx] = value
                assess(key,replace(base,properties=properties))
        velocity = (obs[0]-self.s.start)*fps
        gain = ((velocity*prog.bias[:,:3]).sum(-1)/velocity.square().sum(-1).clamp_min(.25)).clamp(-3,3)
        left,right = torch.zeros_like(prog.left),torch.zeros_like(prog.right)
        for k in range(3):
            left[:,k,7+k] = .25
            right[:,k,k] = 24*gain
        assess('velocity',replace(base,left=left,right=right))
        _,self.choice,chosen = min(choices,key=lambda c:c[0])
        return chosen

    @torch.inference_mode()
    def forecast(self,q,prior=True,hz=120,select=False):
        if self.world is not q['world']:
            self.install(q['world'])
        prog = None
        self.choice = 'blind'
        if 'calibration' in q:
            args = self.observe(q['calibration'],q['fps'])
            prog = self.net.condition(self.s,self.prepared,*args,fps=q['fps'],prior=prior)
            self.choice = 'program'
            if select:
                prog = self.select(prog,q['calibration'],args,q['fps'])
            prog = prog.export() if prog is not None else None
        return self.solver.call(actions=q['actions'],program=prog,fps=q['fps'],frames=q['frames'],hz=hz)['paths']


def public(split,base=DATA):
    directory = base/split
    worlds = json.loads((directory/'worlds.json').read_bytes())
    requests = [json.loads(v) for v in (directory/'inputs.jsonl').read_text().splitlines()]
    for row in sorted(requests,key=lambda r:r['world']):
        row['world'] = worlds[row['world']]
        yield row.pop('id'),row
