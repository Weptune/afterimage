"""Native paired launch simulator and strictly inference-only proposal runner."""
from pathlib import Path
import json
import sys
import traceback

import mujoco as mj
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from afterimage_wm.gen2.planning import ProposalEngine, propose_packet, score_launches
from afterimage_wm.gen2_live.checkpoint import digest

OUT = ROOT/'docs/evidence/afterimage-cross-engine'
CACHE = ROOT/'sandbox/test-output/transfer'
ARMS = ('mujoco', 'rapier', 'mixed')
SEEDS = (12071, 22147, 33113)


def vector(v):
    assert len(v)==3 and all(np.isfinite(v))
    return ' '.join(str(float(x)) for x in v)


class Launch:
    """Same Y-up reset, stage ticks and control as the Rapier launcher."""
    def __init__(self, s):
        self.s = s
        boxes = ''.join(f'<geom type="box" pos="{vector(b["pos"])}" '
                        f'size="{vector(np.array(b["size"])/2)}"/>' for b in s['boxes'])
        balls = ''.join(f'<body pos="{vector(s[k])}"><freejoint/>'
                        '<geom type="sphere" size=".17" mass="1"/></body>' for k in ('start','target'))
        # Restitution is not a direct MuJoCo material parameter. Convert a
        # nominal coefficient to an approximate second-order damping ratio.
        loss = -np.log(s['bounce'])
        ratio = loss/np.hypot(loss,np.pi)
        self.m = mj.MjModel.from_xml_string(f"""<mujoco>
        <option gravity="0 {-s['gravity']} 0" timestep="{1/120}"/>
        <default><geom friction="{s['friction']} .005 .0001" solref=".018 {ratio}"/></default>
        <worldbody>{boxes}{balls}</worldbody></mujoco>""")
        self.d = mj.MjData(self.m)
        self.goal = np.asarray(s['target'])
        self.path = np.empty((31,3))
        self.target_path = np.empty((31,3))
        self.touch = len(s['boxes'])

    def run(self, v):
        m, d = self.m, self.d
        mj.mj_resetData(m,d)
        d.qvel[:3], d.qvel[6:9] = v, self.s['velocity']
        self.path[0] = d.qpos[:3]
        self.target_path[0] = d.qpos[7:10]
        tick = None
        for i in range(1,121):
            mj.mj_step(m,d)
            # Static geoms come first. Only contact between the two balls counts.
            if tick is None and d.ncon:
                for pair in d.contact.geom:
                    if min(pair) >= self.touch and pair[0]!=pair[1]:
                        tick = i
                        break
            if i%4==0:
                self.path[i//4] = d.qpos[:3]
                self.target_path[i//4] = d.qpos[7:10]
        assert not d.warning.number.any() and np.isfinite(self.path).all()
        return dict(path=self.path.ravel().tolist(),target=d.qpos[7:10].tolist(),tick=tick,
                    closest=float(np.linalg.norm(self.path-self.target_path,axis=1).min()))


def load_arm(source, seed, device):
    """Bind each checkpoint to its source data before opening the holdout."""
    assert source in ARMS and seed in SEEDS
    folder = ROOT/'artifacts/cross-engine'
    name = f'{source}-{seed}'
    meta = json.loads((folder/(name+'.json')).read_bytes())
    from dataset import provenance
    assert meta['lineage'] == provenance(source,seed)
    engine = ProposalEngine(device=device)
    state = torch.load(folder/(name+'.pt'), map_location='cpu',weights_only=True)
    engine.net.load_state_dict(state, strict=True)
    assert digest(engine.net.state_dict()) == meta['weights']
    assert all(torch.isfinite(t).all() for t in state.values())
    return engine


def load_miss(models, device):
    report = json.loads((OUT/'miss-training.json').read_bytes())
    assert report['data'] == json.loads((OUT/'miss-data.json').read_bytes())
    from hashlib import sha256
    for split in ('train', 'validation'):
        assert sha256((CACHE/f'miss-{split}.json').read_bytes()).hexdigest()==report['data'][split]['sha256']
    for seed in SEEDS:
        run, = [r for r in report['runs'] if r['seed']==seed]
        parent = models[f'mixed-{seed}'].net.state_dict()
        assert digest(parent)==run['base']
        best = min(run['validation'],key=lambda v:(-v['solved'],v['checks'],v['loss'],v['epoch']))
        assert best == run['selected']
        engine = ProposalEngine(device=device)
        state = torch.load(ROOT/f'artifacts/miss-scorer/miss-{seed}.pt',map_location='cpu',weights_only=True)
        assert digest(state)==best['weights']!=run['base']
        for k,v in state.items():
            assert v.isfinite().all()
            if k.startswith(('transport.', 'update.')):
                assert torch.equal(v,parent[k].cpu())
        engine.net.load_state_dict(state,strict=True)
        models[f'miss-{seed}']=engine


def load_generators(models,device,diversity=False):
    from generator_model import frozen_digest
    from hashlib import sha256
    tag,model=('diversity','diversity') if diversity else ('generator','launch')
    report=json.loads((OUT/f'{tag}-training.json').read_bytes())
    assert ('crowdingWeight' in report['config'])==diversity
    assert report['data']==json.loads((OUT/'generator-data.json').read_bytes())
    assert report['data']['source']==json.loads((OUT/'miss-data.json').read_bytes())
    for split in ('train','validation'):
        assert sha256((CACHE/f'generator-{split}.json').read_bytes()).hexdigest()==report['data'][split]
    for seed in SEEDS:
        run,=[r for r in report['runs'] if r['seed']==seed]
        parent=models[f'miss-{seed}'].net
        assert digest(parent.state_dict())==run['base']
        best=min(run['checkpoints'],key=lambda c:(-c['solved'],c['checks'],c['epoch']))
        assert best==run['selected']
        state=torch.load(ROOT/f'artifacts/{model}-generator/{model}-{seed}.pt',map_location='cpu',weights_only=True)
        assert digest(state)==best['weights']!=run['base']
        engine=ProposalEngine(device=device)
        engine.net.load_state_dict(state,strict=True)
        for k,v in parent.state_dict().items():
            assert torch.isfinite(state[k]).all()
            if not k.startswith(('transport.','update.')):
                assert torch.equal(v.cpu(),state[k])
        assert frozen_digest(parent)==run['scorer']==frozen_digest(engine.net)
        models[f'{model}-{seed}']=engine


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    device='cuda' if torch.cuda.is_available() else 'cpu'
    baseline=ProposalEngine(device=device)
    initial=digest(baseline.net.state_dict())
    models={'initial':baseline}
    scene=None
    for line in sys.stdin:
        try:
            q=json.loads(line)
            op=q['op']
            if op=='open':
                scene=Launch(q['task'])
                result=True
            elif op=='batch':
                result=[scene.run(v) for v in q['velocities']]
            elif op=='propose':
                result=propose_packet(models[q['name']],q['packet'])
            elif op=='score':
                result=score_launches(models[q['name']],q['packet'])
            elif op=='loadGenerators':
                assert len(models)==13
                load_generators(models,device)
                result=True
            elif op=='loadDiversity':
                assert len(models)==16
                load_generators(models,device,True)
                result=True
            elif op=='generate':
                from generator_model import generate_packet
                result=generate_packet(models[q['name']],q['packet'])
            elif op=='loadMiss':
                assert len(models)==10
                load_miss(models,device)
                result=True
            elif op=='load':
                assert len(models)==1
                missing=[f'{arm}-{seed}.{suffix}' for seed in SEEDS for arm in ARMS
                         for suffix in ('pt','json')
                         if not (ROOT/'artifacts/cross-engine'/f'{arm}-{seed}.{suffix}').is_file()]
                if missing:
                    raise ValueError('Held-out evaluation requires all nine checkpoints and metadata. '
                                     f'Missing {len(missing)} files. No test trials run.')
                weights={initial}
                for seed in SEEDS:
                    for arm in ARMS:
                        net=load_arm(arm,seed,device)
                        key=digest(net.net.state_dict())
                        assert key not in weights
                        weights.add(key)
                        models[f'{arm}-{seed}']=net
                result=True
            elif op=='status':
                result=dict(device=torch.cuda.get_device_name() if device=='cuda' else device,
                            mujoco=mj.__version__,torch=torch.__version__,
                            weights={k:digest(v.net.state_dict()) for k,v in models.items()})
                assert result['weights']['initial']==initial
            else:
                raise ValueError(op)
            print(json.dumps(result,allow_nan=False,separators=(',',':')), flush=True)
        except Exception as e:
            traceback.print_exc(file=sys.stderr)
            print(json.dumps(dict(error=repr(e))),flush=True)


if __name__=='__main__':
    main()
