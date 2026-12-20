"""Use only public observations to replay each system's selected dynamics."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from itertools import groupby
from pathlib import Path
from time import perf_counter
import hashlib
import json

import numpy as np
import torch

from ..gen2.runtime import Runtime, ROOT, public

DOC=ROOT/'docs/evidence/afterimage-gen2-oracle'
PREV=ROOT/'docs/evidence/afterimage-gen2-residual'
PLAN=json.loads((DOC/'plan.json').read_bytes())
BASE=ROOT/'sandbox/test-output'/PLAN['source']
RUN=ROOT/'runs/gen2-oracle-v1'
NAMES=PLAN['models']


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify():
    timing=json.loads((PREV/'timing.json').read_bytes())
    training=json.loads((PREV/'training.json').read_bytes())
    assert timing['weights']==training['weights'] and timing['arms']==NAMES
    for file,h in training['hashes'].items():
        assert sha(ROOT/file)==h,file
    for file,h in timing['publicHashes'].items():
        assert sha(BASE/'test'/file)==h,file
    for name,h in timing['weights'].items():
        assert sha(ROOT/'runs'/PLAN['source']/(name+'.pt'))==h
    return timing


@torch.inference_mode()
def batch(rt,group):
    rows={}
    for i,(key,q) in enumerate(group):
        # Replace the action menu with the demonstration commands. The
        # unchanged selector and rollouts only receive a public request.
        cal=q['calibration']
        paths=rt.forecast({**q,'actions':[cal['plan']]},prior=True,select=True)
        err=np.linalg.norm(np.subtract(paths[0],cal['trajectory']),axis=-1)
        assert err.shape[0]==18 and np.isfinite(err).all()
        rows[key]=dict(choice=rt.choice,ade=float(err.mean()),actor=float(err[:,0].mean()),
                       late=float(err[-6:].mean()))
        if i==0:
            # Determinism check against saved predictions, performed after replay.
            rows[key]['check']=rt.forecast(q,prior=True,select=True)
    return rows


@torch.inference_mode()
def main():
    timing=verify()
    torch.manual_seed(31415)
    torch.set_num_threads(1)
    requests=list(public('test',BASE))
    assert len(requests)==len({k for k,_ in requests})==800
    outputs={n:{} for n in NAMES}
    with ExitStack() as stack:
        sessions={name:stack.enter_context(Runtime()) for name in NAMES}
        for name,rt in sessions.items():
            if name!='analytic':
                file=ROOT/'runs'/PLAN['source']/(name+'.pt')
                rt.net.load_state_dict(torch.load(file,map_location='cpu',weights_only=True))
            rt.net.requires_grad_(False).eval()
        pool=stack.enter_context(ThreadPoolExecutor(max_workers=len(NAMES)))
        start=perf_counter()
        for i,(_,group) in enumerate(groupby(requests,key=lambda item:id(item[1]['world']))):
            group=list(group)
            assert len(group)==20
            jobs={n:pool.submit(batch,sessions[n],group) for n in NAMES}
            for n in NAMES:
                outputs[n].update(jobs[n].result())
            if (i+1)%2==0:
                print(i+1,'layouts',round(perf_counter()-start,1),'s',flush=True)
    verify()
    exact=0
    for name,records in outputs.items():
        file=BASE/(name+'.jsonl')
        assert sha(file)==timing['hashes'][name]
        seen=set()
        with file.open(encoding='utf8') as stream:
            for line in stream:
                r=json.loads(line)
                k=r['id']
                assert k not in seen and records[k]['choice']==r['choice']
                seen.add(k)
                if 'check' in records[k]:
                    assert records[k].pop('check')==r['paths']
                    exact+=1
        assert seen==records.keys()
    assert exact==280
    file=RUN/'errors.json'
    file.write_text(json.dumps(outputs,allow_nan=False))
    report=dict(plan=PLAN,weights=timing['weights'],device=torch.cuda.get_device_name(),replays=len(requests)*len(NAMES),
                exact=exact,hash=sha(file),source=sha(Path(__file__)),gpuMiB=torch.cuda.max_memory_allocated()/2**20)
    (DOC/'replay.json').write_text(json.dumps(report,indent=2)+'\n')
    print('Verified',report['replays'],'choices and',exact,'complete forecasts')


if __name__=='__main__':
    main()
