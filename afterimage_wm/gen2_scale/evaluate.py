"""Forecast public requests. No test answers or goals enter this process."""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from itertools import groupby
from pathlib import Path
from time import perf_counter
import numpy as np
import torch

from ..gen2.runtime import Runtime,public
from ..gen2.model import WorldModelV2
from ..gen2_oracle.replay import verify,BASE
from ..gen2_pilot.evaluate import stats
from .train import PLAN,DOC,ROOT,RUN,lock,sha
from .large import EXTRA

SEEDS=PLAN['seeds']
WIDTHS=PLAN['widths']
NAMES={f'w{w}s{seed}':w for w in WIDTHS[1:] for seed in SEEDS}
XL=EXTRA['width']
EXTRA_NAME=f'w{XL}s{SEEDS[0]}'


def checkpoint(width,seed):
    if width==128:
        file=ROOT/'runs'/PLAN['reference']/f'residual{seed}.pt'
        report=json.loads((ROOT/'docs/evidence/afterimage-gen2-residual/training.json').read_bytes())
        assert report['weights'][file.stem]==sha(file)
    else:
        file=RUN/f'w{width}s{seed}.pt'
        report=json.loads((DOC/(file.stem+'.json')).read_bytes())
        assert report['hashes']==lock() and report['weights']==sha(file)
        assert report['width']==width and report['seed']==seed
    return file


def session(stack,width,seed):
    rt=stack.enter_context(Runtime())
    if width:
        net=WorldModelV2(width)
        net.load_state_dict(torch.load(checkpoint(width,seed),weights_only=True,map_location='cpu'))
        rt.net=net.eval().to('cuda')
    rt.net.requires_grad_(False)
    return rt


def error(path,cal):
    return float(np.linalg.norm(np.subtract(path,cal['trajectory']),axis=-1).mean())


@torch.inference_mode()
def forward(rt,batch):
    rows=[]
    for key,q in batch:
        cal=q['calibration']
        actions=[cal['plan'],*q['actions']]
        paths=rt.forecast({**q,'actions':actions},prior=True,select=True)
        rows.append(dict(id=key,paths=paths[1:],choice=rt.choice,ade=error(paths[0],cal)))
    return rows


def infer(rt,q):
    rt.nominal.clear()
    cal=q['calibration']
    args=rt.observe(cal,q['fps'])
    prog=rt.net.condition(rt.s,rt.prepared,*args,fps=q['fps'],prior=True)
    chosen=rt.select(prog,cal,args,q['fps'])
    program=chosen.export() if chosen is not None else None
    demo=rt.solver.call(actions=[cal['plan']],program=program,fps=q['fps'],frames=q['frames'])['paths'][0]
    return error(demo,cal),program


def timed(q,baseline,larger=None):
    torch.cuda.synchronize()
    t=perf_counter()
    if larger is None:
        baseline.nominal.clear()
        paths=baseline.forecast(q,prior=True,select=True)
    else:
        first=infer(baseline,q)
        second=infer(larger,q)
        _,program=min(first,second,key=lambda x:x[0])
        paths=baseline.solver.call(actions=q['actions'],program=program,
                                   fps=q['fps'],frames=q['frames'],hz=120)['paths']
    torch.cuda.synchronize()
    return 1000*(perf_counter()-t),paths


@torch.inference_mode()
def profile(batches,timing):
    # Time one paired deployment per layout from seed 3181. Each trial infers
    # both programs and executes the eight forecasts of the chosen one only.
    keys=[g[0][0] for g in batches]
    ref={}
    def load(file):
        with file.open(encoding='utf8') as f:
            return {r['id']:r for r in map(json.loads,f) if r['id'] in keys}
    ref[0]=load(BASE/'analytic.jsonl')
    ref[128]=load(BASE/f'residual{SEEDS[0]}.jsonl')
    for w in [*WIDTHS[1:],XL]:
        ref[w]=load(RUN/f'w{w}s{SEEDS[0]}.jsonl')
    saved=json.loads((ROOT/'runs/gen2-oracle-v1/errors.json').read_bytes())
    cases=[0,*WIDTHS,XL]
    elapsed={w:[] for w in cases}
    with ExitStack() as stack:
        rt={w:session(stack,w,SEEDS[0]) for w in cases}
        for obj in rt.values():
            obj.install(batches[0][0][1]['world'])
        for w in cases:
            timed(batches[0][0][1],rt[0],rt[w] if w else None)
        for i,group in enumerate(batches):
            key,q=group[0]
            for obj in rt.values():
                obj.install(q['world'])
            for w in cases[i%len(cases):]+cases[:i%len(cases)]:
                ms,paths=timed(q,rt[0],rt[w] if w else None)
                if w==128:
                    ade=saved[f'residual{SEEDS[0]}'][key]['ade']
                elif w:
                    ade=ref[w][key]['ade']
                else:
                    ade=float('inf')
                chosen=w if ade<saved['analytic'][key]['ade'] else 0
                assert paths==ref[chosen][key]['paths'],(key,w)
                elapsed[w].append(ms)
    timing['serialMs']={str(w):stats(v) for w,v in elapsed.items()}


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    torch.manual_seed(31415)
    verify()
    requests=list(public('test',BASE))
    assert len(requests)==len(set(k for k,q in requests))==800
    batches=[list(g) for _,g in groupby(requests,lambda item:id(item[1]['world']))]
    assert len(batches)==40 and all(len(g)==20 for g in batches)
    assert not (DOC/'timing.json').exists()
    mode=sys.argv[1]
    assert mode in ('main','large','timing')
    if mode=='timing':
        info=json.loads((RUN/'predictions.json').read_bytes())
        assert info['source']==sha(Path(__file__))
        extra=json.loads((RUN/'large-predictions.json').read_bytes())
        assert extra['source']==info['source']
        info['hashes'].update(extra['hashes'])
        info['extraMiB']=extra['peakMiB']
        for n,h in info['hashes'].items():
            assert sha(RUN/(n+'.jsonl'))==h
        for w in WIDTHS[1:]:
            for seed in SEEDS:
                checkpoint(w,seed)
        profile(batches,info)
        (DOC/'timing.json').write_text(json.dumps(info,indent=2)+'\n')
        print('All forecasts complete. Verified serial routing parity.')
        return
    start=perf_counter()
    if mode=='large':
        with ExitStack() as stack:
            first=session(stack,XL,SEEDS[0])
            workers=[first]
            for _ in range(4):
                rt=stack.enter_context(Runtime())
                rt.net=first.net
                workers.append(rt)
            pool=stack.enter_context(ThreadPoolExecutor(max_workers=len(workers)))
            file=RUN/(EXTRA_NAME+'.jsonl')
            with file.open('w',newline='\n') as f:
                for i in range(0,len(batches),len(workers)):
                    tasks=[pool.submit(forward,rt,group) for rt,group in zip(workers,batches[i:])]
                    results=[task.result() for task in tasks]
                    assert forward(first,batches[i][:1])[0]==results[0][0]
                    for result in results:
                        for row in result:
                            f.write(json.dumps(row,allow_nan=False,separators=(',',':'))+'\n')
                    print(i+len(tasks),'large worlds',round(perf_counter()-start,1),'s',flush=True)
        info=dict(device=torch.cuda.get_device_name(),hashes={EXTRA_NAME:sha(file)},
                  source=sha(Path(__file__)),peakMiB=torch.cuda.max_memory_allocated()/2**20)
        (RUN/'large-predictions.json').write_text(json.dumps(info,indent=2))
        return
    with ExitStack() as stack:
        sessions={name:session(stack,w,seed) for w in WIDTHS[1:] for seed in SEEDS for name in [f'w{w}s{seed}']}
        pool=stack.enter_context(ThreadPoolExecutor(max_workers=len(sessions)))
        files={n:stack.enter_context((RUN/(n+'.jsonl')).open('w',newline='\n')) for n in sessions}
        for i,batch in enumerate(batches):
            tasks={n:pool.submit(forward,rt,batch) for n,rt in sessions.items()}
            for name,fut in tasks.items():
                result=fut.result()
                if i%10==0:
                    assert forward(sessions[name],batch[:1])[0]==result[0]
                for row in result:
                    files[name].write(json.dumps(row,allow_nan=False,separators=(',',':'))+'\n')
            print(i+1,'worlds',round(perf_counter()-start,1),'s',flush=True)
    del sessions
    info=dict(device=torch.cuda.get_device_name(),hashes={n:sha(RUN/(n+'.jsonl')) for n in NAMES},
              source=sha(Path(__file__)),peakMiB=torch.cuda.max_memory_allocated()/2**20)
    (RUN/'predictions.json').write_text(json.dumps(info,indent=2))


if __name__=='__main__':
    main()
