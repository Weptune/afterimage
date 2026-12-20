"""Paired V2 inference. Reads only public observations, never test outcomes."""
import json
from pathlib import Path
from collections import Counter
from contextlib import ExitStack
from time import perf_counter

import numpy as np
import torch

from ..gen2.runtime import ROOT, Runtime, public
from .train import DOC, RUN, PLAN, sha

BASE = ROOT/'sandbox/test-output/gen2-pilot-v1'


def stats(values):
    return dict(n=len(values), mean=float(np.mean(values)), p50=float(np.median(values)),
                p95=float(np.percentile(values,95)), total=float(sum(values)))


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    torch.manual_seed(31415)
    training=json.loads((DOC/'training.json').read_bytes())
    assert training['plan']==PLAN
    for file,h in training['hashes'].items():
        assert sha(ROOT/file)==h
    weights=RUN/'best.pt'
    assert sha(weights)==training['weights']
    manifest=json.loads((BASE/'test/manifest.json').read_bytes())
    count=PLAN['testInstancesPerFamily']
    assert manifest['offset']-PLAN['testOffset'] in range(count,5*count,count)
    requests=list(public('test',BASE))
    assert len(requests)==count*200==len({key for key,_ in requests})
    with ExitStack() as stack:
        baseline,learned=[stack.enter_context(Runtime()) for _ in range(2)]
        state=torch.load(weights,map_location='cpu',weights_only=True)
        learned.net.load_state_dict(state)
        for rt in [baseline,learned]:
            rt.net.requires_grad_(False).eval()
        methods={'estimator':(baseline,True,True),'learnedSelect':(learned,False,True),
                 'analytic':(baseline,True,False),'learned':(learned,False,False)}
        names=list(methods)
        files={name:stack.enter_context((BASE/(name+'.jsonl')).open('w',newline='\n')) for name in names}
        def forecast(name,q):
            rt,prior,select=methods[name]
            rt.nominal.clear()
            return rt.forecast(q,prior=prior,select=select)
        for name in names:
            forecast(name,requests[0][1])
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        setup={'baseline':[],'learned':[]}
        times={name:[] for name in names}
        choices={name:Counter() for name in names}
        log=[]
        current=None
        start=perf_counter()
        for i,(key,q) in enumerate(requests):
            if q['world'] is not current:
                current=q['world']
                scenes=[('baseline',baseline),('learned',learned)]
                for label,rt in scenes[::(-1 if len(setup['baseline'])%2 else 1)]:
                    torch.cuda.synchronize()
                    t=perf_counter()
                    rt.install(current)
                    torch.cuda.synchronize()
                    setup[label].append(1000*(perf_counter()-t))
            order=names[i%4:]+names[:i%4]
            if (i//4)%2:
                order.reverse()
            for name in order:
                torch.cuda.synchronize()
                t=perf_counter()
                paths=forecast(name,q)
                torch.cuda.synchronize()
                elapsed=1000*(perf_counter()-t)
                choice=methods[name][0].choice
                times[name].append(elapsed)
                choices[name][choice]+=1
                log.append([key,name,choice,elapsed])
                files[name].write(json.dumps(dict(id=key,paths=paths),allow_nan=False,separators=(',',':'))+'\n')
            if (i+1)%20==0:
                print(i+1,'requests,',round(perf_counter()-start,1),'s',flush=True)
        assert len(setup['baseline'])==manifest['instances']
        for name,v in learned.net.state_dict().items():
            assert torch.equal(v.cpu(),state[name])
    (BASE/'times.json').write_text(json.dumps(log))
    info=dict(device=torch.cuda.get_device_name(),weights=sha(weights),offset=manifest['offset'],
              publicHashes={s:sha(BASE/'test'/s) for s in ['inputs.jsonl','worlds.json']},
              peakMiB=torch.cuda.max_memory_allocated()/2**20,reservedMiB=torch.cuda.max_memory_reserved()/2**20,
              sceneMs={k:stats(v) for k,v in setup.items()},requestMs={k:stats(v) for k,v in times.items()},
              choices=choices,hashes={name:sha(BASE/(name+'.jsonl')) for name in names},
              code={str(p.relative_to(ROOT)):sha(p) for p in
                    [ROOT/'afterimage_wm/gen2/runtime.py',ROOT/'sandbox/pilot/gen2/solver.mjs',Path(__file__)]})
    (DOC/'timing.json').write_text(json.dumps(info,indent=2)+'\n')
    print('Frozen evaluation complete',info['requestMs'])


if __name__=='__main__':
    main()
