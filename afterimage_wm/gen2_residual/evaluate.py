"""Generate forecasts from public requests only. One unmodified V2 runtime per arm."""
from contextlib import ExitStack
from concurrent.futures import ThreadPoolExecutor
from itertools import groupby
import json
from pathlib import Path
from time import perf_counter

import torch

from ..gen2.runtime import Runtime, public
from ..gen2_pilot.evaluate import stats
from .train import ROOT, RUN, DOC, PLAN, NAMES, sha

BASE=ROOT/'sandbox/test-output/gen2-residual-v1'
ARMS=['analytic',*NAMES]


@torch.inference_mode()
def forward(rt,q):
    rt.nominal.clear()
    paths=rt.forecast(q,prior=True,select=True)
    return paths,rt.choice


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    torch.manual_seed(31415)
    report=json.loads((DOC/'training.json').read_bytes())
    assert report['plan']==PLAN and report['names']==NAMES
    for file,h in report['hashes'].items():
        assert sha(ROOT/file)==h,file
    requests=list(public('test',BASE))
    assert len(set(k for k,_ in requests))==len(requests)==200*PLAN['testCount']
    assert not (DOC/'timing.json').exists()
    with ExitStack() as stack:
        sessions={n:stack.enter_context(Runtime()) for n in ARMS}
        for name in NAMES:
            file=RUN/(name+'.pt')
            assert sha(file)==report['weights'][name]
            sessions[name].net.load_state_dict(torch.load(file,weights_only=True,map_location='cpu'))
        pool=stack.enter_context(ThreadPoolExecutor(max_workers=len(ARMS)))
        files={n:stack.enter_context((BASE/(n+'.jsonl')).open('w',newline='\n')) for n in ARMS}
        times={n:[] for n in ARMS}
        scenes={n:[] for n in ARMS}
        for rt in sessions.values():
            rt.net.requires_grad_(False).eval()
            forward(rt,requests[0][1])
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start=perf_counter()
        count=0
        for j,(_,group) in enumerate(groupby(requests,lambda pair:id(pair[1]['world']))):
            batch=list(group)
            assert len(batch)==20
            order=ARMS[j%7:]+ARMS[:j%7]
            if (j//7)%2:
                order.reverse()
            outputs={n:[] for n in ARMS}
            # Time a single request per scene serially. No other models run
            # concurrently here. Remaining forecasts use parallel CPU solvers.
            for name in order:
                rt=sessions[name]
                key,q=batch[0]
                torch.cuda.synchronize()
                t=perf_counter()
                rt.install(q['world'])
                torch.cuda.synchronize()
                scenes[name].append(1000*(perf_counter()-t))
                t=perf_counter()
                out=forward(rt,q)
                torch.cuda.synchronize()
                times[name].append(1000*(perf_counter()-t))
                outputs[name].append(out)
            def rest(name):
                rt=sessions[name]
                return [forward(rt,q) for _,q in batch[1:]]
            futures={name:pool.submit(rest,name) for name in order}
            for name in order:
                outputs[name].extend(futures[name].result())
            if j in (0,9,19,29,39):
                for name in order:
                    # Check that parallel requests agree with a serial replay.
                    assert outputs[name][-1]==forward(sessions[name],batch[-1][1])
            for name in ARMS:
                for (key,_),(paths,choice) in zip(batch,outputs[name],strict=True):
                    files[name].write(json.dumps(dict(id=key,paths=paths,choice=choice),
                                                allow_nan=False,separators=(',',':'))+'\n')
                files[name].flush()
            count+=len(batch)
            print(count,'requests per arm',round(perf_counter()-start,1),'s',flush=True)
        for name in NAMES:
            stored=torch.load(RUN/(name+'.pt'),weights_only=True,map_location='cpu')
            assert all(torch.equal(t.cpu(),stored[k]) for k,t in sessions[name].net.state_dict().items())
    info=dict(arms=ARMS,weights=report['weights'],device=torch.cuda.get_device_name(),
              publicHashes={k:sha(BASE/'test'/k) for k in ['inputs.jsonl','worlds.json']},
              peakMiB=torch.cuda.max_memory_allocated()/2**20,
              requestMs={k:stats(v) for k,v in times.items()},setupMs={k:stats(v) for k,v in scenes.items()},
              hashes={n:sha(BASE/(n+'.jsonl')) for n in ARMS},code=sha(Path(__file__)))
    (DOC/'timing.json').write_text(json.dumps(info,indent=2)+'\n')
    print('All frozen forecasts verified')


if __name__=='__main__':
    main()
