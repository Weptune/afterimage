"""Replay frozen exported programs in the unchanged V2 solver and selector."""
from time import sleep,perf_counter
import gzip
import json
import sys
from pathlib import Path
import numpy as np
import torch
from ..gen2.model import Program
from ..gen2.runtime import Runtime
from ..gen2_data.loader import requests
from .train import RUN,DOC,PLAN,PUBLIC,sha,save


def restore(x):
    rules=x['rules']
    attrs=torch.tensor([[r['mass'],r['friction'],r['bounce']] for r in rules])
    bias,left,right=[torch.tensor([r[k] for r in rules]) for k in ('bias','left','right')]
    prog=Program(torch.tensor(x['gravity']),attrs,bias,left,right,None)
    assert prog.export()==x
    return prog


@torch.inference_mode()
def forecast(rt,queries,name):
    dest=RUN/(name+'.forecast.gz')
    meta=RUN/(name+'.meta.json')
    if meta.exists():
        old=json.loads(meta.read_bytes())
        assert old['sha']==sha(dest) and old['code']==sha(Path(__file__))
        return
    programs={}
    if name!='analytic':
        report=json.loads((DOC/(name+'.json')).read_bytes())
        path=RUN/(name+'.gz')
        assert report['programs']==sha(path)
        with gzip.open(path,'rt') as f:
            programs={r['id']:r['program'] for r in map(json.loads,f)}
        assert sorted(programs)==PUBLIC['ids']
    tmp=dest.with_suffix('.partial')
    t=perf_counter()
    with gzip.open(tmp,'wt',compresslevel=1) as f:
        for key,q in queries:
            if rt.world!=q['world']:
                rt.install(q['world'])
            cal=q['calibration']
            args=rt.observe(cal)
            prog=restore(programs[key]) if programs else rt.net.condition(rt.s,rt.prepared,*args,prior=True)
            selected=rt.select(prog,cal,args,q['fps'])
            paths=rt.solver.call(actions=[cal['plan'],*q['actions']],fps=q['fps'],frames=q['frames'],
                                 program=selected.export() if selected else None)['paths']
            ade=float(np.linalg.norm(np.subtract(paths[0],cal['trajectory']),axis=-1).mean())
            f.write(json.dumps(dict(id=key,paths=paths[1:],choice=rt.choice,ade=ade),allow_nan=False)+'\n')
    tmp.replace(dest)
    save(meta,dict(sha=sha(dest),code=sha(Path(__file__)),elapsed=perf_counter()-t))
    print(name,len(queries),'forecasts',round(perf_counter()-t,1),'s',flush=True)


def main():
    torch.set_num_threads(1)
    torch.manual_seed(31415)
    queries=[(k,q) for k,q in requests() if k in PUBLIC['ids']]
    assert sorted(k for k,_ in queries)==PUBLIC['ids']
    todo=[f'd{d}p{p}w{w}r{r}' for d,p in PLAN['banks'] for w in PLAN['widths'] for r in PLAN['passes']]
    with Runtime('cpu') as rt:
        rt.net.requires_grad_(False)
        forecast(rt,queries,'analytic')
        while todo:
            for name in todo.copy():
                if (DOC/(name+'.json')).exists():
                    forecast(rt,queries,name)
                    todo.remove(name)
            if '--watch' not in sys.argv:
                break
            if todo:
                sleep(10)


if __name__=='__main__':
    main()
