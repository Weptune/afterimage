"""Unplanned follow-up: the archived thorough estimator against the new fit. Same single recording and searches."""
from collections import defaultdict
import json
from time import perf_counter

from blind_panel import SEEDS, SHIFTS, TASKS, manifest
from blind_search import measure, search
from demo_physics import Demo, adapt
from model import np
from second_demo import World
from second_demo_report import D, met

names=list(TASKS)
P=manifest()
out={}
for name,noise in (('archived',0.),('fresh',.005)):
    rows=json.loads((D/(name+'.json')).read_bytes())
    old,new=np.zeros(len(names)),np.zeros(len(names))
    pairs=defaultdict(int)
    slow,fast=[],[]
    for r in rows:
        w=World(r['world'],r['index'],r['shift'],r['rep'],noise)
        t=perf_counter()
        m,_=adapt(w.base,Demo(*w.record(0)),'physics')
        fast.append(perf_counter()-t)
        slow.append(r['seconds']['fitOne'])
        for a in r['attempts']:
            if a['arm']!='one':
                continue
            task=P[r['world']]['tasks'][a['goal']]
            plan,_=search(m,task,a['seed'],'native')
            proof=measure(w.truth,task,plan)
            ok=bool(proof and proof.get('outcome',{}).get('ok'))
            assert plan is None or met(w.truth,task['steps'],task['rules'],plan)==ok
            old[r['index']]+=ok
            new[r['index']]+=a['ok']
            pairs[(ok,a['ok'])]+=1
    n=len(rows)*6
    x=100*(new-old)/(n/len(names))
    draw=np.random.default_rng(20261222).integers(len(x),size=(20000,len(x)))
    out[name]=dict(attempts=n,archivedEstimator=int(old.sum()),newFit=int(new.sum()),gained=pairs[(False,True)],
        lost=pairs[(True,False)],points=round(float(x.mean()),2),
        interval=np.percentile(x[draw].mean(1),[2.5,97.5]).round(2).tolist(),
        byWorld={w:[int(old[i]),int(new[i])] for i,w in enumerate(names)},
        seconds=dict(archivedMedian=round(float(np.median(fast)),3),archivedMax=round(max(fast),2),
                     newMedian=round(float(np.median(slow)),3),newMax=round(max(slow),2)))
(D/'estimator.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=1))
