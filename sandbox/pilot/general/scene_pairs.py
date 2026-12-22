"""Adjacent warm timing check, one adaptive request per world in alternating order."""
import json
from time import perf_counter
import torch

from baselines import Rapier, weights
from budget_live import Rollouts, live
from external_sources import ROOT, verify
from external_run import setup, load_panel, public, DEST
from scene_benchmark import check_response, identity, guard
from scene_cache import CachedPlanner


@torch.inference_mode()
def measure():
    lock=verify()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    panel=[e for e in load_panel() if e['engine']=='rapier']
    rows=public(panel[0])
    world=setup(None,panel[0],rows)
    samples=[]
    old=Rapier()
    workers=Rollouts(old,'rapier',lock['workers'])
    try:
        with CachedPlanner(lock['workers']) as planner:
            planner.register(world)
            for policy in lock['policies']:
                live(old,'rapier',world,rows[0],policy,workers,True)
                planner.rank(rows[0],policy)
            for i,e in enumerate(panel):
                rows=public(e)
                # Cycle across all eight rows twice, reversing order on second pass.
                j=i%8
                row=rows[j]
                world=setup(None,e,rows)
                planner.register(world)
                archive=json.loads((DEST/'timings'/(e['id']+'.json')).read_bytes())
                expected=archive['predictions'][j]['methods']['adaptive']
                times={}
                order=['original','cached']
                if (i+i//8)%2:order.reverse()
                for method in order:
                    torch.cuda.synchronize()
                    t=perf_counter()
                    if method=='original':
                        scores,second=live(old,'rapier',world,row,'adaptive',workers,True)
                    else:
                        scores,second=planner.rank(row,'adaptive')
                    torch.cuda.synchronize()
                    times[method]=1000*(perf_counter()-t)
                    check_response(scores,second,expected)
                print(e['id'],times,flush=True)
                samples.append(dict(id=e['id'],episode=row['id'],index=j,second=second,order=order,ms=times))
            guard(planner,lock)
            assert {k:weights(m.state_dict()) for k,m in old.models.items()}==lock['weights']['rapier']
    finally:
        workers.close()
        old.close()
    (ROOT/'scene-pairs.json').write_text(json.dumps(dict(source=identity(),samples=samples),indent=2))

if __name__=='__main__':
    measure()
