"""Follow-up accuracy/latency measurements with larger verification budgets."""
from time import perf_counter
import torch
import numpy as np
from external_sources import verify
from external_run import load_panel,public,setup
from scene_benchmark import guard
from gpu_planner import GPUPlanner
from future_benchmark import versions
from future_menus import OUT
from protocol import digest


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    lock=verify()
    panel=[w for w in load_panel() if w['engine']=='rapier']
    sources=versions()
    with GPUPlanner() as pool:
        warm=public(panel[0])
        pool.register(setup(None,panel[0],warm))
        pool.search(warm[0],budget=48)
        for i,e in enumerate(panel):
            rows=public(e)
            name=e['id']
            pool.register(setup(None,e,rows))
            data=dict(source=digest(sources),device=torch.cuda.get_device_name())
            for j,row in enumerate(rows):
                # Time each complete call independently, alternating which runs first.
                for budget in ((48,96) if (i+j)%2==0 else (96,48)):
                    t=perf_counter()
                    result=pool.search(row,budget=budget)
                    elapsed=1000*(perf_counter()-t)
                    key=str(j)+'_'+str(budget)+'_'
                    data.update({key+k:v for k,v in dict(id=row['id'],menu=digest(result.plans),
                        program=digest(pool._program),scores=result.costs,choices=result.verified,
                        estimated=result.proposed_costs,elapsed=elapsed,**result.timing).items()})
                print(name,j,round(data[str(j)+'_48_elapsed']),round(data[str(j)+'_96_elapsed']),flush=True)
            guard(pool,lock)
            assert versions()==sources
            np.savez_compressed(OUT/(name+'-budgets.npz'),**data)
    verify()


if __name__=='__main__':main()
