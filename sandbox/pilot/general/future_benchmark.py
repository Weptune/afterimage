"""Warm timings. Predictor receives public assets only. Compare reference after execution."""
from time import perf_counter
import numpy as np
import torch
from protocol import digest,HERE
from build import filehash
from external_run import public,setup,load_panel
from external_sources import verify
from scene_benchmark import guard
from future_menus import OUT,COUNT
from gpu_planner import GPUPlanner


def versions():
    files=['gpu_planner.py','future_menus.py','future_benchmark.py','scene_cache.py','scene_worker.mjs',
           'scene_snapshot.mjs']+['../../../afterimage_wm/'+f for f in
           ('candidate_futures.cu','candidate_futures.py','triangle_contact.cu','triangle_contact.py','fast_surface.py')]
    return {f:filehash(HERE/f) for f in files}


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    lock=verify()
    sources=versions()
    panel=[w for w in load_panel() if w['engine']=='rapier']
    OUT.mkdir(exist_ok=True)
    with GPUPlanner() as pool:
        guard(pool,lock)
        sample=public(panel[0])
        pool.register(setup(None,panel[0],sample))
        pool.search(sample[0])
        pool.search(sample[1],budget=6,protect=False,goal_indices=[0])
        torch.cuda.reset_peak_memory_stats()
        for e in panel:
            name=e['id']
            rows=public(e)
            world=setup(None,e,rows)
            t=perf_counter()
            registration=pool.register(world)
            data=dict(source=digest(sources),device=torch.cuda.get_device_name(),
                      registration=1000*(perf_counter()-t),gpuSetup=registration['gpu'])
            for j,row in enumerate(rows):
                # Search all objectives with a protected twelve, plus twelve new
                # choices, then a separate single-objective request on that reset.
                t=perf_counter()
                token=pool.prepare(row)
                c=perf_counter()
                out=pool.search_prepared(token)
                elapsed=1000*(perf_counter()-t)
                assert row['packet']['goals'][0]['kind']=='reach'
                single=pool.search_prepared(token,budget=6,protect=False,goal_indices=[0])
                assert len(out.plans)==COUNT and len(out.verified)==24 and len(single.verified)==6
                assert all(out.best(i)['trajectory'] in out.paths for i in range(len(out.costs)))
                assert list(out.verified[:12])==list(range(12))
                np.testing.assert_array_equal(single.proposed_costs[0],out.proposed_costs[0])
                fields=dict(id=row['id'],menu=digest(out.plans),method=out.method,program=digest(pool._program),
                            cost=out.proposed_costs,frames=np.stack([p['frames'] for p in out.previews]),
                            choices=out.verified,verified=out.costs,selected=out.selected,
                            reachChoices=single.verified,reachCosts=single.costs[0],reach=single.selected[0],
                            reachMs=single.timing['prepared'],calibration=1000*(c-t),ms=elapsed,**out.timing)
                data.update({str(j)+k:v for k,v in fields.items()})
                print(name,j,round(out.timing['simulation']),round(out.timing['prepared']),
                      round(elapsed),round(single.timing['prepared']),flush=True)
            guard(pool,lock)
            assert sources==versions()
            data.update(peak=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved())
            np.savez_compressed(OUT/(name+'-screen.npz'),**data)
    verify()


if __name__=='__main__':main()
