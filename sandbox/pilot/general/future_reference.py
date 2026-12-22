"""Run exhaustive cached Rapier with the frozen hybrid calibration on the expanded menu."""
import json
from time import perf_counter
import numpy as np
import torch
from baselines import calibrate
from adaptive_budget import calibrations
from external_run import public,setup,load_panel,DEST
from external_sources import EVIDENCE,verify
from build import filehash
from scene_cache import CachedPlanner
from scene_benchmark import guard
from future_menus import OUT,menu,native,evaluate
from protocol import digest


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    lock=verify()
    panel=[w for w in load_panel() if w['engine']=='rapier']
    frozen=json.loads((EVIDENCE/'external-budget.json').read_bytes())['runs']['rapier']['files']
    OUT.mkdir(exist_ok=True)
    with CachedPlanner() as pool:
        guard(pool,lock)
        for i,(e,base) in enumerate(zip(panel,frozen,strict=True)):
            name=e['id']
            archive=DEST/'timings'/(name+'.json')
            assert filehash(archive)==base['timingArchive']
            prev=json.loads(archive.read_bytes())
            rows=public(e)
            data={}
            pool.register(setup(None,e,rows))
            if i==0:pool.rank(rows[0])
            for j,r in enumerate(rows):
                plans=menu(r)
                assert len({digest(a) for a in plans})==256
                packet=r['packet']
                pool.profile=[]
                torch.cuda.synchronize()
                t=perf_counter()
                programs,losses,replays,_=calibrate(pool.engine,pool._scene,r,workers=pool)
                method=calibrations(losses,replays).first
                program=programs[method]
                torch.cuda.synchronize()
                c=perf_counter()
                paths=native(pool,plans,program)
                scores=evaluate(packet,paths,[0,1])
                end=perf_counter()
                old=prev['predictions'][j]['methods']['hybrid']
                np.testing.assert_array_equal(scores[:,:12],-np.array(old['scores']))
                data.update({str(j)+k:v for k,v in dict(id=r['id'],menu=digest(plans),method=method,
                    program=digest(program),calibration=(c-t)*1000,ms=(end-t)*1000,cost=scores,
                    frames=np.array([p['frames'] for p in paths],np.float32)).items()})
                print(name,j,method,round((end-t)*1000),flush=True)
            guard(pool,lock)
            np.savez_compressed(OUT/(name+'-reference.npz'),**data)


if __name__=='__main__':main()
