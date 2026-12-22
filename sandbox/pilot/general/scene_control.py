"""Rerun the unmodified MuJoCo backend as a reference for timing drift."""
import json
from pathlib import Path
from time import perf_counter

import torch
from baselines import Motor, weights
from budget_live import Rollouts, live
from external_run import DEST, PANEL, load_panel, public, setup
from external_sources import verify
from scene_benchmark import BASE, SAVED, check_response, filehash


@torch.inference_mode()
def measure():
    lock=verify()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    panel=[e for e in load_panel() if e['engine']=='mujoco']
    base=json.loads(BASE.read_bytes())
    assert filehash(PANEL)==base['panel']
    files=base['runs']['mujoco']['files']
    assert len(panel)==len(files)==5
    engine=Motor()
    pool=Rollouts(engine,'mujoco',lock['workers'])
    device=torch.cuda.get_device_name()
    SAVED.mkdir(exist_ok=True)
    try:
        for i,(e,prev) in enumerate(zip(panel,files,strict=True)):
            name=e['id']
            assert name==prev['id'] and device==prev['device']
            archive=DEST/'timings'/(name+'.json')
            assert filehash(archive)==prev['timingArchive']
            original=json.loads(archive.read_bytes())
            assert original['panel']==base['panel'] and original['id']==name
            rows=public(e)
            world=setup(engine,e,rows)
            if not i:
                for policy in lock['policies']:
                    live(engine,'mujoco',world,rows[0],policy,pool,True)
            cases=[]
            for row,ref in zip(rows,original['predictions'],strict=True):
                assert row['id']==ref['id']
                results={}
                for policy,old in ref['methods'].items():
                    torch.cuda.synchronize()
                    t=perf_counter()
                    scores,second=live(engine,'mujoco',world,row,policy,pool,True)
                    torch.cuda.synchronize()
                    ms=1000*(perf_counter()-t)
                    check_response(scores,second,old)
                    results[policy]=dict(ms=ms,scores=scores.tolist(),second=second)
                cases.append(dict(id=row['id'],methods=results))
            assert all(not m.training and not any(p.requires_grad for p in m.parameters()) for m in engine.models.values())
            assert lock['weights']['mujoco']=={k:weights(m.state_dict()) for k,m in engine.models.items()}
            result=dict(id=name,device=device,panel=base['panel'],source=filehash(Path(__file__)),
                        baseline=prev['timingArchive'],episodes=cases)
            (SAVED/(name+'.json')).write_text(json.dumps(result,separators=(',',':'),allow_nan=False))
            print(name, 'all 24 scores and decisions reproduced', flush=True)
    finally:
        pool.close()
        engine.close()


if __name__=='__main__':
    measure()
