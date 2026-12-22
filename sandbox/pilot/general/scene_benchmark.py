"""Measure warm requests and one-time scene setup against the locked external run."""
import json
from time import perf_counter
import torch
import numpy as np

from baselines import weights
from build import filehash
from external_run import DEST, PANEL, load_panel, public, setup
from external_sources import ROOT, EVIDENCE, verify
from scene_cache import CachedPlanner
from protocol import HERE

SAVED = ROOT/'scene-cached'
BASE = EVIDENCE/'external-budget.json'
SOURCES = ('scene_benchmark.py','scene_worker.mjs','scene_snapshot.mjs','scene_cache.py')


def identity():
    return {k:filehash(HERE/k) for k in SOURCES}


def guard(planner, lock):
    networks = planner.engine.models
    assert all(not m.training and not any(p.requires_grad for p in m.parameters()) for m in networks.values())
    assert lock['weights']['rapier'] == {k:weights(m.state_dict()) for k,m in networks.items()}


def check_response(scores, second, reference):
    assert second == reference['second']
    assert scores.shape == (11,12) and np.isfinite(scores).all()
    np.testing.assert_array_equal(scores, reference['scores'])


@torch.inference_mode()
def measure():
    lock = verify()
    sources = identity()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    panel = [e for e in load_panel() if e['engine']=='rapier']
    base = json.loads(BASE.read_bytes())
    assert base['panel']==filehash(PANEL)
    files = base['runs']['rapier']['files']
    assert len(panel)==len(files)==16
    SAVED.mkdir(exist_ok=True)
    device = torch.cuda.get_device_name()
    with CachedPlanner(lock['workers']) as planner:
        guard(planner,lock)
        # Same worker and GPU warm-up as the original comparison.
        sample = public(panel[0])
        planner.register(setup(None,panel[0],sample))
        for policy in lock['policies']:
            planner.rank(sample[0], policy)
        for entry,previous in zip(panel,files,strict=True):
            name = entry['id']
            assert name==previous['id'] and device==previous['device']
            rows = public(entry)
            world = setup(None,entry,rows)
            archive = DEST/'timings'/(name+'.json')
            assert filehash(archive)==previous['timingArchive']
            original = json.loads(archive.read_bytes())
            assert original['panel']==base['panel'] and original['id']==name
            torch.cuda.synchronize()
            t=perf_counter()
            setup_stats=planner.register(world)
            setup_stats['wall']=1000*(perf_counter()-t)
            print(name, 'registration',round(setup_stats['wall'],1),flush=True)
            cases=[]
            for j,(row,reference) in enumerate(zip(rows,original['predictions'],strict=True)):
                assert reference['id']==row['id']
                results={}
                # Retain the independent randomized order used for this episode.
                for policy,baseline in reference['methods'].items():
                    torch.cuda.synchronize()
                    t=perf_counter()
                    scores,second=planner.rank(row,policy)
                    torch.cuda.synchronize()
                    ms=1000*(perf_counter()-t)
                    check_response(scores,second,baseline)
                    profile=planner.profile
                    assert len(profile)==8+3*second
                    assert sum(x['plans'] for x in profile)==10+12*(1+second)
                    results[policy]=dict(ms=ms,scores=scores.tolist(),second=second,profile=profile)
                cases.append(dict(id=row['id'],methods=results))
                print(name,j+1,{k:round(v['ms'],1) for k,v in results.items()},flush=True)
            guard(planner, lock)
            assert sources==identity()
            result=dict(id=name,device=device,panel=base['panel'],source=sources,
                        baseline=previous['timingArchive'],registration=setup_stats,episodes=cases)
            (SAVED/(name+'.json')).write_text(json.dumps(result,separators=(',',':'),allow_nan=False))
    verify()


if __name__=='__main__':
    measure()
