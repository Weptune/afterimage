"""Frozen external test. Only the offline evaluator opens private outcomes."""
from time import perf_counter
from pathlib import Path
import json
import sys
import numpy as np
from external_sources import ROOT,EVIDENCE,verify,LOCK,SOURCE
from external_data import imported,motor_scene,shape_scene
from build import filehash
from protocol import digest
from budget_live import Rollouts,live
from adaptive_budget import calibrations,decide
from objectives import costs
from motors import reset

PANEL=EVIDENCE/'external-panel.json'
DEST=ROOT/'forecasts'
SEED=63859
def load_panel():
    verify()
    manifest=json.loads(PANEL.read_bytes())
    assert filehash(LOCK)==manifest['freeze'] and filehash(SOURCE)==manifest['sources']
    return [e for e in manifest['panel'] if 'excluded' not in e]

def public(e):
    id=e['id']
    path=ROOT/(id+'-public.json')
    assert filehash(path)==e['public']
    return json.loads(path.read_bytes())

def setup(engine,e,rows):
    id=e['id']
    if e['engine']=='rapier':
        assert e['mesh']==filehash(ROOT/(id+'-mesh.json'))
        return shape_scene(id)
    m,_=imported(id)
    for j,r in enumerate(rows):
        q,v=reset(m,'external-budget-v1/'+id+'/'+str(j//2))
        engine.resets[r['id']]=(m,q,v)
    return motor_scene(m)

def subset(index):
    # One preassigned start per horizon. Alternate hidden states across files.
    return [4*(index%2)+index//2%2,2+4*((index+1)%2)+1-index//2%2]

def replay(engine,workers,name,world,row):
    # Untimed evaluation shares the identical prefix and reuses both materialized
    # score matrices. The routing decision itself receives no second forecast.
    from baselines import calibrate
    programs,losses,replays,_=calibrate(engine,world,row,workers=workers)
    pair=calibrations(losses,replays)
    moving=[i for i,b in enumerate(world['bodies']) if b['dynamic']]
    p=row['packet']
    def forecast(which):
        paths=workers.batch(p['candidates'],programs[which])
        return -costs(dict(engine=name),dict(tests=paths,demos=p['observations'],seconds=p['seconds']),
                      p['goals'],moving)
    first=forecast(pair.first)
    second=[]
    def extra():
        if not second:second.append(forecast(pair.second))
        return second[0]
    out={}
    for policy in ('hybrid','adaptive','two'):
        scores,mask=decide(pair,first,extra,policy)
        out[policy]=dict(scores=scores.tolist(),second=int(mask.any()))
    return out

def run(name,resume,complete=False):
    import torch
    from baselines import Rapier,Motor,weights
    lock=verify()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    engine=Rapier() if name=='rapier' else Motor()
    workers=Rollouts(engine,name,lock['workers'])
    def guard():
        assert all(not m.training and not any(p.requires_grad for p in m.parameters()) for m in engine.models.values())
        assert lock['weights'][name]=={k:weights(m.state_dict()) for k,m in engine.models.items()}
    try:
        guard()
        panel=[e for e in load_panel() if e['engine']==name]
        rng=np.random.default_rng(SEED)
        warmed=False
        directory=DEST/'timings' if complete else DEST
        directory.mkdir(parents=True,exist_ok=True)
        for index,e in enumerate(panel):
            id=e['id']
            dest=directory/(id+'.json')
            rows=public(e)
            selected=subset(index)
            order={j:rng.permutation(lock['policies']).tolist() for j in selected}
            if complete:
                initial=json.loads((DEST/(id+'.json')).read_bytes())
                assert initial['panel']==filehash(PANEL) and initial['id']==id
                assert initial['device']==torch.cuda.get_device_name()
                selected=[j for j in range(8) if j not in selected]
                order=additional_order(index)
            prev=[]
            if resume and dest.exists():
                saved=json.loads(dest.read_bytes())
                assert saved['panel']==filehash(PANEL) and saved['id']==id
                prev=saved['predictions']
                if len(prev)==len(rows):continue
            world=setup(engine,e,rows)
            if not warmed:
                for m in lock['policies']:live(engine,name,world,rows[0],m,workers,True)
                warmed=True
            for j,r in enumerate(rows):
                if j<len(prev):
                    assert prev[j]['id']==r['id']
                    continue
                if complete and j not in selected:
                    prev.append(initial['predictions'][j])
                    if j!=7:continue
                    dest.write_text(json.dumps(dict(id=id,device=initial['device'],panel=filehash(PANEL),
                                                    predictions=prev),separators=(',',':'),allow_nan=False))
                    continue
                t=perf_counter()
                if j in selected:
                    out={}
                    for m in order[j]:
                        torch.cuda.synchronize()
                        start=perf_counter()
                        s,b=live(engine,name,world,r,m,workers,True)
                        torch.cuda.synchronize()
                        ms=(perf_counter()-start)*1000
                        out[m]=dict(scores=s.tolist(),second=b,ms=ms)
                else:out=replay(engine,workers,name,world,r)
                chosen='two' if out['adaptive']['second'] else 'hybrid'
                assert out['adaptive']['scores']==out[chosen]['scores']
                assert out['two']['second']==1 and out['hybrid']['second']==0
                if complete:
                    assert initial['predictions'][j]['id']==r['id']
                    for m,v in out.items():
                        assert initial['predictions'][j]['methods'][m]==dict(scores=v['scores'],second=v['second'])
                prev.append(dict(id=r['id'],methods=out))
                guard()
                data=dict(id=id,device=torch.cuda.get_device_name(),panel=filehash(PANEL),predictions=prev)
                dest.write_text(json.dumps(data,separators=(',',':'),allow_nan=False))
                print(id,j+1,round(perf_counter()-t,2),'timed' if j in selected else '',flush=True)
            del world
        guard()
    finally:
        workers.close()
        engine.close()

def additional_order(index):
    # Each method runs in each position twice over the six remaining rows.
    from itertools import permutations
    orders=list(permutations(('hybrid','adaptive','two')))
    np.random.default_rng(SEED+1+index).shuffle(orders)
    return dict(zip([j for j in range(8) if j not in subset(index)],map(list,orders),strict=True))

if __name__=='__main__':
    import torch
    with torch.inference_mode():
        for name in ('rapier','mujoco'):
            if '--'+('rapier' if name=='mujoco' else 'mujoco') not in sys.argv:
                run(name,'--resume' in sys.argv,'--complete' in sys.argv)
