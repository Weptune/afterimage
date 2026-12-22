"""Reproduce budget routing from public replays. Never read private candidate costs."""
import json
import sys
import numpy as np
from protocol import OUT,EVIDENCE
from build import lines,filehash
from evaluate import read_submission
from goal_predictions import DEST,BASE
from adaptive_budget import ARMS,POLICIES,calibrations,decide

BUDGET=OUT/'adaptive-development'

def predict(check=False):
    BUDGET.mkdir(exist_ok=True,parents=True)
    previous=json.loads((EVIDENCE/'goal-selection.json').read_bytes())
    reference={k:read_submission(DEST/(k+'.jsonl')) for k in ('hybrid','two')}
    rows={p:[] for p in POLICIES}
    logs={}
    for name in ('rapier','mujoco'):
        meta=previous['runs'][name]
        src=DEST/(name+'.jsonl')
        assert meta['decisions']==filehash(src)
        forecasts={d['id']:d for d in map(json.loads,src.read_bytes().splitlines())}
        root=OUT/'goal-replay'/name
        replay=json.loads((root/'replay.json').read_bytes())
        assert replay['weights']==json.loads((BASE/name/'runs.json').read_bytes())['weights']
        for key,h in replay['files'].items():
            path=root/(key+'.gz')
            assert filehash(path)==h
            for saved in lines(path):
                ident=saved['id']
                entry=forecasts.pop(ident)
                pair=calibrations(saved['losses'],saved['replays'])
                scores=entry['scores']
                first=np.array(scores[ARMS.index(pair.first)])
                routes={}
                individual={}
                for policy in POLICIES:
                    calls=[]
                    def request():
                        calls.append(pair.second)
                        return np.array(scores[ARMS.index(pair.second)])
                    result,mask=decide(pair,first,request,policy)
                    assert len(calls)==int(mask.any())
                    routes[policy]=len(calls)
                    individual[policy]=mask.astype(int).tolist()
                    rows[policy].append(dict(id=ident,scores=result.tolist()))
                    if policy in reference:np.testing.assert_array_equal(result,reference[policy].pop(ident))
                assert ident not in logs
                logs[ident]=dict(engine=name,seconds=entry['seconds'],goals=entry['goals'],
                    pair=[pair.first,pair.second],separation=pair.separation,ratio=pair.ratio,
                    routes=routes,single=individual)
        assert not forecasts
    assert all(not v for v in reference.values())
    for policy in POLICIES:
        path=BUDGET/(policy+'.jsonl')
        payload=''.join(json.dumps(r,allow_nan=False)+'\n' for r in rows[policy]).encode()
        if check:assert path.read_bytes()==payload
        else:path.write_bytes(payload)
    assert rows['certified']==rows['two']
    dest=BUDGET/'routes.json'
    if check:assert json.loads(dest.read_bytes())==logs
    else:dest.write_text(json.dumps(logs,allow_nan=False))
    print(len(logs),'episodes. Hybrid, two-model and certified scores exactly reproduced.')
    for name in ('rapier','mujoco'):
        group=[r for r in logs.values() if r['engine']==name]
        print(name,{m:sum(r['routes'][m] for r in group) for m in POLICIES})
if __name__=='__main__':predict('--check' in sys.argv)
