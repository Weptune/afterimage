"""Select models on demonstrations only, then reuse archived development forecasts."""
import json
import sys
import numpy as np
from protocol import OUT,EVIDENCE,digest
from build import lines,filehash
from goal_select import ARMS,measure,select
from objectives import costs
from evaluate import read_submission

DEST=OUT/'goal-selection'
BASE=OUT/'baseline-development'

def route(name,check):
    base=BASE/name
    root=OUT/'goal-replay'/name
    report=json.loads((EVIDENCE/'development-baselines.json').read_bytes())['runs'][name]
    runs=json.loads((base/'runs.json').read_bytes())
    demos=json.loads((root/'replay.json').read_bytes())
    assert demos['weights']==runs['weights']==report['weights']
    assert runs['files'].keys()==demos['files'].keys()
    assert digest(runs['files'])==report['archives']
    old=read_submission(base/'choose.jsonl')
    decisions=[]
    for key,(pub,forecast) in runs['files'].items():
        name_gz=key+'.gz'
        source=OUT/'public'/'development'/name_gz
        assert filehash(source)==pub and filehash(root/name_gz)==demos['files'][key]
        assert filehash(base/name_gz)==forecast
        public=lines(source)
        world=next(public)
        moving=[i for i,b in enumerate(world['bodies']) if b['dynamic']]
        for entry,rec,stored in zip(public,lines(root/name_gz),lines(base/name_gz),strict=True):
            token=entry['id']
            assert token==rec['id']==stored['id'] and rec['losses']==stored['losses']
            p=entry['packet']
            signals=measure(p['observations'],rec['replays'],moving,p['seconds'],p['goals'])
            cross=measure(p['observations'],rec['cross'],moving,p['seconds'],p['goals'])
            choices=select(signals,rec['losses'],p['goals'],cross)
            # No predicted query score enters the selector. Predictions are retrieved only now.
            scores=np.array([-costs(dict(engine=name),dict(tests=stored['trials'][m]['paths'],
                               demos=p['observations'],seconds=p['seconds']),p['goals'],moving) for m in ARMS])
            np.testing.assert_array_equal(scores[choices['hybrid'][0]],old.pop(token))
            decisions.append(dict(id=token,goals=[g['kind'] for g in p['goals']],seconds=p['seconds'],
                                  choices=choices,signals={k:v.tolist() for k,v in signals.items()},
                                  cross={k:v.tolist() for k,v in cross.items()},
                                  scores=scores.tolist()))
    assert not old and len(decisions)==report['episodes']
    path=DEST/(name+'.jsonl')
    payload=''.join(json.dumps(r,allow_nan=False,separators=(',',':'))+'\n' for r in decisions).encode()
    if check:assert path.read_bytes()==payload
    else:path.write_bytes(payload)
    print(name,len(decisions),'original hybrid score matrices reproduced exactly',flush=True)

if __name__=='__main__':
    DEST.mkdir(parents=True,exist_ok=True)
    for name in ('rapier','mujoco'):route(name,'--check' in sys.argv)
