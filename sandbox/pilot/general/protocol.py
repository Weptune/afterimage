"""Independent scene, mechanism and goal partitions. No model imports."""
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
OUT=ROOT/'sandbox/test-output/general-v1'
EVIDENCE=ROOT/'docs/evidence/afterimage-general'
VERSION='general-v1'
FAMILIES={
 'rapier':[['chute','slalom','relay','spinner','traffic'],['seesaw','fork'],['gate','cradle','pallet','interceptor','bridge']],
 'mujoco':[['sled','arm','spring_pair','pendulum'],['cart_pole'],['telescope','suspended_load']]}
LAWS={
 'rapier':[['gravity','bounce','mass','wind','drag','friction','rail','belt','driveTorque','updraft'],
           ['tether','shear','quadraticDrag'],['vortex','buoyancy','magnet','governor','bungee','speedLift']],
 'mujoco':[['motor','position'],['velocity'],['filter']]}
GOALS=[['reach','travel','rise','brake','waypoint','impact'],
       ['midpoint','avoid','return','settle','transfer'],
       ['track','intercept','detour','hold','sequence','relay']]
SPLITS=['reference','development','final']
def digest(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def seed(x):
    return int(digest(x)[:8],16)

def schedule(split,engine,start,index):
    tier=SPLITS.index(split)
    base,dev,novel=LAWS[engine]
    j=(start+index)%len(base)
    result={'known':[base[j]]}
    if tier:
        new=(dev,novel)[tier-1]
        result['novel']=[new[(start+index)%len(new)]]
    if engine=='rapier':
        # Cross strengths of individual mechanisms with never-fitted pairs.
        result['combination']=[base[j],base[(j+(1,2,5)[tier])%len(base)]]
    return result

def jobs(split):
    if split=='imports':
        for i in range(23):
            yield dict(source=f'{VERSION}/imports/{i}',engine='imports',split=split,index=i,tier=2)
        return
    tier=SPLITS.index(split)
    for engine,groups in FAMILIES.items():
        for family in groups[0]+(groups[tier] if tier else []):
            for index in range([2,2,7][tier]):
                source=f'{VERSION}/{split}/{engine}/{family}/{index}'
                yield dict(source=source,engine=engine,family=family,split=split,index=index,tier=tier,
                    unfamiliar=family not in groups[0],seconds=[1.5,3,1.5,1.5,5,1.5,3,1.5,1.5,10],
                    starts=[schedule(split,engine,s,index) for s in range(10)])

def validate():
    for groups in [*FAMILIES.values(),*LAWS.values(),GOALS]:
        assert len(set(sum(groups,[])))==sum(map(len,groups))
    pairs=[{tuple(sorted(schedule(split,'rapier',i,0)['combination'])) for i in range(10)} for split in SPLITS]
    assert len(set.union(*pairs))==sum(map(len,pairs))
    assert len(list(jobs('final')))>=100
    for split in SPLITS:
        for job in jobs(split):
            for spec in job['starts']:
                assert set(spec['known'])<=set(LAWS[job['engine']][0])
                if split!='reference':
                    assert set(spec['novel'])<=set(LAWS[job['engine']][job['tier']])
