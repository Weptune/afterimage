"""Check raw frame and contact identity independently of the planner's scores."""
from subprocess import PIPE,Popen
import json
from time import perf_counter

from baselines import actor_world
from external_run import public, setup, load_panel, ROOT
from protocol import HERE, digest
from scene_cache import prepare_scene, encode, CachedPlanner


def request(world, packet, revision, correction=None):
    state=actor_world(world,packet)
    reset=[{k:b[k] for k in ('pos','rot','vel','spin')} for b in state['bodies'] if b['dynamic']]
    return dict(op='run',revision=revision,reset=reset,plans=packet['candidates'][:4],
                seconds=packet['seconds'],correction=correction)


def parity():
    panel={w['id']:w for w in load_panel() if w['engine']=='rapier'}
    reference=json.loads((ROOT/'scene-reference.json').read_bytes())
    measurements=[]
    with Popen(['node','scene_worker.mjs'],cwd=HERE,stdin=PIPE,stdout=PIPE) as proc:
        def rpc(message):
            return CachedPlanner.exchange(proc,encode(message))
        def rejects(message):
            try:
                rpc(message)
            except RuntimeError as exc:
                assert 'Missing or stale scene' in str(exc)
                return
            raise AssertionError('Stale revision was accepted')
        try:
            rejects(dict(op='run',revision=0))
            for i,r in enumerate(reference,1):
                e=panel[r['id']]
                rows=public(e)
                world=setup(None,e,rows)
                _,payload=prepare_scene(world)
                rpc(dict(op='register',revision=i,world=payload))
                rejects(dict(op='run',revision=i-1))
                packet=rows[0]['packet']
                q=request(world,packet,i)
                if i==1:rpc(q)
                trials=[]
                for _ in range(3):
                    t=perf_counter()
                    line=encode(q)
                    duration=1000*(perf_counter()-t)
                    result=CachedPlanner.exchange(proc,line)
                    total=1000*(perf_counter()-t)
                    assert digest(result['paths'])==r['paths']
                    trials.append(dict(result['profile'],encode=duration,total=total))
                # Reversing execution order must preserve all trajectories.
                assert rpc(dict(q,plans=q['plans'][::-1]))['paths']==result['paths'][::-1]
                measurements.append(dict(id=e['id'],trials=trials,paths=r['paths']))
                if i==1:
                    # A different reset, material parameters, gravity, and nonzero field.
                    alternate=rows[6]['packet']
                    state=actor_world(world,alternate)
                    rules=[dict(mass=.85,friction=.7,bounce=.3,bias=[.1,0,.2,0,0,.2],
                                left=[[0]*14]*16,right=[[0]*16]*6) for b in state['bodies'] if b['dynamic']]
                    other=request(world,alternate,i,dict(gravity=8.25,rules=rules))
                    expected=rpc(dict(other,op='reference',world=state))['paths']
                    assert rpc(other)['paths']==expected
                    assert rpc(q)['paths']==result['paths']
                print(e['id'],'positions, contacts, reordered plans OK',flush=True)
        finally:
            proc.stdin.close()
    (ROOT/'scene-parity.json').write_text(json.dumps(measurements,indent=2))


if __name__=='__main__':
    parity()
