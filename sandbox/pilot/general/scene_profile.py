"""Isolate the original serialization, arena packing and physics costs for a single batch."""
import json
from statistics import median
from time import perf_counter
from subprocess import Popen, PIPE
from external_run import load_panel, setup, public
from external_sources import ROOT
from baselines import actor_world
from protocol import HERE, digest

def profile():
    panel=[w for w in load_panel() if w['engine']=='rapier']
    ordered=sorted(panel,key=lambda w:w['triangles'])
    samples=[]
    with Popen(['node','scene_worker.mjs'],cwd=HERE,text=True,stdin=PIPE,stdout=PIPE) as proc:
        try:
            # Small warm-up before the timed calls.
            for index in [None,0,7,9,11,12,13,14,15]:
                e=ordered[index or 0]
                rows=public(e)
                world=setup(None,e,rows)
                packet=rows[0]['packet']
                message=dict(op='reference',world=actor_world(world,packet),seconds=packet['seconds'],
                             plans=packet['candidates'][:4],correction=None)
                trials=[]
                for _ in range(3 if index is not None else 1):
                    a=perf_counter()
                    line=json.dumps(message,allow_nan=False,separators=(',',':'))
                    b=perf_counter()
                    proc.stdin.write(line+'\n')
                    proc.stdin.flush()
                    result=json.loads(proc.stdout.readline())
                    c=perf_counter()
                    if 'error' in result:raise RuntimeError(result['error'])
                    trial=dict(encode=1000*(b-a),total=1000*(c-a),**result['profile'])
                    trial['other']=1000*(c-b)-sum(result['profile'].values())
                    trials.append(trial)
                    assert len(result['paths'])==4
                if index is not None:
                    samples.append(dict(id=e['id'],triangles=e['triangles'],bytes=len(line),trials=trials,
                                        paths=digest(result['paths'])))
                    print(e['id'],{k:round(median(t[k] for t in trials),2) for k in trials[0]},flush=True)
        finally:proc.stdin.close()
    (ROOT/'scene-reference.json').write_text(json.dumps(samples,indent=2))

if __name__=='__main__':profile()
