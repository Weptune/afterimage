"""Paired warm timing on the same horizon-balanced, public subset as the original hybrid."""
import json
import sys
from time import perf_counter
import numpy as np
from protocol import EVIDENCE
from budget_live import Rollouts,live

OVERLAP='--overlap' in sys.argv
MODES=(('hybrid','parallel_adaptive','overlap_hybrid','overlap_adaptive','overlap_two') if OVERLAP else
       ('hybrid','two','adaptive','parallel_hybrid','parallel_adaptive','parallel_two','parallel_tight'))
SEED=21955
REPEATS=1 if OVERLAP else 2
REPORT=EVIDENCE/('budget-overlap.json' if OVERLAP else 'budget-timing.json')

def policy_key(m):return m.removeprefix('parallel_').removeprefix('overlap_')

def summarize(rows):
    results={}
    for engine in ('rapier','mujoco'):
        subset=[r for r in rows if r['engine']==engine]
        assert len(subset)==(56 if engine=='rapier' else 40)
        assert len(set(r['id'] for r in subset))==len(subset)
        by_world={}
        for i,r in enumerate(subset):
            by_world.setdefault(r['world'],[]).append(i)
            assert len(r['orders'])==REPEATS and all(set(order)==set(MODES) for order in r['orders'])
        assert all({subset[i]['seconds'] for i in ids}=={1.5,3,5,10} for ids in by_world.values())
        times={k:np.array([r['ms'][k] for r in subset]) for k in MODES}
        ix=np.array(list(by_world.values()))
        indices=ix[np.random.default_rng(SEED).integers(0,len(ix),size=(5000,len(ix)))].reshape(5000,-1)
        out={}
        for m,t in times.items():
            assert t.shape==(len(subset),REPEATS) and (t>0).all() and np.isfinite(t).all()
            summary=dict(medianMs=float(np.median(t)),meanMs=float(t.mean()),p90Ms=float(np.percentile(t,90)),
                second=sum(r['second'][m] for r in subset),episodes=len(subset),
                horizons={str(h):float(np.median([a for a,r in zip(t,subset) if r['seconds']==h]))
                          for h in (1.5,3,5,10)})
            controls=('hybrid','overlap_hybrid','overlap_two','parallel_adaptive') if OVERLAP else ('hybrid','parallel_hybrid','parallel_two')
            for base in controls:
                ref=times[base]
                ratio=t.mean()/ref.mean()
                samples=t.mean(1)[indices].mean(1)/ref.mean(1)[indices].mean(1)
                summary[base]=dict(meanRatio=float(ratio),pairedMedianMs=float(np.median(t-ref)),
                                   interval95=np.percentile(samples,[2.5,97.5]).tolist())
            out[m]=summary
        results[engine]=out
    return results

def profile(smoke):
    import torch
    from baselines import Motor,Rapier,weights,CACHE
    from build import filehash
    from budget_predictions import BUDGET
    from evaluate import read_submission
    from goal_profile import samples,predict
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    rng=np.random.default_rng(SEED)
    policies={policy_key(m) for m in MODES}
    expected={m:read_submission(BUDGET/(m+'.jsonl')) for m in policies}
    routes=json.loads((BUDGET/'routes.json').read_bytes())
    rows=[]
    for name in ('rapier','mujoco'):
        engine=Rapier() if name=='rapier' else Motor()
        manifest=json.loads((CACHE/name/'runs.json').read_bytes())
        workers=Rollouts(engine,name)
        try:
            def verify():
                assert all(not net.training and not any(p.requires_grad for p in net.parameters())
                           for net in engine.models.values())
                assert manifest['weights']=={k:weights(net.state_dict()) for k,net in engine.models.items()}
            verify()
            for j,(key,world,row) in enumerate(samples(name,manifest)):
                if smoke and j>=2:break
                token=row['id']
                record=dict(engine=name,world=key,id=token,seconds=row['packet']['seconds'],
                            orders=[],ms={m:[] for m in MODES},second={})
                def timed(m):
                    policy=policy_key(m)
                    torch.cuda.synchronize()
                    start=perf_counter()
                    if m in ('hybrid','two'):
                        scores,n=predict(engine,name,world,row,m)
                        second=n-1
                    else:
                        scores,second=live(engine,name,world,row,policy,workers if '_' in m else None,
                                           overlap=m.startswith('overlap_'))
                    torch.cuda.synchronize()
                    elapsed=1000*(perf_counter()-start)
                    np.testing.assert_array_equal(scores,expected[policy][token])
                    assert second==routes[token]['routes'][policy]
                    record['second'][m]=second
                    return elapsed
                if j==0:
                    for m in MODES:timed(m)
                for rep in range(REPEATS):
                    order=rng.permutation(MODES).tolist()
                    record['orders'].append(order)
                    for m in order:record['ms'][m].append(timed(m))
                rows.append(record)
                if j%4==3 or smoke:print(name,j+1,flush=True)
            verify()
        finally:
            workers.close()
            engine.close()
    if smoke:return
    output=dict(device=torch.cuda.get_device_name(),seed=SEED,split='development',repeats=REPEATS,
                submissions={m:filehash(BUDGET/(m+'.jsonl')) for m in sorted(policies)},
                summary=summarize(rows),rows=rows)
    REPORT.write_text(json.dumps(output,allow_nan=False,indent=2)+'\n')
    for engine,metrics in output['summary'].items():
        for m,record in metrics.items():
            print(engine,m,np.round([record[k] for k in ('medianMs','meanMs','p90Ms')],1))

def check():
    from budget_predictions import BUDGET
    from build import filehash
    report=json.loads(REPORT.read_bytes())
    assert report['summary']==summarize(report['rows'])
    assert report['submissions']=={m:filehash(BUDGET/(m+'.jsonl')) for m in report['submissions']}
    old=json.loads((EVIDENCE/'goal-timing.json').read_bytes())
    assert [r['id'] for r in old['rows']]==[r['id'] for r in report['rows']]
    print('Timing, sampled episodes and submission hashes verified.')

if __name__=='__main__':
    if '--check' in sys.argv:check()
    else:
        import torch
        with torch.inference_mode():profile('--smoke' in sys.argv)
