"""Sensitivity to world family and scoring tolerance for the fixed, submitted decisions."""
from collections import defaultdict
import json
import sys
import numpy as np
from evaluate import read_submission,labels
from goal_predictions import DEST
from protocol import EVIDENCE
from baseline_report import paired

MODES=('hybrid','goal','two','twoGoal','trust','trustGoal','physics')
PAIRS=[(1,0),(2,0),(3,2),(4,0),(5,0),(5,4),(2,6)]
TOLERANCES=(.001,.01,.05)

def analyze(data):
    families=sorted(data)
    worlds=[np.array([np.mean(rows,axis=0) for _,rows in sorted(data[k].items())]) for k in families]
    assert all(len(group)==2 for group in worlds)
    means=np.array([g.mean(0) for g in worlds])
    out={}
    for i,j in PAIRS:
        diff=means[:,i]-means[:,j]
        changes={}
        for q,metric in enumerate(('top1','regret')):
            by=diff[:,q]
            changes[metric]=dict(family=dict(zip(families,by.tolist())),
                without={k:float(np.delete(by,n).mean()) for n,k in enumerate(families)},
                familyBootstrap=paired(means[:,i,q],means[:,j,q]))
        out[MODES[i]+'-'+MODES[j]]=changes
    return dict(informative=sum(len(rows) for g in data.values() for rows in g.values()),
        methods={k:dict(zip(('top1','regret'),row.tolist())) for k,row in zip(MODES,means.mean(0))},
        differences=out)

def main(check):
    pred=[read_submission(DEST/(m+'.jsonl')) for m in MODES]
    grouped=defaultdict(lambda:defaultdict(lambda:defaultdict(lambda:defaultdict(list))))
    for label in labels('development'):
        chosen=np.array([d.pop(label['id']).argmax(1) for d in pred]).T
        for c,idx in zip(np.asarray(label['cost']),chosen,strict=True):
            span=np.ptp(c)
            for tol in TOLERANCES:
                if span<=tol:continue
                acc=c[idx]<=c.min()+tol
                reg=(c[idx]-c.min())/span
                grouped[label['engine']][tol][label['family']][label['source']].append(np.stack([acc,reg],axis=1))
    assert all(not p for p in pred)
    results={engine:{str(tol):analyze(g) for tol,g in tests.items()} for engine,tests in grouped.items()}
    ref=json.loads((EVIDENCE/'goal-risk.json').read_bytes())
    for engine,panel in results.items():
        for m,v in panel['0.01']['methods'].items():
            for metric,val in v.items():
                np.testing.assert_allclose(val,ref['runs'][engine]['groups']['all'][m][metric],atol=1e-12)
        for tol,stats in sorted(panel.items()):
            print(engine,tol,stats['informative'])
            for tag in ('goal-hybrid','two-hybrid','twoGoal-two','trustGoal-trust','two-physics'):
                r=stats['differences'][tag]['top1']
                lo=min(r['without'].values())
                hi=max(r['without'].values())
                print(tag,np.round(100*np.array([r['familyBootstrap']['delta'],lo,hi]),3))
    dest=EVIDENCE/'goal-stability.json'
    if check:assert json.loads(dest.read_bytes())==results
    else:dest.write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')

if __name__=='__main__':main('--check' in sys.argv)
