"""Design checks only. Do not fit, select or run a model against final answers."""
from evaluate import labels
import json
import sys
from collections import Counter,defaultdict
import numpy as np
from protocol import EVIDENCE, GOALS, SPLITS

def inspect(split):
    cells=defaultdict(Counter)
    worlds=defaultdict(set)
    families=defaultdict(set)
    last={}
    groups=Counter()
    for r in labels(split):
        costs=np.array(r['cost'])
        assert len(r['rules'])==len(costs) and np.isfinite(costs).all()
        pair=(r['source'],r['start'],r['mechanism'])
        if r['twin']==0:
            assert pair not in last
            last[pair]=costs
        else:
            before=last.pop(pair)
            groups['pairedEpisodes']+=1
            groups['anyCostChange']+=int(np.max(abs(before-costs))>.01)
            a=before<=before.min(1,keepdims=True)+.01
            b=costs<=costs.min(1,keepdims=True)+.01
            groups['conflictingOptimum']+=int((~(a&b).any(1)).any())
        for k,c in zip(r['rules'],costs):
            scope=r['engine']+'/'+r['environment']+'/'+r['mechanism']+'/'+('known' if k in GOALS[0] else 'new')
            for cell in ['overall',scope,'goal/'+k,'family/'+r['family']]:
                row=cells[cell]
                row['total']+=1
                if c.max()-c.min()>.01:
                    row['informative']+=1
                    row['uniqueBest']+=int(np.sum(c<=c.min()+.01)==1)
                    worlds[cell].add(r['source'])
                    families[cell].add(r['family'])
                else:
                    row['tied']+=1
    assert not last
    return dict(pairs=dict(groups),cells={k:dict(total=v['total'],informative=v['informative'],
        tied=v['tied'],uniqueBest=v['uniqueBest'],worlds=len(worlds[k]),families=len(families[k]))
        for k,v in sorted(cells.items())})

if __name__=='__main__':
    result={s:inspect(s) for s in SPLITS}
    for k,v in result.items():
        print(k,v['pairs'],v['cells']['overall'])
    for k,v in result['final']['cells'].items():
        if not k.startswith('family/'):print(k,v['informative'],v['total'],v['worlds'])
    path=EVIDENCE/'coverage.json'
    if '--check' in sys.argv:assert json.loads(path.read_bytes())==result
    else:path.write_text(json.dumps(result,indent=2)+'\n')
