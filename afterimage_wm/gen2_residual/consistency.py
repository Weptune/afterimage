"""Count paired gains or losses shared across all initialization seeds."""
from pathlib import Path
import json

ROOT=Path(__file__).resolve().parents[2]
DOC=ROOT/'docs/evidence/afterimage-gen2-residual'
seeds=json.loads((DOC/'plan.json').read_bytes())['seeds']
rows=[json.loads(line) for line in (ROOT/'runs/gen2-residual-v1/pairScores.jsonl').read_bytes().splitlines()]


def contrast(data,a,b):
    def win(row,arm,seed):
        key=arm if arm=='analytic' else arm+str(seed)
        return row['scores'][key]['both']
    counts={key:0 for key in ['gainAll','lossAll','tieAll','split','partialGain','partialLoss']}
    for row in data:
        diff=[win(row,a,s)-win(row,b,s) for s in seeds]
        lo,hi=min(diff),max(diff)
        if lo==hi:
            key={0:'tieAll',1:'gainAll',-1:'lossAll'}[lo]
        else:
            key='split' if lo<0<hi else 'partialGain' if hi>0 else 'partialLoss'
        counts[key]+=1
    return counts


results={}
for cell in ['all','both','new-world','new-law','familiar']:
    subset=[r for r in rows if r['goal'] and (cell=='all' or r['cell']==cell)]
    results[cell]={'goals':len(subset),'residualVsAnalytic':contrast(subset,'residual','analytic'),
                   'cfVsAnalytic':contrast(subset,'counterfactual','analytic'),
                   'cfVsResidual':contrast(subset,'counterfactual','residual')}
(DOC/'consistency.json').write_text(json.dumps(results,indent=2)+'\n')
print(results['both'])
