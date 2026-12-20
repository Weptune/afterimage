"""Independent action-choice and endpoint audit of the saved Rapier predictions."""
import json
from math import dist, isclose
from pathlib import Path
from statistics import mean

ROOT=Path(__file__).resolve().parents[2]
DOC=ROOT/'docs/evidence/afterimage-gen2-residual'
BASE=ROOT/'sandbox/test-output/gen2-residual-v1'


def lines(file):
    with file.open(encoding='utf8') as stream:
        for line in stream:
            yield json.loads(line)


def endpoint(paths):
    return [path[-1][0] for path in paths]


def main():
    results=json.loads((DOC/'results.json').read_bytes())
    summaries={'all':results['all'],**results['cells']}
    pairs=list(lines(BASE/'test/answers.jsonl'))
    for name in results['all']['runs']:
        predictions={r['id']:endpoint(r['paths']) for r in lines(BASE/(name+'.jsonl'))}
        assert len(predictions)==2*len(pairs)
        for key,summary in summaries.items():
            wins=same=top2=swap=goals=0
            errors=[]
            for pair in pairs:
                if key!='all' and pair['spec']['cell']!=key:
                    continue
                pred=[predictions[k] for k in pair['ids']]
                for guess,true in zip(pred,pair['truth'],strict=True):
                    errors.extend(dist(a,b) for a,b in zip(guess,endpoint(true),strict=True))
                goal=pair['checks']['goal']
                if goal is None:
                    continue
                goals+=1
                orders=[sorted(range(8),key=lambda i:dist(xs[i],goal['center'])) for xs in pred]
                left,right=map(set,goal['wins'])
                assert left.isdisjoint(right)
                a,b=orders
                wins+=int(a[0] in left and b[0] in right)
                same+=int(a[0]==b[0])
                top2+=int(bool(left.intersection(a[:2]) and right.intersection(b[:2])))
                swap+=int(a[0] in right and b[0] in left)
            assert goals==summary['goals']
            score=summary['runs'][name]
            for field,expected in [('both',wins/goals),('same',same/goals),('top2',top2/goals),
                                   ('swap',swap/goals),('fde',mean(errors))]:
                assert isclose(score[field],expected,abs_tol=1.e-9),(key,name,field)
    print('Independent endpoint, ranking, swap and paired goal checks passed for all seven runs and four cells.')


if __name__=='__main__':
    main()
