"""Roll out the untrained physical prior on public development requests."""
import json
from collections import Counter
from time import perf_counter
from statistics import median
import torch
from .runtime import Runtime, public, OUTPUT, DOC

@torch.inference_mode()
def main():
    torch.manual_seed(31415)
    OUTPUT.mkdir(exist_ok=True)
    count = 0
    elapsed, choices = [],Counter()
    with Runtime() as session, (OUTPUT/'prior.jsonl').open('w') as f, (OUTPUT/'selected.jsonl').open('w') as g:
        for key,q in public('dev'):
            paths = session.forecast(q)
            print(json.dumps(dict(id=key,paths=paths),allow_nan=False,separators=(',',':')),file=f)
            start = perf_counter()
            selected = session.forecast(q,select=True)
            elapsed.append(1000*(perf_counter()-start))
            choices[session.choice] += 1
            print(json.dumps(dict(id=key,paths=selected),allow_nan=False,separators=(',',':')),file=g)
            count += 1
    stats = dict(choices=choices,warmMedianMs=median(elapsed),requests=count)
    (DOC/'selection.json').write_text(json.dumps(stats,indent=2)+'\n')
    print(stats)
    print(count,'dev requests, no training')

if __name__ == '__main__':
    main()
