"""Validation-triggered single-seed learning rate check, isolated from the fixed comparison."""
from pathlib import Path
import json
import torch

from . import train

DOC=train.DOC
RUN=train.RUN
CONFIG=json.loads((DOC/'rate-plan.json').read_bytes())
WIDTH=CONFIG['width']
SEED=CONFIG['seed']
NAME=f'w{WIDTH}s{SEED}'


def main():
    original=json.loads((DOC/(NAME+'.json')).read_bytes())
    if sum(original['history'][-1]['valid'][:5])<=.6:
        print('No additional check needed')
        return
    hashes=train.lock()
    hashes.update({str(p.relative_to(train.ROOT)):train.sha(p)
                   for p in [Path(__file__),DOC/'rate-plan.json',DOC/(NAME+'.json')]})
    # Separate process with its own output roots. Only the schedule amplitude changes.
    train.DOC=DOC/'rate'
    train.RUN=RUN/'rate'
    train.DOC.mkdir(exist_ok=True)
    train.RUN.mkdir(exist_ok=True)
    train.PLAN=dict(train.PLAN,peakLR=CONFIG['peakLR'])
    train.setup()
    torch.manual_seed(train.PLAN['orderSeed'])
    data,valid=train.dataset('train'),train.dataset('valid')
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        train.run_seed(WIDTH,SEED,data,valid,hashes)
        stream.synchronize()


if __name__=='__main__':
    main()
