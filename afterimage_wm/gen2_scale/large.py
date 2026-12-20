"""Separate single-seed consumer-GPU stress test using the original training loop."""
import json
import torch
from .train import DOC, PLAN, dataset, lock, run_seed, setup

EXTRA=json.loads((DOC/'large-plan.json').read_bytes())


def main():
    setup()
    hashes=lock()
    torch.manual_seed(PLAN['orderSeed'])
    train,valid=dataset('train'),dataset('valid')
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run_seed(EXTRA['width'],EXTRA['seed'],train,valid,hashes)
        stream.synchronize()


if __name__=='__main__':
    main()
