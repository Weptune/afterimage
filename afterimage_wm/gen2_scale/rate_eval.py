"""Reuse the full-size inference pipeline for the validation-triggered rate control."""
import json
from pathlib import Path
import sys

from . import evaluate
from .rate import NAME, SEED, WIDTH, RUN, DOC, CONFIG
from .train import sha


def check_file(width,seed):
    assert (width,seed)==(WIDTH,SEED)
    ckpt=RUN/'rate'/(NAME+'.pt')
    meta=json.loads((DOC/'rate'/(NAME+'.json')).read_bytes())
    assert meta['plan']['peakLR']==CONFIG['peakLR'] and sha(ckpt)==meta['weights']
    for path,h in meta['hashes'].items():
        assert sha(evaluate.ROOT/path)==h
    return ckpt


if __name__=='__main__':
    # Only redirect the large-model checkpoint and its output directory.
    evaluate.checkpoint=check_file
    evaluate.RUN=RUN/'rate'
    evaluate.DOC=DOC/'rate'
    sys.argv=['evaluate','large']
    evaluate.main()
