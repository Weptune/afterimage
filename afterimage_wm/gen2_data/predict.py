"""Run only the existing training-free V2 baseline on a public panel."""
import argparse
import json
from pathlib import Path
import torch
from ..gen2.runtime import Runtime
from .loader import requests,BASE


@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=BASE)
    parser.add_argument('--split',choices=('pilot','test'),default='pilot')
    parser.add_argument('--device',default='cuda')
    cfg=parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(31415)
    dest=cfg.root/cfg.split/'analytic.jsonl'
    tmp=dest.with_suffix('.partial')
    if dest.exists():
        raise FileExistsError(dest)
    with Runtime(cfg.device) as session,tmp.open('w',newline='\n') as f:
        session.net.requires_grad_(False)
        for i,(key,q) in enumerate(requests(cfg.split,root=cfg.root),1):
            paths=session.forecast(q,prior=True,select=True)
            f.write(json.dumps(dict(id=key,paths=paths),allow_nan=False,separators=(',',':'))+'\n')
            if i%100==0:
                print(i,'forecasts',flush=True)
    tmp.rename(dest)
    print(i,'requests scored by frozen analytic baseline')


if __name__=='__main__':
    main()
