"""Reproduce one frozen study arm and retain its exact FP32 state for inference."""
from pathlib import Path
import hashlib
import json
import torch

ROOT=Path(__file__).resolve().parents[2]
OUTPUT=ROOT/'runs/gen2-live'
PATH=OUTPUT/'v2-5m.pt'
REPORT=json.loads((ROOT/'docs/evidence/afterimage-gen2-factorial/d24p0w384r5.json').read_bytes())


def digest(state):
    h=hashlib.sha256()
    for v in state.values():
        h.update(v.detach().cpu().contiguous().numpy())
    return h.hexdigest()


def main():
    from ..gen2_factorial import train as old
    from ..gen2_data.loader import examples
    OUTPUT.mkdir(exist_ok=True,parents=True)
    if PATH.exists():
        if digest(torch.load(PATH,map_location='cpu',weights_only=True))!=REPORT['weights']:
            raise ValueError('Checkpoint mismatch')
        print('Already verified',PATH)
        return
    for path,expected in REPORT['hashes'].items():
        assert old.sha(ROOT/path)==expected,path
    def retain(name,net,queries):
        state=net.state_dict()
        h=digest(state)
        if h!=REPORT['weights']:
            raise ValueError('Study reproduction failed. No checkpoint installed.')
        tmp=PATH.with_suffix('.partial')
        torch.save(state,tmp)
        assert digest(torch.load(tmp,map_location='cpu',weights_only=True))==h
        tmp.replace(PATH)
        print('Verified',h,flush=True)
        return h,old.sha(PATH)
    old.RUN=old.DOC=OUTPUT
    old.PLAN={**old.PLAN,'passes':[5]}
    old.export=retain
    old.setup_training()
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        train=[old.gpu(old.data(x)) for x in examples('train',240,24,0,5)]
        valid=[old.gpu(old.data(x)) for x in examples('valid',120,24,0)]
        old.run_width(384,'restore',train,valid,[],REPORT['hashes'])
        stream.synchronize()


if __name__=='__main__':
    main()
