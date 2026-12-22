"""Recover the original hybrid's exact demonstration replays. Development only."""
import gzip
import json
import sys
from time import sleep
import torch
from baselines import CACHE,PUBLIC,Motor,Rapier,calibrate,weights
from protocol import OUT
from build import lines,put,filehash

@torch.inference_mode()
def replay(name,check=False):
    assert name in ('rapier','mujoco')
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    root=OUT/'goal-replay'/name
    root.mkdir(parents=True,exist_ok=True)
    base=CACHE/name
    prior=json.loads((base/'runs.json').read_bytes())
    engine=Rapier() if name=='rapier' else Motor()
    def verify():
        assert all(not net.training and not any(p.requires_grad for p in net.parameters())
                   for net in engine.models.values())
        assert prior['weights']=={key:weights(net.state_dict()) for key,net in engine.models.items()}
    files={}
    try:
        verify()
        for key,(source,forecasts) in prior['files'].items():
            path=root/(key+'.gz')
            assert source==filehash(PUBLIC/path.name) and forecasts==filehash(base/path.name)
            inputs=lines(PUBLIC/path.name)
            world=next(inputs)
            saved=lines(base/path.name)
            def rows():
                for row,old in zip(inputs,saved,strict=True):
                    cross={}
                    _,losses,replays,_=calibrate(engine,world,row,cross)
                    assert old['id']==row['id'] and losses==old['losses']
                    yield dict(id=row['id'],losses=losses,replays=replays,cross=cross)
            if check:
                assert next(rows())==next(lines(path))
            elif '--resume' in sys.argv and path.is_file():
                for r,old in zip(lines(path),saved,strict=True):
                    assert 'cross' in r and r['id']==old['id'] and r['losses']==old['losses']
            else:
                temp=path.with_suffix('.tmp')
                with gzip.GzipFile(temp,'wb',mtime=0,compresslevel=2) as f:
                    for r in rows():put(f,r)
                for retry in range(10):
                    try:
                        temp.replace(path)
                        break
                    except PermissionError:
                        if retry==9:raise
                        sleep(.25)
            files[key]=filehash(path)
            print(name,len(files),key[:8],flush=True)
        verify()
    finally:engine.close()
    meta=root/'replay.json'
    manifest=dict(files=files,weights=prior['weights'])
    if check:assert manifest==json.loads(meta.read_bytes())
    else:meta.write_text(json.dumps(manifest,indent=2))

if __name__=='__main__':replay(sys.argv[1],'--check' in sys.argv)
