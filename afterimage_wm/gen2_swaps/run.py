"""Use the locked V2 factorial trainer and forecast implementation unchanged."""
import argparse
import gc
import gzip
import json
from pathlib import Path
from time import sleep
import torch

from ..gen2_factorial import train as pilot, forecast as replay
from ..gen2.runtime import Runtime
from ..gen2_data.loader import examples,BASE

ROOT=pilot.ROOT
DOC=ROOT/'docs/evidence/afterimage-gen2-swaps'
RUN=ROOT/'runs/gen2-swaps-v1'
PLAN=json.loads((DOC/'plan.json').read_bytes())
PANEL=json.loads((DOC/'panel.json').read_bytes())
CONTROL=PLAN['control']
sha=pilot.sha


def read(path):
    return json.loads(path.read_bytes())


def compressed(path,expected):
    assert sha(path)==expected
    with gzip.open(path,'rt') as f:
        return json.load(f)


def public():
    obj=compressed(RUN/'public.gz',PANEL['inputs'])
    rows=[]
    for q in sorted(obj['requests'],key=lambda r:r['world']):
        assert set(q)=={'id','calibration','frames','fps','world','actions'}
        assert set(q['calibration'])=={'plan','trajectory'}
        q['world']=obj['worlds'][q['world']]
        rows.append((q.pop('id'),q))
    assert len(set(k for k,_ in rows))==PANEL['count']==160
    return rows


@torch.no_grad()
def encode(queries):
    with Runtime('cpu') as rt:
        rows=[]
        for key,q in queries:
            if rt.world!=q['world']:
                rt.install(q['world'])
            rows.append((key,pilot.gpu((rt.s,*rt.observe(q['calibration'])))))
    return rows


def roster(law):
    patches=None
    if law!=CONTROL:
        record=read(DOC/(law+'.data.json'))
        assert record['law']==law and record['code']==PANEL['code'] and record['signature']==PANEL['signature']
        patches=compressed(RUN/(law+'.data.gz'),record['sha'])
        assert len(patches)==240
    counts={k:0 for k in [*PLAN['anchors'],law]}
    contexts=dict.fromkeys(counts,0)
    for idx,row in enumerate(examples('train',240,6,0)):
        if patches:
            patch=patches[idx]
            assert patch['index']==row['index']==idx and patch['geometry']==row['geometry']
            for change in patch['pairs']:
                pair=row['pairs'][change['slot']]
                where='primary' if pair['spec']['primary']==CONTROL else 'context'
                assert pair['spec'][where]==CONTROL
                for old,new in zip(pair['twins'],change['twins'],strict=True):
                    assert {k:v for k,v in old['params'].items() if k!=CONTROL}=={
                        k:v for k,v in new['params'].items() if k!=law}
                    assert law in new['params'] and CONTROL not in new['params']
                pair['twins']=change['twins']
                pair['spec'][where]=law
        for x in row['pairs']:
            counts[x['spec']['primary']]+=1
            if x['spec']['context']:
                contexts[x['spec']['context']]+=1
        yield pilot.gpu(pilot.data(row))
    assert set(counts.values())=={400} and set(contexts.values())=={80}


def hashes(law):
    paths=[Path(__file__),Path(pilot.__file__),Path(replay.__file__),DOC/'plan.json',DOC/'panel.json',
           ROOT/'afterimage_wm/gen2/model.py',ROOT/'afterimage_wm/gen2/scene.py',
           ROOT/'afterimage_wm/gen2_data/loader.py',ROOT/'afterimage_wm/gen2_scale/train.py',
           ROOT/'afterimage_wm/gen2/runtime.py',ROOT/'sandbox/pilot/gen2/solver.mjs',
           BASE/'train/d6p0/manifest.json',BASE/'valid/d6p0/manifest.json']
    if law!=CONTROL:
        paths.append(DOC/(law+'.data.json'))
    return {str(p.relative_to(ROOT)):sha(p) for p in paths}


def train(queries,seed,laws):
    # Redirect output globals only within this process, preserving the previous study.
    assert pilot.PLAN['updates']==PLAN['steps'] and pilot.PLAN['lr']==PLAN['lr']
    assert sha(Path(__file__).with_name('prepare.mjs'))==PANEL['code']
    pilot.DOC,pilot.RUN,pilot.SEED=DOC,RUN,seed
    pilot.PLAN={**pilot.PLAN,'passes':[1]}
    pilot.setup_training()
    assert '3050' in torch.cuda.get_device_name()
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        inputs=encode(queries)
        valid=[pilot.gpu(pilot.data(r)) for r in examples('valid',120,6,0)]
        for law in laws:
            if law!=CONTROL:
                for _ in range(300):
                    if (DOC/(law+'.data.json')).exists():
                        break
                    sleep(2)
            bank=f's{seed}_{law}_'
            sig=hashes(law)
            if all((DOC/f'{bank}w{w}r1.json').exists() for w in PLAN['widths']):
                for w in PLAN['widths']:
                    r=read(DOC/f'{bank}w{w}r1.json')
                    assert r['hashes']==sig and r['programs']==sha(RUN/f'{bank}w{w}r1.gz')
                continue
            print('Loading',law,flush=True)
            items=list(roster(law))
            assert len(items)==240
            for w in PLAN['widths']:
                pilot.run_width(w,bank,items,valid,inputs,sig)
                stream.synchronize()
                gc.collect()
            del items


def forecast(queries,seed,laws,watch):
    replay.DOC,replay.RUN=DOC,RUN
    replay.PUBLIC={'ids':sorted(k for k,_ in queries)}
    torch.set_num_threads(1)
    torch.manual_seed(31415)
    pending=[f's{seed}_{law}_w{w}r1' for law in laws for w in PLAN['widths']]
    with Runtime('cpu') as rt:
        rt.net.requires_grad_(False)
        replay.forecast(rt,queries,'analytic')
        while pending:
            for name in pending.copy():
                if (DOC/(name+'.json')).exists():
                    replay.forecast(rt,queries,name)
                    pending.remove(name)
            if not watch:
                break
            if pending:
                sleep(5)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['train','forecast'])
    parser.add_argument('--repeat',action='store_true')
    parser.add_argument('--watch',action='store_true')
    args=parser.parse_args()
    q=public()
    seed=PLAN['replicate' if args.repeat else 'seed']
    laws=read(DOC/'repeat.json')['laws'] if args.repeat else [CONTROL,*PLAN['candidates']]
    if args.stage=='train':
        train(q,seed,laws)
    else:
        forecast(q,seed,laws,args.watch)
