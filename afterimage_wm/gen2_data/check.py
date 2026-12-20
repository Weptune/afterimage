"""No training. Check traversal, public isolation and the V2 conditioning interface."""
import argparse
from itertools import islice
import json
from pathlib import Path
import tempfile

import torch

from .loader import BASE, examples, requests, draws, tensors, shard
from ..gen2.model import WorldModelV2,field


def rejected(it):
    try:
        next(it)
    except (ValueError,KeyError):
        return
    raise AssertionError('Expected invalid input to be rejected')


@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=BASE)
    args=parser.parse_args()
    root=args.root
    torch.manual_seed(31415)
    torch.set_num_threads(2)
    design=json.loads((root/'matrix.json').read_bytes())
    model=WorldModelV2().requires_grad_(False).eval()
    families=set()
    assert design['volumes'][0]==240
    schedules=[]
    for d in [6,12,24]:
        job=next(j for j in design['jobs'] if j['d']==d and j['p']==0 and j['layouts']==240 and j['passes']==1)
        schedule=[(r['source'],r['pass']) for r in islice(draws(job,root=root),240)]
        assert len(set(schedule))==240
        schedules.append(schedule)
        for row in islice(examples('valid',120,d,root=root),5):
            families.add(row['family'])
            scene,x,y=tensors(row)
            assert set(x)=={'observed','reference','commands'}
            assert x['commands'].shape==x['observed'].shape==x['reference'].shape==(20,18,len(scene.moving),3)
            assert y['actor_endpoints'].shape==(20,8,3)
            assert y['actor_field'].shape==(20,18,6)
            assert y['query_commands'].shape==(20,8,18,len(scene.moving),3)
            for t in [*x.values(),*y.values()]:
                assert t.isfinite().all() and not t.requires_grad
            for t in [x['commands'],x['reference'],y['actor_states'],y['query_commands']]:
                assert torch.equal(t[::2],t[1::2])
            prepared=model.prepare(scene)
            for i in range(20):
                prog=model.condition(scene,prepared,x['observed'][i],x['reference'][i],x['commands'][i])
                state=y['actor_states'][i]
                p,v,w=[v[:,None].expand(-1,len(scene.moving),-1) for v in state.unbind(1)]
                acc,tau=field(prog,scene.start,p,v,w)
                assert torch.cat([acc[:,0],tau[:,0]],-1).shape==y['actor_field'][i].shape
                assert torch.isfinite(acc).all() and torch.isfinite(tau).all()
    assert len(families)==5 and schedules[0]==schedules[1]==schedules[2]
    single=[r['source'] for r in examples('train',240,root=root)]
    repeated=[(r['source'],r['pass']) for r in examples('train',240,passes=2,root=root)]
    assert repeated==[(s,i) for i in range(2) for s in single]
    assert [r['source'] for r in examples('train',120,root=root)]==single[:120]
    assert len(set(single))==240
    assert all(set(q)=={'world','calibration','fps','frames','actions'} for _,q in requests(root=root))
    rejected(examples('pilot',120,root=root))
    rejected(requests('train',root=root))
    rejected(examples('train',121,root=root))
    rejected(draws(dict(job,updates=1),root=root))
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'data.gz'
        path.write_bytes(b'changed')
        rejected(shard(path.parent,{'files':{path.name:{'sha256':'invalid'}}},path.name))
    print('PASS: 300 frozen conditioning calls, 5 families, 3 matched schedules, nested layout and repeated pushes, split and integrity guards.')


if __name__=='__main__':
    main()
