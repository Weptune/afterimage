"""Integrity, symmetry, leakage and score-contract tests. No training."""
import tempfile
import numpy as np
from collections import Counter
from protocol import GOALS, SPLITS, OUT, Path
from evaluate import evaluate, predict, dry_run, read_submission, quality
from build import verify, lines, encode
from afterimage_wm.gen2.physical import RULES, GOALS as VOCAB

def audit():
    assert set(RULES)==set(sum(GOALS,[]))==set(VOCAB)
    for split in [*SPLITS,'imports']:
        m=verify(split)
        counts=Counter()
        for key,*_ in m['worlds']:
            stream=lines(OUT/'public'/split/(key+'.gz'))
            world=next(stream)
            private=lines(OUT/'private'/split/(key+'.gz'))
            for item,label in zip(stream,private,strict=True):
                assert item['id']==label['id']
                packet=item['packet']
                assert [g['kind'] for g in packet['goals']]==label['rules']
                x=encode(world,packet)
                assert x['states'].shape[1]==packet['seconds']*12+1
                assert x['states'].shape[-1]==13 and x['actions'].shape==(12,3,5)
                assert x['probes'].shape==(2,3,5) and len(x['goals'])==len(label['cost'])
                assert np.array_equal(x['relative'][...,:6],-x['relative'].swapaxes(2,3)[...,:6])
                if label['engine']=='rapier':
                    assert len(x['surfaceVertices']) and x['surfaceTriangles'].max()<len(x['surfaceVertices'])
                if label['engine']=='mujoco':
                    assert len(x['drives']) and len(x['links'])
                counts['episodes']+=1
                counts['requests']+=len(x['goals'])
                if counts['episodes']==1:
                    for bad in [dict(packet,tests=[]),dict(packet,source='a'),dict(packet,cost=[1])]:
                        try:encode(world,bad)
                        except ValueError:pass
                        else:raise AssertionError('Accepted private metadata')
        assert all(m['summary'][k]==v for k,v in counts.items())
        print(split,counts,flush=True)
    assert quality(np.ones(12),np.zeros(12)) is None
    assert quality(np.arange(12),-np.arange(12))[:3]==[1.,1.,0.]
    assert quality(np.arange(12),np.arange(12))[:3]==[0.,0.,1.]
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'dry.jsonl'
        predict(OUT/'public'/'development',dry_run,path)
        report=evaluate('development',[path,path])
        assert report['groups']['overall']['conflictingPairs']>0
        assert report['groups']['overall']['switchAndBothCorrectRates']==[[0.,0.],[0.,0.]]
        assert all(g.get('firstMinusSecond',[0]*4)==[0]*4 for g in report['groups'].values())
        assert report['groups']['overall']['requests']==verify('development')['summary']['requests']
        with path.open('a') as f:f.write(path.read_text().splitlines()[0]+'\n')
        try:read_submission(path)
        except AssertionError:pass
        else:raise AssertionError('Duplicate prediction accepted')
    print('All observation and paired evaluator checks passed.')

if __name__=='__main__':audit()
