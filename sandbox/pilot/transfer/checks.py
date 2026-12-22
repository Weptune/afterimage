"""Synthetic matrix checks. These do not require checkpoints or any test trials."""
from dataset import SEEDS, provenance, records
from report import describe


def main():
    for source in ('mujoco','rapier','mixed'):
        for seed in SEEDS:
            p=provenance(source,seed)
            assert set(p['data']['train'])==({'mujoco','rapier'} if source=='mixed' else {source})
            rows=records(source,'train',seed)
            assert len(rows)==384
    for target in ('mujoco','rapier','triangles'):
        other='rapier' if target=='mujoco' else 'mujoco'
        def fixture(i,method,seed):
            ok=i<4 if method!=other else 2<=i<8
            return dict(method=method,seed=seed,first=int(ok),ms=3 if method==other else 2,
                        probes=0 if method=='guided' else 7)
        rows=[dict(id=i,arm=target,kind=k,trials=[fixture(i,m,s) for s in SEEDS
                   for m in ('initial','mujoco','rapier','guided','uniform','mixed')])
              for i in range(8) for k in ('hit','near','push')]
        out=describe(rows,True)
        assert out['otherSource']==other
        result=out['comparisons'][other+'-initial']
        assert result['gained']==36 and result['lost']==18
        assert result['worlds']==8 and result['difference']==[25.,1.]
        assert result['interval95'][1]==[1.,1.]
        assert out['comparisons']['mixed-initial']['difference']==[0.,0.]
        assert out['methods'][other]['solvedByTotalSearchCalls'][8]==54
    print('Passed source isolation, seed balance, paired gains, losses and cluster tests.')


if __name__=='__main__':
    main()
