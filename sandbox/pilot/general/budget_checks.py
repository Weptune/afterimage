"""Lazy dispatch, tie-breaking, menu order and exact skip tests, without a GPU."""
import numpy as np
from adaptive_budget import ARMS,Pair,calibrations,decide,combine,plan

def check():
    rng=np.random.default_rng(41)
    def sample(x):
        return [dict(frames=[[[0.,0.,0.]],[[x,0.,0.]]])]*2
    demos=dict(zip(ARMS,[sample(.1),sample(.2),sample(1.)]))
    pair=calibrations(dict(zip(ARMS,[.1,.2,1.])),demos)
    assert (pair.first,pair.second)==ARMS[:2] and pair.ratio==.5
    assert np.isclose(pair.separation,.1)
    def forbidden():raise AssertionError('Unexpected extra simulation')
    clear=np.array([[1.,0.,0.]])
    assert not decide(pair,clear,forbidden)[1].any()
    close=np.array([[1.,.99,0.]])
    calls=[]
    other=np.array([[.1,1.,0.]])
    def ask():
        calls.append(1)
        return np.vstack([other,other])
    scores,mask=decide(pair,np.vstack([clear,close]),ask)
    assert calls==[1] and mask.tolist()==[False,True]
    np.testing.assert_array_equal(scores,np.vstack([clear,other]))
    tied=calibrations(dict.fromkeys(ARMS,0.),dict.fromkeys(ARMS,sample(0.)))
    assert tied.first=='nominal' and tied.second=='analytic'
    assert not decide(tied,close,forbidden)[1].any()
    assert plan(pair,np.ones_like(close),'certified').all()
    np.testing.assert_array_equal(combine(tied,clear,clear[:,::-1]),clear)
    # Random inputs stress mixed batches, scaling, physically flat menus and ties.
    for _ in range(300):
        a,b=rng.normal(size=(2,11,12))
        a[0]*=.0001
        b[1]=0.
        weights=np.sort(rng.random(2))[::-1]
        p=Pair('analytic','frozen',weights/weights.sum(),.02)
        full=combine(p,a,b)
        uncertain=plan(p,a,'certified')
        np.testing.assert_array_equal(full[~uncertain],a[~uncertain])
        np.testing.assert_array_equal(decide(p,a,lambda:b,'certified')[0],full)
        perm=rng.permutation(12)
        np.testing.assert_array_equal(combine(p,a[:,perm],b[:,perm]),full[:,perm])
        assert np.array_equal(plan(p,a,'adaptive'),plan(p,a[:,perm],'adaptive'))
    print('Budget dispatch and 3,300 randomized goal checks passed.')

if __name__=='__main__':check()
