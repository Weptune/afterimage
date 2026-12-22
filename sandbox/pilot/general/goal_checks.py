"""Unit checks for time, identity, missing contacts, decision direction, and ties."""
import numpy as np
from goal_select import contacts,timing,measure,select,ARMS

def check():
    tests=dict(contacts=[[90,0,1,1],[20,1,2,1],[30,2,1,0],[60,1,2,1],[5,3,0,1]])
    assert contacts(tests,[1,2,3],True)=={2:20}
    assert contacts(tests,[1,2,3],False)=={2:20,0:90}
    assert timing({}, {},120)==0 and timing({1:120},{},120)==1
    assert timing({2:20},{2:80},120)==.5 and timing({2:20},{1:20},120)==1
    goals=[dict(kind=k,a=[0.,0.,0.],b=[1.,0.,0.],radius=.1) for k in
           ('reach','brake','settle','impact','transfer','waypoint')]
    frames=np.zeros((13,2,3))
    def trace(x,t):
        return dict(frames=x.tolist(),contacts=[[t,1,2,1]])
    truth=[trace(frames,60)]*2
    x=frames.copy()
    x[-1,0,0]=.5
    replays=dict(nominal=[trace(x,90)]*2,analytic=truth,frozen=[trace(x,60)]*2)
    e=measure(truth,replays,[1,2],1,goals)
    for k,v in [('endpoint',.5),('brake',6.),('settle',2.),('contact',.25)]:
        np.testing.assert_allclose(e[k][0],v)
        np.testing.assert_allclose(e[k][1],0.)
    assert e['cost'][0,0,0]==.5
    # Force different winners for the same replay and check that ties retain the hybrid.
    e['hybrid'][:]=np.array([[1.],[1.1],[1.2]])
    losses=dict(zip(ARMS,e['hybrid'][:,0]))
    e['endpoint'][:]=[[2,2],[0,0],[3,3]]
    e['brake'][:]=[[2,2],[3,3],[0,0]]
    e['settle'][:]=[[2,2],[0,0],[3,3]]
    e['contact'][:]=0.
    assert e['mismatch'].sum()==0
    e['mismatch'][0,0]=1
    e['mismatch'][:,1]=1
    selected=select(e,losses,goals,e)
    assert selected['pair']==[1,0,0,0,0,0]
    assert selected['goal']==[1,2,1,0,0,0] and selected['hybrid']==[0]*6
    assert selected['unanimous']==selected['goal']
    e['endpoint'][1]=[0,2.1]
    refined=select(e,losses,goals,e)
    assert refined['goal'][0]==1 and refined['unanimous'][0]==0
    rev={k:v[...,::-1] if k not in ('mismatch','margin') else v for k,v in e.items()}
    assert select(rev,losses,goals,rev)==refined
    print('Goal selection unit checks passed.')

if __name__=='__main__':check()
