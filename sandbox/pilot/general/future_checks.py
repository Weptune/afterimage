"""CUDA integration tests with synthetic dynamics, plus live native replay checks."""
import numpy as np
import torch
from external_run import setup,public,load_panel
from gpu_planner import GPUPlanner,priority
from future_refine import refine
from future_menus import menu,OUT
from afterimage_wm.candidate_futures import CandidateFutures
from afterimage_wm.triangle_contact import TriangleContact


def rejects(fn):
    try:fn()
    except (ValueError,RuntimeError):return
    raise AssertionError('Expected unsupported or stale input to be rejected')


def ball(x,mass=1.):
    return dict(kind='Ball',dynamic=True,size=[.5]*3,mass=mass,friction=0.,bounce=1.,
                pos=[x,2.,0.],vel=[0.,0.,0.],spin=[0.,0.,0.])


def scene(bodies):
    floor=dict(kind='Mesh',asset='ground',dynamic=False,size=[10,1,10],rot=[0,0,0],
               pos=[0,0,0],friction=0.,bounce=1.)
    mesh=dict(size=floor['size'],vertices=[-5,0,-5,5,0,-5,5,0,5,-5,0,5],indices=[0,1,2,0,2,3])
    return dict(gravity=0.,bodies=[*bodies,floor],meshes={'ground':mesh},floor=False,
                systems=dict(fields=[],joints=[],agents=[]))


def main():
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    bodies=[ball(-1),ball(0)]
    solver=CandidateFutures(scene(bodies))
    # The original CUDA entry point must still compile with its default sweep.
    TriangleContact(solver.device,capacity=4)
    plans=[[[0,1,0,0]],[[0,-1,0,0],[60,2,0,0]],[[0,0,-4,0]],[[0,0,0,0]],[[10,0,0,2]]]
    results=solver.simulate(bodies,plans,1)
    np.testing.assert_allclose(results[0]['frames'][-1,:,0],[-.5,.5],atol=2.e-5)
    assert results[0]['contacts'][0][1:]==[0,1,1]
    np.testing.assert_allclose(results[1]['frames'][-1,0],[-1,2,0],atol=2.e-5)
    np.testing.assert_allclose(results[2]['frames'][-1,0,1],2.5,atol=2.e-5)
    np.testing.assert_allclose(results[4]['frames'][-1,0,2],110/60,atol=2.e-5)
    for a,b in zip(results,solver.simulate(bodies,plans[::-1],1)[::-1]):
        np.testing.assert_array_equal(a['frames'],b['frames'])
        assert a['contacts']==b['contacts']
    rule=dict(mass=1.,friction=0.,bounce=0.,bias=[0,0,.5,0,0,0],left=np.zeros((16,14)),right=np.zeros((6,16)))
    rule['left'][0,0]=1
    rule['right'][2,0]=1
    program=dict(gravity=0.,rules=[rule]*2)
    paths=solver.simulate(bodies,[plans[3]],1,program)
    np.testing.assert_allclose(paths[0]['frames'][-1,0,2],(.5+np.tanh(1))*121/240,atol=1.e-5)
    many=[ball(i) for i in range(8)]
    assert CandidateFutures(scene(many)).simulate(many,[plans[3]],1)[0]['frames'].shape==(13,8,3)
    rejects(lambda:solver.simulate(bodies,[[[120,1,0,0]]],1))
    rejects(lambda:solver.simulate(bodies,[[[0,np.nan,0,0]]],1))
    rejects(lambda:CandidateFutures(scene([dict(ball(0),kind='Box')])))
    assert priority(np.zeros((2,17)),12).tolist()==list(range(17))
    panel=[e for e in load_panel() if e['engine']=='rapier']
    with GPUPlanner() as planner:
        world=next(e for e in panel if e['id']=='recast4j-bridge')
        rows=public(world)
        planner.register(setup(None,world,rows))
        expected,_=planner.rank(rows[0])
        token=planner.prepare(rows[0])
        plans=rows[0]['packet']['candidates']
        full=planner.search_prepared(token,plans,budget=12)
        np.testing.assert_array_equal(full.costs,-expected)
        alt=planner.search_prepared(token,plans,budget=5,protect=False)
        np.testing.assert_array_equal(alt.costs,-expected[:,alt.verified])
        for g in range(len(expected)):
            winner=alt.best(g)
            assert winner['index'] in alt.verified and winner['cost']==alt.costs[g].min()
        rejects(lambda:planner.search_prepared(token,plans,budget=2))
        stream=refine(planner,token)
        stages=list(stream)
        assert [s.checked for s in stages]==[24,48,96,256]
        assert sum(item['plans'] for item in planner.profile)==256
        values=np.array([[w['cost'] for w in stage.winners] for stage in stages])
        assert np.all(np.diff(values,axis=0)<=0) and stages[-1].exhaustive
        with np.load(OUT/(world['id']+'-reference.npz')) as full:
            np.testing.assert_array_equal(values[-1],full['0cost'].min(1))
            assert [w['index'] for w in stages[-1].winners]==full['0cost'].argmin(1).tolist()
        stream=refine(planner,token,menu(rows[0]))
        next(stream)
        planner.prepare(rows[1])
        rejects(lambda:next(stream))
        rejects(lambda:planner.search_prepared(token))
        token=planner.prepare(rows[0])
        planner.register(setup(None,world,rows))
        rejects(lambda:planner.search_prepared(token))
    print('CUDA motion, collisions, corrections, batch order, native scoring and invalidation passed.')


if __name__=='__main__':main()
