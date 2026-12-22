"""Exercise an independent backend, the JSON boundary and native MuJoCo playback."""
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch
from afterimage_wm.gen2.planning import (Observation, ProposalEngine, propose_packet,
                                         sample_response)
from afterimage_wm.gen2_live.checkpoint import digest


class LinearBackend:
    """One bounded launch with an exact analytical endpoint. No engine imports."""
    def __init__(self):
        self.reference = np.array([[-2., -2., -2.]])
        self.features = np.zeros((1,1,8))
        self.samples = []

    def prepare(self, device):
        def sample(axis, stage, value):
            assert axis == stage == 0
            delta = value*np.arange(1,4)[:,None]
            error = self.reference+2*delta.T
            self.samples.append(dict(errors=error.tolist(),delta=delta.tolist()))
            return Observation(error, delta)
        return sample_response(self.reference, [True], [[1]], self.features,
                               sample, stages=1, device=device)

    def verify(self, ids, commands, *, exhaustive):
        assert commands.shape==(16,1,1) and not exhaustive
        def check(u):
            return abs(6*u[0,0]-2)<=1
        for i, cmd in enumerate(commands):
            if check(cmd):
                assert check(cmd.copy())
                return dict(verified=True, checks=i+1, replays=1, selected=ids[i])
        raise AssertionError('Missed linear goal')


def main():
    torch.set_num_threads(1)
    engine=ProposalEngine(device='cuda' if torch.cuda.is_available() else 'cpu')
    weights=digest(engine.net.state_dict())
    toy=LinearBackend()
    result=engine.plan(toy)
    assert result['verified'] and result['probes']==3
    packet=dict(version=1, stages=1, reference=toy.reference.tolist(), equal=[True],
                basis=[[1]], features=toy.features.tolist(), samples=toy.samples,
                amplitude=.25, count=4096, limit=16, seed=3181)
    wire=propose_packet(engine,json.loads(json.dumps(packet)))
    assert not wire['verified'] and result['selected']==wire['ids'][result['checks']-1]
    assert wire==propose_packet(engine,packet)
    for changes in (dict(stages=2),dict(samples=[]),dict(basis=[[0]]),dict(limit=300),
                    dict(reference=[[1.,2.,np.nan]]),dict(samples=[None,None])):
        try:
            propose_packet(engine,dict(packet,**changes))
        except ValueError:
            continue
        raise AssertionError(changes)
    assert 'mujoco' not in sys.modules
    from proposal_planner import MuJoCoBackend, cursor_candidates
    from decision_planner import new_job
    from decision_study_data import case, task
    from blind_search import measure
    from check_proposal import sanity
    sanity(engine_wrapper(engine))
    original = json.loads((Path(__file__).resolve().parents[2]/
                           'docs/evidence/afterimage-proposal/trials.json').read_bytes())
    n = 0
    for row in original:
        if row['spec'][0]!='validation':
            continue
        m,_,demo,_ = case(row['spec'])
        answer = engine.plan(MuJoCoBackend(m,row['goal'],demo),exhaustive=True)
        assert answer['verified']==row['selected']['verified']
        assert answer['checks']==row['selected']['checks']
        assert answer['recipe']==row['selected']['recipe']
        n+=1
    assert n==96
    base,_,_,_=case(('validation','arm','motor',0))
    goal=task(base,0)
    answer=engine.plan(MuJoCoBackend(base,goal))
    assert answer['verified'] and measure(base,goal,answer['recipe'])['outcome']['ok']
    from scenario import bounds, build_recipe
    job=new_job(base,goal,8,3181)
    lo,_,hi=bounds(base,job.d,'direct')
    midpoint=np.tile((lo+hi)*.5,(3,1))
    hit=job.assess(build_recipe(midpoint,job.steps,job.params))
    center=task(base,0)
    center['rules'][0]['value']=float(hit['rows'][0]['value'])
    job=new_job(base,center,8,3181)
    queue,info=cursor_candidates(job,3181)
    assert info['probeCandidates'] and len(queue)<=7
    assert np.array_equal(queue[0],midpoint)
    assert job.assess(build_recipe(queue[0],job.steps,job.params))['ok']
    assert digest(engine.net.state_dict())==weights
    print('Linear backend, wire parity, malformed data, native replay and 96 saved choices passed',engine.device,weights)


def engine_wrapper(engine):
    from proposal_planner import ProposalPlanner
    return ProposalPlanner(net=engine.net, device=engine.device)


if __name__=='__main__':
    with torch.inference_mode():
        main()
