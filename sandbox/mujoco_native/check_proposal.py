"""No fitting. Compare shortlists on development worlds and profile the full generator."""
from dataclasses import replace
from hashlib import sha256
import json
from statistics import mean, median
from time import perf_counter

import torch

from proposal_planner import (ActionProposal, ProposalPlanner, generate, prepare, probe,
                              shortlist, verify, Monitor, mj, np)
from afterimage_wm.gen2.proposal import proposal_losses
from afterimage_wm.gen2_live.checkpoint import digest
from blind_panel import source, path
from blind_search import fingerprint, measure
from decision_planner import new_job
from demo_physics import adapt
from decision_study_data import case, specs, task, ROOT

OUT = ROOT/'docs/evidence/afterimage-proposal'
COUNT, LIMIT, SEED = 4096, 16, 3181


def sanity(planner):
    base, _, demo, _ = case(('validation', 'arm', 'motor', 0))
    goal = task(base, 0)
    p = prepare(base, goal, demo)
    a = generate(planner.net, p, COUNT, SEED)
    b = generate(planner.net, p, COUNT, SEED)
    for k in vars(a):
        x = getattr(a, k)
        assert x.isfinite().all() and torch.equal(x, getattr(b, k))
    different = generate(planner.net, p, COUNT, SEED+1)
    assert not torch.equal(a.controls, different.controls)
    other = generate(planner.net, prepare(base, task(base, 1), demo), COUNT, SEED)
    assert not torch.equal(a.controls, other.controls)
    assert torch.equal(a.controls[4::5], other.controls[4::5])
    assert a.controls.abs().max() <= 1
    torch.testing.assert_close(a.controls, a.coefficients.transpose(1, 2)@p.world.basis)
    # The prior is deterministic even with a different random trunk.
    alt = ActionProposal().cuda().eval()
    assert torch.equal(a.controls, generate(alt, p, COUNT, SEED).controls)
    # A nonzero output changes the generated actions, never the exploration stratum.
    # Synthetic wiring check on a disposable fixture only.
    alt.update[-1].bias.fill_(.12)
    test = generate(alt, p, COUNT, SEED)
    assert not torch.equal(a.controls, test.controls)
    assert torch.equal(a.controls[4::5], test.controls[4::5])
    for labels in (torch.arange(8, device='cuda')%2==0, torch.zeros(8, device='cuda', dtype=torch.bool)):
        losses = proposal_losses(planner.net, p.world, a, different.coefficients[:8],
                                 different.forecast[:8], labels)
        assert all(v.isfinite() for v in losses.values())
    # Invalid inputs and nonfinite predictions cannot reach verification.
    for fn in (lambda: shortlist(a, 0), lambda: generate(planner.net, p, 0),
               lambda: shortlist(replace(a, score=a.score*float('nan'))),
               lambda: prepare(base, dict(goal, steps=2))):
        try:
            fn()
        except ValueError:
            continue
        raise AssertionError('Expected rejection')
    impossible = planner.search(base, dict(steps=5, rules=[dict(goal['rules'][0], value=1e6)]), limit=3)
    assert not impossible['verified'] and impossible['recipe'] is None and impossible['checks']==3
    assert impossible['probes']==25 and impossible['simulations']==28 and impossible['replays']==0
    for g in (goal, task(base, 1)):
        x = planner.search(base, g, demo, limit=LIMIT)
        assert x['checks'] <= LIMIT and x['verifiedOn']=='estimate'
        assert x['simulations'] == 5+x['probes']+x['checks']+int(x['verified'])
        if x['verified']:
            assert x['trials'][-1]['passed'] and not any(t['passed'] for t in x['trials'][:-1])
    return dict(repeatable=True, goalSensitive=True, untrainedPrior=True, invalidInputs=4,
                abstention=True, syntheticLossChecks=2)


def stats(values):
    return dict(mean=mean(values), median=median(values), p95=float(np.percentile(values,95)))


def diversity(bank, ids):
    u = bank.controls.cpu().numpy().reshape(len(bank.controls), -1)
    y = bank.forecast.cpu().numpy().reshape(len(u), -1)
    motion = bank.displacement.cpu().numpy().reshape(len(u), -1)
    assert np.isfinite(u).all() and np.isfinite(y).all() and np.abs(u).max() <= 1
    # RMS distance across distinct short-listed schedules, in half-range units.
    pairs = np.triu_indices(len(ids), k=1)
    distance = np.sqrt(np.mean((u[ids, None]-u[None, ids])**2, -1))[pairs]
    assert len(distance) and distance.min() > 0
    assert np.isfinite(motion).all()
    return dict(unique=len(np.unique(u, axis=0)),
                motionBins=len(np.unique(np.rint(1000*motion), axis=0)),
                coarseUnique=len(np.unique(np.rint(10*u), axis=0)),
                forecastBins=len(np.unique(np.rint(2*y), axis=0)),
                shortlistDistance=float(np.median(distance)))


def profile(net, model, goal):
    p = prepare(model, goal)
    rows = []
    for n in (1024, 4096, 16384):
        for _ in range(4):
            shortlist(generate(net, p, n), LIMIT)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        forward, selection = [], []
        for iteration in range(25):
            begin = perf_counter()
            bank = generate(net, p, n, SEED+iteration)
            torch.cuda.synchronize()
            split = perf_counter()
            ids, _ = shortlist(bank, LIMIT)
            end = perf_counter()
            forward.append(1000*(split-begin))
            selection.append(1000*(end-split))
        rows.append(dict(count=n, actuators=model.nu, axes=len(p.world.basis), rules=len(goal['rules']),
                         forwardMs=stats(forward), shortlistMs=stats(selection),
                         combinedMs=stats([x+y for x,y in zip(forward,selection)]),
                         peakMiB=torch.cuda.max_memory_allocated()/2**20,
                         **diversity(bank, ids)))
        del bank
    return rows


def development():
    # The held-out decision-study test split is never opened here.
    for i, spec in enumerate(specs('validation')):
        base, truth, demo, _ = case(spec)
        yield list(spec), base, truth, demo, task(base, (i+i//12)%2)
    saved = json.loads((OUT.parent/'afterimage-incomplete-physics/protocol.json').read_bytes())
    for name, record in saved['worlds'].items():
        assert sha256(path(name).read_bytes()).hexdigest() == record['sha256']
        base = source(name).m
        for i, goal in enumerate(record['tasks']):
            yield ['imported', name, i], base, None, None, goal


def adaptive_pair(planner, base, goal, demo, truth, budget, reverse):
    """Equal pre-replay trajectory caps. Neither arm receives execution feedback."""
    results = {}
    order = ('adaptive', 'native')
    for name in (order[::-1] if reverse else order):
        start = perf_counter()
        if name == 'adaptive':
            plan = planner.search(base, goal, demo, count=COUNT, limit=LIMIT, seed=SEED)
            recipe = plan['recipe']
            calibration = plan['calibration']
            calls = plan['probes'] + plan['checks']
        else:
            model, info = (base, dict(simulations=0)) if demo is None else adapt(base, demo, 'linear')
            calibration = info['simulations']
            job = new_job(model, goal, budget, SEED)
            while not job.finished:
                job.batch()
            recipe, calls = job.winner, job.tried
            if recipe is not None:
                replay = new_job(model, goal, 1, SEED).assess(recipe)
                assert replay and replay['ok']
        elapsed = (perf_counter()-start)*1000
        assert 0 < calls <= budget
        results[name] = dict(verified=recipe is not None, calls=calls, calibration=calibration,
                             replay=int(recipe is not None), totalMs=elapsed, recipe=recipe)
    assert results['adaptive']['calibration']==results['native']['calibration']
    if truth is not None:
        for row in results.values():
            proof = measure(truth, goal, row['recipe'])
            row['hiddenPass'] = bool(proof and not proof.get('unstable') and proof['outcome']['ok'])
    return results


def run(planner, spec, base, truth, demo, goal, reverse):
    before = fingerprint(base)
    stamp = demo.digest() if demo else None
    start = perf_counter()
    p = prepare(base, goal, demo)
    ready = perf_counter()
    bank = generate(planner.net, p, COUNT, SEED)
    ids, commands = shortlist(bank, LIMIT)
    proposed = perf_counter()
    selected = verify(p, ids, commands, exhaustive=True)
    end = perf_counter()
    pair = adaptive_pair(planner, base, goal, demo, truth, p.probes+LIMIT, reverse)
    assert pair['adaptive']['verified']==selected['verified']
    # Same number of checks from the uniform stratum in the same control basis.
    random_ids = np.arange(4, COUNT, 5)[:len(ids)]
    uniform = verify(p, random_ids, bank.controls[random_ids].cpu().numpy(), exhaustive=True)
    assert len(ids)==LIMIT and len(set(ids))==LIMIT
    assert p.probes in (1+6*min(6, base.nu), 1+12*min(6, base.nu))
    # Offline diagnostics, after both choices are sealed. Never feed these back.
    poses, errors = [], []
    d = mj.MjData(p.model)
    monitor = Monitor(p.model, goal['rules'])
    for index, recipe in zip(ids, p.recipes(commands), strict=True):
        prediction = p.predicted_positions(bank, int(index))
        q = np.empty_like(prediction)
        u = np.array([recipe['values']]+[row['values'] for row in recipe['schedule']])
        observed = probe(p.model, goal, u, d, monitor, q)
        if observed is not None:
            poses.append(q.ravel())
            errors.append(float(np.abs(observed-bank.forecast[int(index)].cpu().numpy()).mean()))
    assert poses
    for result in (selected, uniform):
        assert result['checks']==LIMIT
        assert result['verified']==any(t['passed'] for t in result['trials'])
        assert result['replays']==int(result['verified'])
        if result['recipe'] is not None:
            proof = measure(p.model, goal, result['recipe'])
            assert proof['outcome']==result['outcome']
            recipe = result['recipe']
            u = np.array([recipe['values']]+[row['values'] for row in recipe['schedule']])
            assert (p.low <= u).all() and (u <= p.high).all()
            # Separate stage sampler must agree with the exact endpoint check.
            y = probe(p.model, goal, u, mj.MjData(p.model), Monitor(p.model, goal['rules']))
            assert y is not None and np.all(np.where(p.world.equal.cpu().numpy(),
                                                     np.abs(y[:, -1]), y[:, -1]) <= 1+1e-9)
        if truth is not None:
            proof = measure(truth, goal, result['recipe'])
            result['hiddenPass'] = bool(proof and not proof.get('unstable') and proof['outcome']['ok'])
    assert fingerprint(base)==before and (demo is None or demo.digest()==stamp)
    return dict(spec=spec, goal=goal, actuators=base.nu, probes=p.probes, unstable=p.unstable,
                calibration=p.calibration, setupMs=1000*(ready-start), proposalMs=1000*(proposed-ready),
                nativeMs=1000*(end-proposed), totalMs=1000*(end-start),
                nativePoseBins=len(np.unique(np.rint(1000*np.stack(poses)),axis=0)),
                meanGoalError=mean(errors), selected=selected, uniform=uniform, **pair, **diversity(bank, ids))


def summarize(rows):
    summary = dict(requests=len(rows),
                   timing={k:stats([r[k] for r in rows]) for k in ('setupMs','proposalMs','nativeMs','totalMs')},
                   diversity={k:stats([r[k] for r in rows]) for k in
                              ('unique','coarseUnique','motionBins','forecastBins','nativePoseBins','shortlistDistance')})
    for arm in ('selected','uniform'):
        trials = [r[arm] for r in rows]
        summary[arm] = dict(verified=sum(t['verified'] for t in trials),
                            passes=sum(item['passed'] for t in trials for item in t['trials']),
                            checks=sum(t['checks'] for t in trials),
                            firstPass=sum(t['trials'][0]['passed'] for t in trials))
        if 'hiddenPass' in trials[0]:
            summary[arm]['hiddenPass'] = sum(t['hiddenPass'] for t in trials)
    for arm in ('adaptive','native'):
        trials = [r[arm] for r in rows]
        summary[arm] = dict(verified=sum(t['verified'] for t in trials),
                            totalMs=stats([t['totalMs'] for t in trials]),
                            meanCalls=mean(t['calls']+t['calibration']+t['replay'] for t in trials))
        if 'hiddenPass' in trials[0]:
            summary[arm]['hiddenPass'] = sum(t['hiddenPass'] for t in trials)
    return summary


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    planner = ProposalPlanner()
    net = planner.net
    initial = digest(net.state_dict())
    report = dict(device=torch.cuda.get_device_name(), torch=torch.__version__, weights=initial,
                  parameters=sum(x.numel() for x in net.parameters()), count=COUNT, limit=LIMIT,
                  seed=SEED, trainingSteps=0, checks=sanity(planner))
    print('Sanity passed', report['checks'], flush=True)
    profiles, records = {}, []
    for spec, base, truth, demo, goal in development():
        if spec in (['validation','sled','motor',0], ['validation','arm','motor',0],
                    ['imported','ant',1], ['imported','humanoid',0]):
            profiles[spec[1]] = profile(net, base, goal)
            print(spec, [round(x['combinedMs']['median'], 2) for x in profiles[spec[1]]], flush=True)
        records.append(run(planner, spec, base, truth, demo, goal, len(records)%2))
        if len(records)%16==0:
            print('Checked', len(records), flush=True)
    assert digest(net.state_dict())==initial
    report['profiles'] = profiles
    report['summary'] = {name:summarize([r for r in records if r['spec'][0]==name])
                         for name in ('validation','imported')}
    for name, group in report['summary'].items():
        print(name, group['selected'], group['uniform'], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    for file, data in [('summary',report), ('trials',records)]:
        (OUT/(file+'.json')).write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
