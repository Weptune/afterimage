"""Independent plan replay, physical-property reconstruction and paired summaries."""
from copy import copy
import json
from statistics import median, mean
from itertools import product

from motor_study_data import OUT, SEEDS, CACHE, ROOT
from motor_study_eval import test_inputs, METHODS, PLANNER_SEEDS
from blind_search import diagnose
from demo_physics import track
from verify_blind import independent
from v2_adapter import moving_bodies, mj, np


def verify(cases):
    errors = []
    for case, (meta, base, truth, demo, test, tasks) in zip(cases, test_inputs(), strict=True):
        assert all(case[k] == v for k, v in meta.items())
        assert case['demo'] == demo.digest()
        ids = moving_bodies(base)
        target = track(truth, demo.ticks, test, ids)
        expected = set(product(METHODS, SEEDS))
        for row in case['rows']:
            expected.remove((row['method'], row['seed']))
            assert row['planSeed'] == PLANNER_SEEDS[SEEDS.index(row['seed'])]
            model = copy(base)
            model.body_inertia[ids] = row['inertia']
            model.body_mass[ids] = row['mass']
            model.opt.gravity[:] = row['gravity']
            model.geom_friction[:, 0] = row['friction']
            mj.mj_setConst(model, mj.MjData(model))
            metrics = diagnose(model, truth, demo, (test, target), ids)
            for key, value in metrics.items():
                np.testing.assert_allclose(row[key], value, rtol=1e-5, atol=1e-8)
            assert len(row['plans']) == 2
            for g, p in enumerate(row['plans']):
                assert p['goal'] == g and 1 <= p['trials'] <= 49 and p['proposed'] <= 49
                recipe, proof = p['recipe'], p['proof']
                if recipe is None:
                    assert not p['ok'] and proof is None
                    continue
                if case['block'] == 'imported':
                    errors.append(independent(truth, dict(world=case['family'], **p)))
                    continue
                d = mj.MjData(truth)
                assert recipe['mode'] == 'direct'
                commands = {0: recipe['values'], **{r['tick']: r['values'] for r in recipe['schedule']}}
                assert len(commands) == len(recipe['schedule']) + 1
                steps = [54, 87][g]
                assert all(0 <= t < steps for t in commands)
                for t in range(steps):
                    if t in commands:
                        d.ctrl[:] = commands[t]
                        assert (d.ctrl >= truth.actuator_ctrlrange[:, 0]).all()
                        assert (d.ctrl <= truth.actuator_ctrlrange[:, 1]).all()
                    mj.mj_step(truth, d)
                assert not d.warning.number.any()
                err = max(float(np.max(abs(getattr(d, k)-proof[k]))) for k in ('qpos', 'qvel'))
                errors.append(err)
                assert err < 1e-9
                angle = truth.jnt_type[truth.joint('drive').id] == mj.mjtJoint.mjJNT_HINGE
                value = ([.38, -.68] if angle else [.09, -.18])[g]
                ok = abs(d.joint('drive').qpos[0]-value) <= (np.pi/36 if angle else .01)
                assert bool(ok) == p['ok'] == proof['outcome']['ok']
        assert not expected
    return dict(replayed=len(errors), maxError=max(errors))


def aggregate(rows):
    plans = [p for r in rows for p in r['plans']]
    solves = sum(p['ok'] for p in plans)
    cost = sum(r['calibrationMs'] for r in rows) + sum(p['searchMs'] + p['executeMs'] for p in plans)
    first = [r['calibrationMs'] + r['plans'][0]['searchMs'] + r['plans'][0]['executeMs'] for r in rows]
    return dict(cases=len(rows), solves=solves, attempts=len(plans), submitted=sum(p['recipe'] is not None for p in plans),
                medianMM=1000*median(r['probeRMSE'] for r in rows), meanMM=1000*mean(r['probeRMSE'] for r in rows),
                meanMassLogMAE=mean(r['massLogMAE'] for r in rows),
                medianCalMs=median(r['calibrationMs'] for r in rows), medianFirstMs=median(first),
                meanMsPerRequest=cost/len(plans), solvesPerSecond=1000*solves/cost)


def by_method(cases):
    return {m: [r for c in cases for seed in SEEDS for r in c['rows']
                if r['method'] == m and r['seed'] == seed] for m in METHODS}


def paired(cases, method, reference):
    groups = {}
    for case in cases:
        key = (case['family'], case['index']) if case['block'] != 'imported' else (case['family'],)
        groups.setdefault(key, []).append(case)
    differences, sizes, wins, losses = [], [], 0, 0
    for group in groups.values():
        rows = by_method(group)
        a, b = rows[method], rows[reference]
        local = []
        for x, y in zip(a, b, strict=True):
            assert x['seed'] == y['seed']
            for xp, yp in zip(x['plans'], y['plans'], strict=True):
                wins += int(xp['ok'] and not yp['ok'])
                losses += int(yp['ok'] and not xp['ok'])
            local.append([1000*(x['probeRMSE']-y['probeRMSE']),
                          50*sum(int(p['ok'])-int(q['ok']) for p, q in zip(x['plans'], y['plans'])),
                          aggregate([x])['meanMsPerRequest']-aggregate([y])['meanMsPerRequest']])
        differences.append(np.mean(local, axis=0))
        sizes.append(len(local))
    # Resample whole mechanisms, retaining paired actuators, goals and seeds.
    rng = np.random.default_rng(90211)
    d = np.array(differences)
    indices = rng.integers(len(d), size=(5000, len(d)))
    weights = np.asarray(sizes)
    bootstrap = np.average(d[indices], axis=1, weights=weights[indices, None].repeat(3, axis=2))
    return dict(gains=wins, losses=losses, clusters=len(d), mean=np.average(d, axis=0, weights=weights).tolist(),
                interval=np.percentile(bootstrap, [2.5, 97.5], axis=0).T.tolist())


def main(check_existing=False):
    import torch
    from afterimage_wm.gen2_live.checkpoint import REPORT, digest
    training = json.loads((OUT/'training.json').read_bytes())
    assert training['backbone'] == REPORT['weights']
    runs = {(r['mode'], r['seed']): r for r in training['runs']}
    assert len(runs) == len(training['runs']) == 2 * len(SEEDS)
    for seed in SEEDS:
        assert runs['residual', seed]['initial'] == runs['direct', seed]['initial']
        for mode in ('residual', 'direct'):
            run = runs[mode, seed]
            name = f'{mode}-{seed}.pt'
            bundled = ROOT/'artifacts/motor-study'/name
            assert any(weights.is_file() and
                       digest(torch.load(weights, weights_only=True, map_location='cpu')) == run['weights']
                       for weights in (bundled, CACHE/name))
            assert len(run['history']) == training['epochs']
            assert run['selectedEpoch'] == min(run['history'], key=lambda h: h['validation'])['epoch']
    cases = json.loads((OUT/'evaluation.json').read_bytes())['cases']
    summary = dict(checks=verify(cases), blocks={})
    for name in ('all', 'family', 'actuator', 'both', 'imported'):
        group = [c for c in cases if (c['block'] != 'imported' if name == 'all' else c['block'] == name)]
        rows = by_method(group)
        data = dict(configurations=len(group), methods={m: aggregate(r) for m, r in rows.items()},
                    seeds={m: [aggregate([r for r in group_rows if r['seed'] == seed]) for seed in SEEDS]
                           for m, group_rows in rows.items()},
                    paired={m+'-'+ref: paired(group, m, ref) for m in ('residual', 'direct')
                            for ref in ('linear', 'analytic')})
        summary['blocks'][name] = data
        print(name, [(m, a['solves'], round(a['medianMM'], 3), round(a['meanMsPerRequest'], 2))
                     for m, a in data['methods'].items()])
    print(summary['checks'])
    path = OUT/'summary.json'
    if check_existing:
        assert json.loads(path.read_bytes()) == summary
    else:
        path.write_text(json.dumps(summary, allow_nan=False, indent=2)+'\n')


if __name__ == '__main__':
    import sys
    main('--verify-only' in sys.argv)
