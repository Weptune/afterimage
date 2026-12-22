"""Verify the split, selected checkpoints, budgets, and submitted plans independently."""
from collections import defaultdict
from itertools import product
from statistics import median, mean
import json

from decision_study_data import (CAP, HEAD_SEEDS, OUT, ROOT, SEEDS,
                                 SIZES, STEPS, WEIGHTS, case, specs)
from decision_study_eval import ARMS, test_spec
from model import mj, np
from afterimage_wm.gen2_live.checkpoint import digest
import torch


def audit_training():
    training = json.loads((OUT/'training.json').read_bytes())
    manifest = json.loads((OUT/'inputs.json').read_bytes())
    hashes = set()
    for key in ('train', 'validation'):
        assert len(manifest[key]) == SIZES[key]*8
        group = set()
        for row, spec in zip(manifest[key], specs(key), strict=True):
            assert tuple(row['spec']) == spec
            group.update((row['xml'], row['demo']))
        assert group.isdisjoint(hashes)
        hashes |= group
    for run, seed in zip(training['runs'], HEAD_SEEDS, strict=True):
        assert run['seed'] == seed and len(run['history']) == training['epochs']
        assert min(run['history'], key=lambda x: (-x['solved'], x['loss']))['epoch'] == run['selected']
        state = torch.load(WEIGHTS/f'head-{seed}.pt', map_location='cpu', weights_only=True)
        assert digest(state) == run['weights'] != run['initial']
    earlier = ROOT/'docs/evidence/afterimage-motor-study'
    for rows in json.loads((earlier/'inputs.json').read_bytes()).values():
        for xml, demo in rows:
            hashes.update((xml, demo))
    for entry in json.loads((earlier/'evaluation.json').read_bytes())['cases']:
        hashes.update((entry['xml'], entry['demo']))
    return hashes


def replay(truth, goal, row):
    recipe = row['recipe']
    if recipe is None:
        assert row['proof'] is None and not row['ok']
        return None
    assert recipe['mode'] == 'direct'
    schedule = {0: recipe['values'], **{item['tick']:item['values'] for item in recipe['schedule']}}
    assert sorted(schedule) in ([0], [0, 60, 120])
    d = mj.MjData(truth)
    for t in range(STEPS):
        if t in schedule:
            d.ctrl[:] = schedule[t]
            assert (d.ctrl >= truth.actuator_ctrlrange[:, 0]).all()
            assert (d.ctrl <= truth.actuator_ctrlrange[:, 1]).all()
        mj.mj_step(truth, d)
    assert not d.warning.number.any()
    j = truth.joint('drive').id
    hinge = truth.jnt_type[j] == mj.mjtJoint.mjJNT_HINGE
    target = [.38, -.68][goal] if hinge else [.09, -.18][goal]
    tol = np.deg2rad(5.) if hinge else .01
    ok = abs(d.joint('drive').qpos[0] - target) <= tol
    assert bool(ok) == row['ok'] == row['proof']['outcome']['ok']
    error = max(float(abs(getattr(d, k)-row['proof'][k]).max()) for k in ('qpos','qvel'))
    assert error < 1e-9
    return error


def verify(cases):
    seen = audit_training()
    errors = []
    for c, spec in zip(cases, specs('test'), strict=True):
        assert tuple(c['spec']) == spec and (c['block'], c['goal']) == test_spec(spec)
        _, truth, demo, xml = case(spec)
        assert xml == c['xml'] and demo.digest() == c['demo']
        assert xml not in seen and c['demo'] not in seen
        missing = set(product(ARMS, range(len(SEEDS))))
        for row in c['rows']:
            arm, n = row['method'], row['candidates']
            missing.remove((arm, row['seed']))
            cal = 5 if arm.startswith('physics') else 20
            planning = n if arm == 'physics' else n*(2 if arm == 'physicsFull' else 5)-1
            assert row['planning'] == planning and row['calibration'] == cal
            assert n > 0 and cal + planning + 1 <= CAP
            if arm.endswith('Full'):
                assert cal + planning + 1 == CAP
            err = replay(truth, c['goal'], row)
            if err is not None:
                errors.append(err)
        assert not missing
    return dict(submitted=len(errors), maxError=max(errors), cases=len(cases), cap=CAP)


def latency(row):
    return row['calibrationMs']+row['searchMs']+row['executeMs']


def aggregate(rows):
    solves = sum(r['ok'] for r in rows)
    attempts = sum(r['recipe'] is not None for r in rows)
    times = list(map(latency, rows))
    return dict(requests=len(rows), solved=solves, submitted=attempts, failed=attempts-solves,
                abstained=len(rows)-attempts, success=solves/len(rows), precision=solves/max(1, attempts),
                candidates=mean(r['candidates'] for r in rows),
                meanCalls=mean(r['calibration']+r['planning']+int(r['recipe'] is not None) for r in rows),
                meanCalibrationMs=mean(r['calibrationMs'] for r in rows),
                meanSearchMs=mean(r['searchMs'] for r in rows), medianMs=median(times),
                meanMs=mean(times), p95Ms=float(np.percentile(times,95)),
                verifiedPerSecond=1000*solves/sum(times))


def compare(cases, method, reference):
    wins = losses = changed = different_count = 0
    geometry = defaultdict(list)
    for case_data in cases:
        rows = {(r['method'], r['seed']):r for r in case_data['rows']}
        for seed in range(3):
            x, y = rows[method, seed], rows[reference, seed]
            wins += int(x['ok'] and not y['ok'])
            losses += int(y['ok'] and not x['ok'])
            changed += int(x['recipe'] != y['recipe'])
            different_count += int(x['candidates'] != y['candidates'])
            key = (case_data['spec'][1], case_data['spec'][3])
            geometry[key].append([100*(int(x['ok'])-int(y['ok'])), latency(x)-latency(y)])
    totals = np.array([np.sum(v, axis=0) for v in geometry.values()])
    size = np.array([len(v) for v in geometry.values()])
    ix = np.random.default_rng(9661).integers(len(size), size=(5000,len(size)))
    boot = totals[ix].sum(1)/size[ix].sum(1)[:, None]
    return dict(gained=wins, lost=losses, changedRecipe=changed, changedCount=different_count,
                clusters=len(size), mean=(totals.sum(0)/size.sum()).tolist(),
                interval=np.percentile(boot, [2.5,97.5], axis=0).T.tolist())


def describe(cases):
    rows = {a: [r for c in cases for r in c['rows'] if r['method'] == a] for a in ARMS}
    return dict(methods={a:aggregate(v) for a,v in rows.items()},
                seeds={a:[aggregate([r for r in v if r['seed']==s]) for s in range(3)] for a,v in rows.items()},
                comparisons={a+'-'+b: compare(cases,a,b) for a,b in [
                    ('trained','physics'), ('trainedFull','physicsFull'), ('trained','frozen'),
                    ('trained','trainedFull')]})


def check_coverage(cases):
    """Check saved diagnostic counts against the paired trials and logical bounds."""
    from decision_study_coverage import summary
    coverage = json.loads((OUT/'coverage.json').read_bytes())
    rows = coverage['rows']
    pairs = product(range(len(cases)), range(len(SEEDS)))
    for r, (index, seed) in zip(rows, pairs, strict=True):
        c = cases[index]
        assert (r['case'], r['seed'], r['block']) == (index, seed, c['block'])
        results = {x['method']: x['ok'] for x in c['rows'] if x['seed'] == seed}
        assert r['trained'] == results['trained'] and r['trainedFull'] == results['trainedFull']
        assert r['trained'] <= r['quorumBeforeStop'] <= r['hitBeforeStop'] <= r['hit19']
        assert r['trainedFull'] <= r['quorum19'] <= r['hit19'] <= r['hit55']
        assert r['quorumBeforeStop'] <= r['quorum19'] and r['linear19'] <= r['hit19']
        assert results['physicsFull'] <= r['hit55']
    for name in ('all', 'family', 'actuator', 'both'):
        group = [r for r in rows if name == 'all' or r['block'] == name]
        assert summary(group) == coverage['blocks'][name]


def main():
    import sys
    data = json.loads((OUT/'evaluation.json').read_bytes())
    assert data['cap'] == CAP
    if 'headWeights' in data:
        training = json.loads((OUT/'training.json').read_bytes())
        assert data['headWeights'] == [r['weights'] for r in training['runs']]
    cases = data['cases']
    summary = dict(checks=verify(cases), blocks={})
    for name in ('all','family','actuator','both'):
        group = [c for c in cases if name=='all' or c['block']==name]
        section = describe(group)
        summary['blocks'][name] = section
        print(name, [(a, x['solved'], x['requests'], round(x['meanMs'],2)) for a,x in section['methods'].items()])
    print(summary['checks'])
    dest = OUT/'summary.json'
    if '--check' in sys.argv:
        assert json.loads(dest.read_bytes()) == summary
        check_coverage(cases)
    else:
        dest.write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
