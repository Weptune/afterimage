"""Paired mass/inertia swaps. The oracle is diagnostic only, never an estimator."""
from copy import copy
from itertools import product
import json

from blind_panel import OUT, SEEDS, SHIFTS, TASKS, manifest, source
from blind_search import measure, search
from demo_physics import Demo, adapt
from model import mj, np
from v2_adapter import moving_bodies
from verify_blind import demo_check, independent, private_model

DEST = OUT.parent / 'afterimage-v2-diagnostic'
SWAPS = ('linear_mass', 'oracle_mass')


def baseline():
    panel = manifest()
    report = json.loads((OUT / 'native-runs.json').read_bytes())
    assert report['strategy'] == 'native'
    records = {(c['world'], c['shift']): c for c in report['calibrations']}
    assert len(records) == len(report['calibrations']) == len(panel) * len(SHIFTS)
    return panel, records, report['runs']


def experiment():
    panel, records, _ = baseline()
    rows = []
    for world, meta in panel.items():
        base = source(world).m
        ids = moving_bodies(base)
        for shift in SHIFTS:
            c = records[world, shift]
            demo = Demo(np.array(c['ticks'], dtype=int), np.array(c['controls']), np.array(c['positions']))
            assert demo.digest() == c['demo']
            v2, info = adapt(base, demo, 'v2')
            old = c['estimates']['v2']
            assert info['weights'] == old['weights']
            np.testing.assert_allclose(info['maxMassChange'], old['maxMassChange'], atol=2e-6)
            linear, _ = adapt(base, demo, 'linear')
            truth = private_model(c)
            for arm, donor in zip(SWAPS, (linear, truth), strict=True):
                test = copy(v2)
                test.body_mass[ids] = donor.body_mass[ids]
                test.body_inertia[ids] = donor.body_inertia[ids]
                mj.mj_setConst(test, mj.MjData(test))
                np.testing.assert_array_equal(test.opt.gravity, v2.opt.gravity)
                np.testing.assert_array_equal(test.geom_friction, v2.geom_friction)
                for g, task in enumerate(meta['tasks']):
                    for seed in SEEDS:
                        recipe, info = search(test, task, seed, 'native')
                        proof = measure(truth, task, recipe)
                        ok = bool(proof and proof.get('outcome', {}).get('ok'))
                        rows.append(dict(world=world, shift=shift, method=arm, demo=c['demo'],
                                         goal=g, seed=seed, recipe=recipe, proof=proof, ok=ok, **info))
        print(world, len(rows), flush=True)
    DEST.mkdir(exist_ok=True)
    (DEST / 'swaps.json').write_text(json.dumps(rows, allow_nan=False, separators=(',', ':')) + '\n')


def verify(check_existing=False):
    _, records, old = baseline()
    rows = json.loads((DEST / 'swaps.json').read_bytes())
    truth = {key: private_model(c) for key, c in records.items()}
    for key, c in records.items():
        demo_check(truth[key], c)
    expected = set(product(TASKS, SHIFTS, range(2), SEEDS, SWAPS))
    errors = []
    for r in rows:
        key = r['world'], r['shift']
        expected.remove((*key, r['goal'], r['seed'], r['method']))
        assert r['demo'] == records[key]['demo']
        if r['recipe'] is None:
            assert not r['ok'] and r['proof'] is None and not r['predicted']
        else:
            errors.append(independent(truth[key], r))
    assert not expected
    def outcomes(method):
        return {(r['world'], r['shift'], r['goal'], r['seed']): r['ok']
                for r in rows + old if r['method'] == method}
    ref = outcomes('v2')
    assert set(ref) == set(product(TASKS, SHIFTS, range(2), SEEDS))
    summary = dict(replayed=len(errors), maxError=max(errors), methods={})
    for method in ('nominal', 'v2', 'linear', 'physics', *SWAPS, 'informed'):
        o = outcomes(method)
        assert o.keys() == ref.keys()
        summary['methods'][method] = dict(
            solved=sum(o.values()), gains=sum(o[k] and not ref[k] for k in o),
            losses=sum(ref[k] and not o[k] for k in o),
            shifts={s: sum(o[k] for k in o if k[1] == s) for s in SHIFTS},
            worlds={w: sum(o[k] for k in o if k[0] == w) for w in TASKS})
    output = json.dumps(summary, indent=2)
    path = DEST / 'planning.json'
    if check_existing:
        assert json.loads(path.read_bytes()) == summary
    else:
        path.write_text(output + '\n')
    print('Replayed', len(errors), 'max error', max(errors))
    for method, stats in summary['methods'].items():
        print(method, stats['solved'], stats['gains'], stats['losses'], stats['shifts'])


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--verify-only', action='store_true')
    check_existing = parser.parse_args().verify_only
    if not check_existing:
        experiment()
    verify(check_existing)
