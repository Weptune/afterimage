"""Four-way native planning transfer comparison. Freeze choices before opening test cases."""
import json
from time import perf_counter
import torch

from blind_panel import excitation, source, SHIFTS as IMPORT_SHIFTS
from blind_search import search, measure, fingerprint, diagnose
from demo_physics import Demo, track
from mass_intervention import baseline
from verify_blind import demo_check, private_model
from motor_study_data import OUT, CACHE, SHIFTS, SEEDS, example, panel
from motor_estimators import METHODS, calibrated, load_models
from v2_adapter import moving_bodies, np, mj
from afterimage_wm.gen2_live.service import REPORT, digest

PLANNER_SEEDS = (3181, 8117, 17431)


def targets(m):
    j = m.joint('drive').id
    hinge = m.jnt_type[j] == mj.mjtJoint.mjJNT_HINGE
    tol = np.pi/36 if hinge else .01
    return [dict(steps=t, rules=[dict(kind='joint', a=j, value=angle if hinge else offset, tolerance=tol)])
            for t, angle, offset in [(54, .38, .09), (87, -.68, -.18)]]


def test_inputs():
    seen = json.loads((OUT/'inputs.json').read_bytes())
    xmls = {x for group in seen.values() for x, _ in group}
    clips = {y for group in seen.values() for _, y in group}
    for block, family, actuator, i in panel():
        m, truth, demo, u, _, sha = example('test', family, actuator, i)
        assert sha not in xmls and demo.digest() not in clips
        assert (m.na > 0) == (actuator == 'filter')
        meta = dict(block=block, family=family, actuator=actuator, index=i,
                    shift=SHIFTS[i % len(SHIFTS)], xml=sha)
        yield meta, m, truth, demo, u, targets(m)
    # Secondary regression panel. Its results never enter the main test aggregates.
    worlds, saved, _ = baseline()
    for i, (name, specs) in enumerate(worlds.items()):
        base = source(name).m
        _, u = excitation(base, i, 1)
        for j, shift in enumerate(IMPORT_SHIFTS):
            c = saved[name, shift]
            truth = private_model(c)
            demo_check(truth, c)
            demo = Demo(np.array(c['ticks'], dtype=int), np.array(c['controls']), np.array(c['positions']))
            meta = dict(block='imported', family=name, actuator='native', index=j, shift=shift, xml=specs['sha256'])
            yield meta, base, truth, demo, u, specs['tasks']


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    begin = perf_counter()
    models = load_models()
    # Warm both neural paths and the native solver on validation only.
    m, truth, demo, _, _, _ = example('validation', 'arm', 'motor', 0)
    for name in METHODS:
        calibrated(name, models.get((name, SEEDS[0])), m, demo)
    search(m, targets(m)[0], PLANNER_SEEDS[0], 'native')
    torch.cuda.synchronize()
    report = dict(warmupSeconds=perf_counter()-begin, device=torch.cuda.get_device_name(), cases=[])
    print('Ready', report['warmupSeconds'], flush=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    partial = CACHE/'evaluation.partial.json'
    for idx, (meta, base, truth, demo, test, tasks) in enumerate(test_inputs()):
        public, hidden, clip = fingerprint(base), fingerprint(truth), demo.digest()
        assert not np.array_equal(demo.commands, test)
        ids = moving_bodies(base)
        case = dict(**meta, demo=clip, rows=[])
        # Calibration once per two-goal session. Rotate order, never share estimates.
        predictions = []
        for k, (seed, plan_seed) in enumerate(zip(SEEDS, PLANNER_SEEDS, strict=True)):
            for name in np.roll(METHODS, (idx+k) % len(METHODS)).tolist():
                runtime = models.get((name, seed))
                start = perf_counter()
                model, info = calibrated(name, runtime, base, demo)
                if runtime is not None:
                    torch.cuda.synchronize()
                cal_ms = 1000*(perf_counter()-start)
                assert info['simulations'] == 5 and fingerprint(base) == public and demo.digest() == clip
                row = dict(method=name, seed=seed, planSeed=plan_seed, calibrationMs=cal_ms,
                           mass=model.body_mass[ids].tolist(), inertia=model.body_inertia[ids].tolist(),
                           gravity=model.opt.gravity.tolist(),
                           friction=model.geom_friction[:, 0].tolist(), plans=[])
                for g, task in enumerate(tasks):
                    start = perf_counter()
                    recipe, status = search(model, task, plan_seed, 'native')
                    selected = perf_counter()
                    proof = measure(truth, task, recipe)
                    end = perf_counter()
                    ok = bool(proof and proof.get('outcome', {}).get('ok'))
                    row['plans'].append(dict(goal=g, recipe=recipe, proof=proof, ok=ok,
                                             trials=status['trials'], proposed=status['proposed'],
                                             searchMs=1000*(selected-start), executeMs=1000*(end-selected)))
                predictions.append((model, row))
                case['rows'].append(row)
        # Evaluation-only motion. No query state/command enters estimation.
        target = track(truth, demo.ticks, test, ids)
        assert target is not None and fingerprint(truth) == hidden
        for model, row in predictions:
            row.update(diagnose(model, truth, demo, (test, target), ids))
            assert row['probeRMSE'] is not None
        report['cases'].append(case)
        if (idx+1)%10 == 0:
            print(idx+1, meta['block'], round(perf_counter()-begin, 1), flush=True)
        if (idx+1)%40 == 0:
            partial.write_text(json.dumps(report, separators=(',', ':'), allow_nan=False))
    report['seconds'] = perf_counter()-begin
    report['peakMiB'] = torch.cuda.max_memory_allocated()/2**20
    (OUT/'evaluation.json').write_text(json.dumps(report, separators=(',', ':'), allow_nan=False)+'\n')
    partial.unlink(missing_ok=True)


if __name__ == '__main__':
    main()
