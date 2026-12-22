"""Independent splits for decision training. Workers simulate without loading CUDA."""
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter
import json

from motor_study_data import (TRAIN, UNSEEN, SEEN, HELD, SHIFTS, SEEDS, make_case, ROOT)
from rank_motor import Runner, job_for, schedule, restored
from scenario import build_recipe
from model import mj, np
from v2_adapter import moving_bodies

CACHE = ROOT/'runs/decision-study'
OUT = ROOT/'docs/evidence/afterimage-decision-study'
WEIGHTS = ROOT/'artifacts/decision-study'
SIZES = {'train': 64, 'validation': 12, 'test': 8}
NAMESPACE = 673919
HEAD_SEEDS = (12071, 22147, 33113)
PLANNERS = (3181, 8117, 17431)
K, STEPS = 19, 180
CAP = 20 + (5*K-1) + 1
CONVENTIONAL = (CAP-5)//2
assert CAP == 115 == 5+2*CONVENTIONAL
assert set(TRAIN).isdisjoint(UNSEEN) and set(HELD).isdisjoint(SEEN)


def specs(split):
    for family in TRAIN+UNSEEN:
        for actuator in SEEN+HELD:
            familiar = family in TRAIN and actuator in SEEN
            if familiar != (split != 'test'):
                continue
            for i in range(SIZES[split]):
                yield split, family, actuator, i


def case(spec):
    split, f, a, i = spec
    assert 0 <= i < SIZES[split]
    assert (f in TRAIN and a in SEEN) == (split != 'test')
    key = [NAMESPACE, list(SIZES).index(split), (TRAIN+UNSEEN).index(f), i]
    m, truth, demo, _, _, xml = make_case(f, a, i, key)
    assert m.opt.timestep == 1/120 and demo.ticks[-1] == STEPS
    assert (m.na > 0) == (a == 'filter')
    return m, truth, demo, xml


def task(m, g):
    j = m.joint('drive').id
    hinge = m.jnt_type[j] == mj.mjtJoint.mjJNT_HINGE
    value = (.38, -.68)[g] if hinge else (.09, -.18)[g]
    return dict(steps=STEPS, rules=[dict(kind='joint', a=j, value=value,
                                         tolerance=np.pi/36 if hinge else .01)])


def properties(m):
    ids = moving_bodies(m)
    return dict(mass=m.body_mass[ids].tolist(), inertia=m.body_inertia[ids].tolist(),
                gravity=m.opt.gravity.tolist(), friction=m.geom_friction[:, 0].tolist())


def label(item):
    spec, meta, estimates = item
    base, truth, demo, xml = case(spec)
    assert demo.digest() == meta['demo'] and meta['xml'] == xml
    models = [restored(base, p) for p in estimates]
    data = []
    for g in (0, 1):
        goal = task(base, g)
        job = job_for(base, goal, meta['planner'])
        # The same public proposal stream as the live planner. Never update
        # the generator from hidden labels or predictions from the four fits.
        bank = [schedule(job.hold)]
        job.tried = 1
        while len(bank) < K:
            values = job.candidate()
            assert values is not None
            recipe = build_recipe(values, STEPS, job.params)
            result = job.assess(recipe)
            job.tried += 1
            if result is not None:
                job.elite.append((result['loss'], values))
                job.elite.sort(key=lambda pair: pair[0])
                del job.elite[6:]
            bank.append(schedule(recipe))
        margins = np.empty((K, 4), np.float32)
        contact = np.zeros((K, 4, STEPS), bool)
        for j, model in enumerate(models):
            run = Runner(model, goal)
            for n, action in enumerate(bank):
                value, bits = run.run(action, True)
                margins[n, j] = value
                packed = np.frombuffer(bits.to_bytes((STEPS+7)//8, 'little'), np.uint8)
                contact[n, j] = np.unpackbits(packed, bitorder='little')[:STEPS][::-1]
        # Truth is kept entirely separate until the loss or validation step.
        oracle = Runner(truth, goal)
        y = np.array([oracle.run(a, False)[0] for a in bank], np.float32)
        assert np.isfinite(y).all() and np.isfinite(margins).all(), spec
        data.append(dict(actions=np.asarray(bank, np.float32), margins=margins, contact=contact, truth=y))
    return spec, meta, data


def main():
    import torch
    from decision_planner import DecisionRuntime
    from afterimage_wm.gen2_live.checkpoint import digest, REPORT
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    CACHE.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    runtime = DecisionRuntime()
    start = perf_counter()
    manifest = {}
    with ProcessPoolExecutor(max_workers=3) as pool:
        for split in ('train', 'validation'):
            pending = []
            for idx, spec in enumerate(specs(split)):
                m, _, demo, xml = case(spec)
                seed = SEEDS[spec[-1] % 3]
                planner = runtime.calibrate(m, demo, seed)
                meta = dict(xml=xml, demo=demo.digest(), seed=seed, planner=PLANNERS[spec[-1] % 3])
                pending.append(pool.submit(label, (spec, meta, [properties(v) for v in planner.models])))
                if (idx+1) % 32 == 0:
                    print(split, idx+1, round(perf_counter()-start, 1), flush=True)
            groups, records = {}, []
            for future in pending:
                spec, meta, rows = future.result()
                records.append(dict(spec=spec, **meta))
                groups.setdefault(rows[0]['actions'].shape[-1], []).extend(rows)
            for nu, rows in groups.items():
                file = CACHE/f'{split}-{nu}.npz'
                arrays = {key: np.stack([r[key] for r in rows]) for key in rows[0]}
                np.savez_compressed(file, **arrays)
                hits = (arrays['truth'] >= 0).sum(1)
                print(split, nu, 'banks', len(rows), 'hits', int(hits.sum()), 'mixed', int(((hits>0)&(hits<K)).sum()))
            manifest[split] = records
    old = json.loads((ROOT/'docs/evidence/afterimage-motor-study/training.json').read_bytes())
    for r in old['runs']:
        engine = runtime.engines[r['mode'], r['seed']]
        assert digest(engine.encoder.state_dict()) == r['weights']
    assert digest(engine.backbone.state_dict()) == REPORT['weights']
    assert {x['xml'] for x in manifest['train']}.isdisjoint(x['xml'] for x in manifest['validation'])
    (OUT/'inputs.json').write_text(json.dumps(manifest, separators=(',', ':'))+'\n')
    print('Data ready', round(perf_counter()-start, 1), flush=True)


if __name__ == '__main__':
    main()
