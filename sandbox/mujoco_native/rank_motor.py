"""Shared, nominal-only proposal banks and reconstruction of the original adaptive traces."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import copy
from hashlib import sha256
import json
import math
from time import perf_counter
from types import SimpleNamespace

from blind_panel import OUT as IMPORT, source, BUDGET, STAGES
from motor_study_data import OUT, CACHE, SEEDS, example
from scenario import Search, build_recipe
from worker import state, controller
from verify_blind import private_model
from v2_adapter import mj, np, moving_bodies

DEST = OUT.parent/'afterimage-ranking'
PARTS = CACHE/'ranking'
METHODS = ('linear', 'analytic', 'residual', 'direct')
PLANNERS = (3181, 8117, 17431)


def inputs(case):
    if case['block'] == 'imported':
        world = case['family']
        rows = json.loads((IMPORT/'native-runs.json').read_bytes())['calibrations']
        c, = [r for r in rows if r['world'] == world and r['shift'] == case['shift']]
        protocol = json.loads((IMPORT/'protocol.json').read_bytes())['worlds'][world]
        assert case['demo'] == c['demo'] and case['xml'] == protocol['sha256']
        return source(world).m, private_model(c), protocol['tasks']
    base, truth, demo, _, _, digest = example('test', case['family'], case['actuator'], case['index'])
    assert case['demo'] == demo.digest() and case['xml'] == digest
    j = base.joint('drive').id
    angle = base.jnt_type[j] == mj.mjtJoint.mjJNT_HINGE
    tasks = [dict(steps=t, rules=[dict(kind='joint', a=j, value=r if angle else x,
                 tolerance=math.pi/36 if angle else .01)]) for t, r, x in [(54, .38, .09), (87, -.68, -.18)]]
    return base, truth, tasks


def restored(base, row):
    m = copy(base)
    ids = moving_bodies(m)
    m.body_mass[ids] = row['mass']
    m.body_inertia[ids] = row['inertia']
    m.opt.gravity[:] = row['gravity']
    m.geom_friction[:, 0] = row['friction']
    mj.mj_setConst(m, mj.MjData(m))
    return m


def job_for(m, task, seed):
    s = SimpleNamespace(m=m, samples={0: state(m, mj.MjData(m))})
    query = dict(start=0, steps=task['steps'], mode='direct', kp=42, kd=9, budget=BUDGET,
                 stages=STAGES, rules=task['rules'], seed=seed, strategy='native')
    return Search(s, query, controller)


def schedule(recipe):
    stages = np.asarray([recipe['values']] + [r['values'] for r in recipe['schedule']])
    assert len(stages) in (1, STAGES)
    return stages if len(stages) == STAGES else np.repeat(stages, STAGES, axis=0)


def shared(base, task, seed):
    """Continue the original public adaptive generator past first success to fill 49 slots."""
    job = job_for(base, task, seed)
    bank = [schedule(job.hold)]
    job.tried = 1
    for _ in range(BUDGET-1):
        values = job.candidate()
        assert values is not None
        recipe = build_recipe(values, job.steps, job.params)
        result = job.assess(recipe)
        job.tried += 1
        if result is not None:
            job.elite.append((result['loss'], values))
            job.elite.sort(key=lambda x: x[0])
            del job.elite[6:]
        bank.append(schedule(recipe))
    return np.stack(bank)


def margin(rule, x):
    """Signed distance in units of that predicate's tolerance/scale. Positive is inside."""
    k, target = rule['kind'], rule['value']
    if k == 'joint':
        return 1 - abs(x-target)/rule['tolerance']
    if k == 'displace':
        return 1 - abs(x-target)/min(.01, .1*target)
    if k == 'near':
        return 1 - x/target
    assert k in ('move', 'height')
    value = (x-target)/max(.05, abs(target))
    return -1e-15 if k == 'height' and value == 0 else value


class Runner:
    """Native ticks from reset, with a separate kinematics buffer for height predicates."""
    def __init__(self, m, task):
        self.m, self.d, self.v = m, mj.MjData(m), mj.MjData(m)
        self.rules = task['rules']
        self.height = next((r['a'] for r in self.rules if r['kind'] == 'height'), None)
        ticks = task['steps']
        self.lengths = np.diff(np.arange(STAGES+1)*ticks//STAGES).tolist()
        mj.mj_forward(m, self.v)
        self.start = self.v.xpos.copy()
        self.steps = ticks

    def run(self, action, trace):
        m, d, v = self.m, self.d, self.v
        mj.mj_resetData(m, d)
        low = self.start[self.height, 2] if self.height is not None else None
        bits = 0
        for u, count in zip(action, self.lengths, strict=True):
            d.ctrl[:] = u
            if not trace and low is None:
                mj.mj_step(m, d, nstep=count)
                continue
            for _ in range(count):
                mj.mj_step(m, d)
                if trace:
                    # Contacts in the solver's last dynamics evaluation of this tick.
                    bits <<= 1
                    if d.ncon and d.contact.dist.min() <= 0:
                        bits |= 1
                if low is not None:
                    v.qpos[:] = d.qpos
                    mj.mj_kinematics(m, v)
                    low = min(low, v.xpos[self.height, 2])
        if d.warning.number.any() or not np.isfinite(d.qpos).all():
            return -np.inf, bits
        v.qpos[:] = d.qpos
        mj.mj_kinematics(m, v)
        margins = []
        for r in self.rules:
            k, a = r['kind'], r['a']
            if k == 'joint':
                x = d.qpos[m.jnt_qposadr[a]]
            elif k in ('displace', 'move'):
                axis = r['axis']
                x = (v.xpos[a, abs(axis)-1]-self.start[a, abs(axis)-1])*np.sign(axis)
            elif k == 'near':
                x = np.linalg.norm(v.xpos[a]-v.xpos[r['b']])
            else:
                assert k == 'height' and r['sign'] == 1 and r['always']
                x = low
            margins.append(margin(r, x))
        return min(margins), bits


def original(m, task, seed, saved, truth, cache):
    """Find out whether any previously visited action would actually have worked."""
    job = job_for(m, task, seed)
    history = []
    assess = job.assess

    def capture(recipe):
        history.append(schedule(recipe))
        return assess(recipe)
    job.assess = capture
    while not job.finished:
        job.batch()
    assert job.winner == saved['recipe'] and len(history) == saved['trials']
    def success(action):
        key = action.tobytes()
        if key not in cache:
            cache[key] = truth.run(action, False)[0]
        return cache[key] >= 0
    assert bool(job.winner and success(history[-1])) == saved['ok']
    return next((i for i, a in enumerate(history) if success(a)), -1)


def collect(index, case):
    base, hidden, tasks = inputs(case)
    # One job per physical case, preserving all seed and method pairings.
    shape = (len(SEEDS), len(tasks), BUDGET)
    scores = np.empty((*shape, len(METHODS)+1))
    masks = np.zeros((*scores.shape, (max(t['steps'] for t in tasks)+7)//8), dtype=np.uint8)
    actions = np.empty((*shape, STAGES, base.nu))
    visited = np.empty((*shape[:2], len(METHODS)), dtype=np.int16)
    for g, task in enumerate(tasks):
        oracle = Runner(hidden, task)
        cache = {}
        for k, (seed, planner) in enumerate(zip(SEEDS, PLANNERS, strict=True)):
            bank = shared(base, task, planner)
            actions[k, g] = bank
            rows = {r['method']: r for r in case['rows'] if r['seed'] == seed}
            assert set(rows) == set(METHODS)
            models = [restored(base, rows[method]) for method in METHODS]
            for j, engine in enumerate([Runner(m, task) for m in models] + [oracle]):
                for i, action in enumerate(bank):
                    value, bits = engine.run(action, True)
                    scores[k, g, i, j] = value
                    masks[k, g, i, j] = np.frombuffer(bits.to_bytes(masks.shape[-1], 'little'), np.uint8)
                    if engine is oracle:
                        cache[action.tobytes()] = value
            for j, name in enumerate(METHODS):
                assert planner == rows[name]['planSeed']
                visited[k, g, j] = original(models[j], task, planner, rows[name]['plans'][g], oracle, cache)
    assert np.isfinite(scores).all()
    np.savez_compressed(PARTS/f'{index}.npz', scores=scores, masks=masks, actions=actions,
                        steps=np.array([t['steps'] for t in tasks]), visited=visited)
    return index


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    raw = (OUT/'evaluation.json').read_bytes()
    assert sha256(raw).hexdigest() == json.loads((DEST/'frozen.json').read_bytes())['sha256']
    cases = json.loads(raw)['cases']
    PARTS.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    # Start long imported cases first to avoid a serial tail.
    order = [i for i in reversed(range(len(cases))) if not args.resume or not (PARTS/f'{i}.npz').exists()]
    with ProcessPoolExecutor(max_workers=5) as pool:
        futures = {pool.submit(collect, i, cases[i]): i for i in order}
        for n, result in enumerate(as_completed(futures), 1):
            if result.exception():
                print('Failed case', futures[result], result.exception(), flush=True)
            elif n % 10 == 0 or n == len(order):
                print('Finished', n, '/', len(order), round(perf_counter()-start, 1), flush=True)
        for f in futures:
            f.result()
    combined = {}
    for i in range(len(cases)):
        with np.load(PARTS/f'{i}.npz') as p:
            for key in p.files:
                combined[f'{key}_{i}'] = p[key]
    np.savez_compressed(DEST/'banks.npz', **combined)


if __name__ == '__main__':
    main()
