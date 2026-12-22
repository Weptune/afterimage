"""Deterministic motor study. Generate training and validation inputs without CUDA."""
from hashlib import sha256
from pathlib import Path
import json
from time import perf_counter
from concurrent.futures import ProcessPoolExecutor

from model import mj, np
from motor_adapter import observe, scaled
from motor_replay import Schedule
from demo_physics import Demo, track
from v2_adapter import encode, moving_bodies

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / 'runs/motor-study'
OUT = ROOT / 'docs/evidence/afterimage-motor-study'
TRAIN = ('sled', 'arm', 'spring_pair', 'pendulum')
UNSEEN = ('cart_pole', 'telescope', 'suspended_load')
SEEN = ('motor', 'position')
HELD = ('velocity', 'filter')
SHIFTS = ('mass', 'mixed', 'payload', 'mixed_local')
SEEDS = (1759, 5711, 8923)
TICKS = np.arange(10, 181, 10)
SIZES = {'train': 192, 'validation': 24, 'test': 8}
assert set(TRAIN).isdisjoint(UNSEEN) and set(SEEN).isdisjoint(HELD)


def panel():
    for family in TRAIN + UNSEEN:
        for actuator in SEEN + HELD:
            if family in TRAIN and actuator in SEEN:
                continue
            block = 'both' if family in UNSEEN and actuator in HELD else (
                'family' if family in UNSEEN else 'actuator')
            for i in range(SIZES['test']):
                yield block, family, actuator, i


def xml_for(family, actuator, rng):
    """Inputs are SI. Each actuator type gets its own physical control range."""
    m, load = rng.uniform(.65, 1.35, 2)
    length = rng.uniform(.22, .5)
    damping = rng.uniform(.06, .24)
    mu = rng.uniform(.14, .4)
    floor = ''
    tendon = ''
    x = '<joint name="drive" type="slide" axis="1 0 0"/>'
    z = '<joint type="slide" axis="0 0 1"/>'
    hinge = '<joint name="drive" axis="0 1 0"/>'
    box = f'<geom type="box" mass="{m}" size=".12 .08 .06"/>'
    def bar(mass, vector):
        return f'<geom type="capsule" size=".026" mass="{mass}" fromto="0 0 0 {vector}"/>'
    if family == 'sled':
        floor = '<geom type="plane" size="3 3 .1"/>'
        body = f'<body pos="0 0 .06">{x}{z}{box}</body>'
    elif family == 'spring_pair':
        body = (f'<body>{x}{box}</body><body pos="0 .4 0">'
                f'<joint name="passive" type="slide" axis="1 0 0"/>'
                f'<geom type="sphere" size=".07" mass="{load}"/></body>')
        tendon = (f'<tendon><fixed stiffness="{rng.uniform(4, 24)}" damping=".3">'
                  '<joint joint="drive" coef="1"/><joint joint="passive" coef="-1"/></fixed></tendon>')
    elif family in ('arm', 'pendulum'):
        body = f'<body>{hinge}{bar(m, f"0 0 -{length}")}'
        if family == 'arm':
            body += (f'<body pos="0 0 -{length}"><joint name="tip" axis="0 1 0"/>'
                     f'{bar(load, f"0 0 -{length*.82}")}</body>')
        body += '</body>'
    elif family == 'cart_pole':
        body = (f'<body>{x}{box}<body pos="0 0 .07"><joint axis="0 1 0"/>'
                f'{bar(load, f"0 0 {length}")}</body></body>')
    elif family == 'telescope':
        body = (f'<body><joint name="drive" axis="0 0 1"/>{bar(m, f"{length} 0 0")}'
                f'<body pos="{length} 0 0"><joint type="slide" axis="1 0 0" stiffness="32" '
                'limited="true" range="-.06 .12"/>'
                f'<geom type="sphere" mass="{load}" size=".065"/></body></body>')
    else:
        assert family == 'suspended_load'
        floor = '<geom type="plane" size="3 3 .1"/>'
        # A sliding contact base, mast and a suspended passive load.
        body = (f'<body pos="0 0 .06">{x}{z}{box}'
                f'<geom type="capsule" size=".02" mass=".15" fromto="0 0 0 0 0 .75"/>'
                f'<body pos="0 0 .75"><joint axis="0 1 0"/>{bar(load, f"0 0 -{length}")}'
                '</body></body>')

    actuators = []
    for joint in (['drive', 'tip'] if family == 'arm' else ['drive']):
        angular = family in ('arm', 'pendulum', 'telescope')
        strength = (2.4 if angular else 10.) * rng.uniform(.8, 1.2)
        if family == 'suspended_load':
            strength *= 1.65
        if actuator == 'motor':
            tag, bound = f'motor gear="{strength}"', 1.
        elif actuator == 'position':
            tag, bound = ('position kp="5" kv=".65"', 1.2) if angular else ('position kp="32" kv="4"', .65)
        elif actuator == 'velocity':
            # Preserve 2.55 Nm at rest with a gentler feedback gain on small
            # inertias. Limit output torque on fast reversals at the 120 Hz tick.
            tag, bound = ('velocity kv=".3" forcelimited="true" forcerange="-3 3"', 8.5) if angular else ('velocity kv="8"', 2.1)
        else:
            assert actuator == 'filter'
            tag, bound = (f'general gear="{strength}" dyntype="filterexact" '
                          f'dynprm="{rng.uniform(.04, .13)}"'), 1.
        actuators.append(f'<{tag} joint="{joint}" ctrllimited="true" ctrlrange="{-bound} {bound}"/>')
    return (f'<mujoco><option timestep="{1/120}" gravity="0 0 -9.81"/>'
            f'<default><joint damping="{damping}"/><geom friction="{mu} .005 .0001"/></default>'
            f'<worldbody>{floor}{body}</worldbody>{tendon}<actuator>{"".join(actuators)}</actuator></mujoco>')


def example(split, family, actuator, i):
    assert 0 <= i < SIZES[split]
    if split != 'test':
        assert family in TRAIN and actuator in SEEN
    else:
        assert family in UNSEEN or actuator in HELD
    # Matching geometry across actuator types wherever the physical family is shared.
    key = [41329, list(SIZES).index(split), (TRAIN + UNSEEN).index(family), i]
    return make_case(family, actuator, i, key)


def make_case(family, actuator, i, key):
    """Share physical draws while keeping study-specific seed namespaces separate."""
    xml = xml_for(family, actuator, np.random.default_rng(key))
    base = mj.MjModel.from_xml_string(xml)
    ids = moving_bodies(base)
    rng = np.random.default_rng(key + [947])
    shift = SHIFTS[i % len(SHIFTS)]
    factors = np.zeros(len(ids) + 2)
    direction = -1 if (i // len(SHIFTS)) % 2 else 1
    if shift == 'payload':
        factors[rng.integers(len(ids))] = rng.uniform(.32, .69)
    else:
        factors[:-2] = direction * rng.uniform(.25, .5)
        if shift == 'mixed_local':
            factors[:-2] = rng.uniform(-.48, .48, len(ids))
        if shift.startswith('mixed'):
            factors[-2:] = rng.uniform(-.45, .45, 2)
    truth = scaled(base, ids, factors)
    bound = base.actuator_ctrlrange[:, 1]
    commands, test = [np.repeat(rng.uniform(-.8, .8, (6, base.nu)) * bound, 3, axis=0)
                      for _ in range(2)]
    demo = Demo(TICKS, commands, track(truth, TICKS, commands, ids))
    assert not np.array_equal(test, commands)
    return base, truth, demo, test, factors, sha256(xml.encode()).hexdigest()


def generate(spec):
    split, family, actuator = spec
    rows, hashes = [], []
    for i in range(SIZES[split]):
        m, _, demo, _, factors, digest = example(split, family, actuator, i)
        d = mj.MjData(m)
        mj.mj_forward(m, d)
        geometry = encode(m, d, moving_bodies(m))
        evidence = observe(m, Schedule.held(demo.ticks, demo.commands), demo.positions)
        r = evidence.trace
        target = np.r_[factors[:-2].mean(), factors[-2:]]
        rows.append(dict(geometry=json.dumps(geometry, default=lambda v: v.item()), actions=r.actions, owner=r.owner,
                         parents=r.parents, dt=r.dt, observed=evidence.observed,
                         nominal=r.positions, sensitivity=evidence.sensitivity,
                         prior=evidence.prior, support=evidence.support, target=target))
        hashes.append([digest, demo.digest()])
    file = CACHE / f'{split}-{family}-{actuator}.npz'
    np.savez(file, **{name: np.stack([r[name] for r in rows]) for name in rows[0]})
    return file.stem, hashes


def main():
    start = perf_counter()
    CACHE.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    specs = [(s, f, a) for s in ('train', 'validation') for f in TRAIN for a in SEEN]
    manifest = {}
    with ProcessPoolExecutor(max_workers=3) as pool:
        for name, hashes in pool.map(generate, specs):
            manifest[name] = hashes
            print(name, len(hashes), round(perf_counter()-start, 1), flush=True)
    records = [tuple(item) for rows in manifest.values() for item in rows]
    assert len(set(records)) == len(records)
    (OUT/'inputs.json').write_text(json.dumps(manifest, separators=(',', ':')) + '\n')


if __name__ == '__main__':
    main()
