"""No optimization. Exercise the motor adapter, then evaluate on held-out commands."""
from dataclasses import replace
import json
from pathlib import Path

import torch

from blind_panel import SHIFTS, excitation, source
from blind_search import fingerprint
from demo_physics import Demo, adapt, residual, track
from mass_intervention import baseline
from model import mj, np
from motor_adapter import MotorV2, observe, scaled
from motor_replay import CHANNELS, Schedule, replay
from trace_context import sphere
from v2_adapter import moving_bodies
from verify_blind import private_model, demo_check
from afterimage_wm.gen2_live.checkpoint import REPORT, digest

DEST = Path(__file__).resolve().parents[2] / 'docs/evidence/afterimage-motor-v2'
TICKS = np.arange(10, 181, 10)


def compiled(body, actuators='', options='gravity="0 0 0"'):
    return mj.MjModel.from_xml_string(f"""
      <mujoco><option timestep="{1/120}" {options}/>
      <worldbody>{body}</worldbody><actuator>{actuators}</actuator></mujoco>""")


def expect_rejection(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError('Malformed input accepted')


def channel(trace, name):
    return trace.actions[..., CHANNELS.index(name)]


def controls(runtime):
    base = sphere(1.)
    orig = fingerprint(base)
    samples = []
    # Same total impulse with the first and last tick in one interval distinguished.
    for duration in (1, 10, 180):
        u = np.zeros((180, 3))
        u[:duration, 0] = 120 / duration
        s = Schedule(TICKS, u)
        r = replay(base, s, capture=True)
        np.testing.assert_allclose(channel(r, 'impulse').sum(axis=0), [1., 0, 0, 0, 0, 0])
        if duration == 1:
            late = replay(base, Schedule(TICKS, np.roll(u, 9, axis=0)), capture=True)
            np.testing.assert_allclose(channel(late, 'impulse'), channel(r, 'impulse'))
            assert channel(late, 'firstMoment')[0, 0] > 0 > channel(r, 'firstMoment')[0, 0]
        for mass in (.65, 1., 1.5):
            obs = replay(sphere(mass), s)
            out, info = runtime.infer(base, s, obs)
            assert info['simulations'] == 5 and info['supported'] == [[True, True, False]]
            assert info['accepted'] == (mass != 1.)
            np.testing.assert_allclose(out.body_mass[1], mass, rtol=1e-6)
            samples.append(dict(ticks=duration, mass=mass, estimate=out.body_mass[1]))
    # Time-varying Cartesian force and changed gravity under nonuniform sampling.
    load = np.zeros((180, 2, 6))
    load[:, 1, 1] = np.sin(np.arange(180) * .03)
    s = Schedule(np.array([5, 7, 21, 60, 108, 180]), np.zeros_like(u), wrenches=load)
    truth = scaled(base, moving_bodies(base), np.log([1.3, .8, 1.]))
    obs = replay(truth, s)
    e = observe(base, s, obs)
    assert np.any(channel(e.trace, 'cartesian'))
    np.testing.assert_allclose(e.trace.dt, np.diff(s.ticks, prepend=0)/120)
    model, _ = runtime.infer(base, s, obs)
    np.testing.assert_allclose(model.body_mass[1], 1.3, rtol=1e-6)
    np.testing.assert_allclose(model.opt.gravity, truth.opt.gravity, rtol=1e-6)
    # Probe the randomly initialized latent path independently of zero output heads.
    clip = e.tensors()
    scene, prepared = runtime.prepare(base)
    result = runtime.encoder(scene, prepared, clip)
    masked = runtime.encoder(scene, prepared, replace(clip, actions=torch.zeros_like(clip.actions)))
    assert not torch.allclose(masked.code, result.code)
    torch.testing.assert_close(result.attention.sum(-1), torch.ones(1, device='cuda'))
    raw = runtime.encoder(scene, prepared, clip, use_prior=False)
    assert not raw.log_mass.any() and not raw.log_gravity and not raw.log_friction
    # Constant vertical acceleration alone cannot distinguish gravity and unknown mass.
    vertical = np.zeros_like(u)
    vertical[:, 2] = 2.
    s = Schedule(TICKS, vertical)
    ambiguous, info = runtime.infer(base, s, replay(sphere(1.5), s))
    assert not np.any(info['supported']) and fingerprint(ambiguous) == orig
    assert fingerprint(base) == orig
    expect_rejection(lambda: replay(base, Schedule(np.array([10, 10]), u)))
    expect_rejection(lambda: replay(base, Schedule(TICKS, u[:-1])))
    expect_rejection(lambda: replay(base, Schedule(TICKS, np.full_like(u, np.nan))))
    expect_rejection(lambda: observe(base, s, np.full((18, 1, 3), np.nan)))
    return samples


def torque(runtime):
    # A hinge with an offset COM makes rotation visible in a position-only recording.
    arm = '<body><joint name="j" axis="0 0 1"/><geom type="box" pos=".4 0 0" size=".4 .04 .04" mass="1"/></body>'
    m = compiled(arm, '<motor joint="j" gear="-2" forcerange="-.1 .1" forcelimited="true"/>')
    held = Schedule.held(TICKS, np.full((18, 1), .6))
    r = replay(m, held, capture=True)
    np.testing.assert_allclose(channel(r, 'command'), -1.2)
    np.testing.assert_allclose(channel(r, 'motor'), -.2)
    assert channel(r, 'angular').all()
    bare = compiled(arm)
    tau = Schedule(TICKS, np.zeros((180, 0)), generalized=np.full((180, 1), -.2))
    direct = replay(bare, tau, capture=True)
    np.testing.assert_allclose(r.positions, direct.positions)
    np.testing.assert_allclose(channel(direct, 'direct'), -.2)
    truth = scaled(bare, moving_bodies(bare), np.log([1.28, 1, 1]))
    estimate, info = runtime.infer(bare, tau, replay(truth, tau))
    assert info['accepted'] and abs(estimate.body_mass[1] - 1.28) < .03
    # Equal opposed motors must not look idle.
    opposed = compiled(arm, '<motor joint="j" gear="2"/><motor joint="j" gear="-2"/>')
    s = Schedule.held(TICKS, np.ones((18, 2)))
    c = replay(opposed, s, capture=True)
    assert not channel(c, 'effort').any() and (channel(c, 'absMotor') == 4).all()
    # Pure spin at the COM is invisible to a position-only sensor.
    centered = compiled(arm.replace('pos=".4 0 0"', 'pos="0 0 0"'))
    obs = replay(scaled(centered, np.array([1]), np.log([1.28, 1, 1])), tau)
    _, spin = runtime.infer(centered, tau, obs)
    assert not np.any(spin['supported']) and not spin['accepted']
    return float(estimate.body_mass[1])


def payload(runtime):
    base = compiled(''.join(f'<body pos="0 {i} 0"><joint type="slide" axis="1 0 0" name="j{i}"/>'
                            '<geom type="sphere" size=".1" mass="1"/></body>' for i in range(2)),
                    '<motor joint="j0"/><motor joint="j1"/>')
    ids = moving_bodies(base)
    truth = scaled(base, ids, np.log([.8, 1.6, 1., 1.]))
    s = Schedule.held(TICKS, np.tile([1., -.6], (18, 1)))
    estimate, info = runtime.infer(base, s, replay(truth, s), local_mass=True)
    np.testing.assert_allclose(estimate.body_mass, truth.body_mass, rtol=1e-6)
    assert info['simulations'] == 6
    return estimate.body_mass[ids].tolist()


def friction(runtime):
    # Three sustained drive levels on a sliding block with a free vertical axis.
    base = compiled("""
        <geom type="plane" size="2 2 .1" friction=".3 .005 .0001"/>
        <body pos="0 0 .1">
          <joint type="slide" axis="1 0 0" name="x"/>
          <joint type="slide" axis="0 0 1"/>
          <geom type="box" size=".1 .1 .1" mass="1" friction=".3 .005 .0001"/>
        </body>""", '<motor joint="x"/>', 'gravity="0 0 -9.81"')
    base.opt.timestep = .002
    s = Schedule.held(np.arange(25, 451, 25), np.repeat([[8.], [3.], [6.]], 6, axis=0))
    measurements = []
    for ratio in (.8, 1.2):
        truth = scaled(base, moving_bodies(base), np.log([1., 1., ratio]))
        calibrated, info = runtime.infer(base, s, replay(truth, s))
        estimate = calibrated.geom_friction[0, 0] / base.geom_friction[0, 0]
        assert info['accepted'] and abs(estimate - ratio) < abs(1 - ratio)
        measurements.append(dict(ratio=ratio, estimate=estimate))
    return measurements


def score(model, truth, ids, probe, target):
    y = replay(model, probe)
    return dict(massLogMAE=float(np.mean(abs(np.log(model.body_mass[ids]/truth.body_mass[ids])))),
                gravityError=float(np.linalg.norm(model.opt.gravity - truth.opt.gravity)),
                frictionMAE=float(abs(model.geom_friction[:, 0]-truth.geom_friction[:, 0]).mean()),
                probeRMSE=residual(y, target))


def evaluate(runtime, base, demo, probe, truth, *, local=False):
    ids = moving_bodies(base)
    start, clip = fingerprint(base), demo.digest()
    schedule = Schedule.held(demo.ticks, demo.commands)
    trace = replay(base, schedule, capture=True)
    np.testing.assert_allclose(trace.positions, track(base, demo.ticks, demo.commands, ids),
                               atol=1e-10, rtol=0)
    assert trace.actions.shape == (len(demo.ticks), base.nv, len(CHANNELS))
    # Only the public model and demonstration enter adaptation.
    frozen = {'nominal': (base, {})}
    arms = ['linear', 'motor_v2', 'v2']
    if local:
        arms.append('motor_v2_local')
    for arm in arms:
        model, info = adapt(base, demo, arm, motor=runtime)
        expected = {'v2': 1, 'linear': 5, 'motor_v2': 5, 'motor_v2_local': len(ids)+4}
        assert info['simulations'] == expected[arm]
        assert fingerprint(base) == start and demo.digest() == clip
        frozen[arm] = model, info
    assert not np.array_equal(probe.controls, schedule.controls)
    target = replay(truth, probe)
    return {arm: dict(**score(m, truth, ids, probe, target), **info)
            for arm, (m, info) in frozen.items()}


def fresh(runtime):
    rows = []
    # New MJCFs with varying topology, transmissions, geometries and motor schedules.
    for i in range(6):
        rng = np.random.default_rng(41937+i)
        n = 2 + i % 3
        body, motors = '', ''
        length = 0.
        for j in range(n):
            body += f'<body pos="{length} 0 0">'
            length, mass = rng.uniform(.18, .5), rng.uniform(.5, 1.6)
            body += f'<joint name="j{j}" axis="0 0 1" damping=".12"/>'
            body += (f'<geom type="capsule" size=".025" fromto="0 0 0 {length} 0 0" '
                     f'mass="{mass}" contype="0" conaffinity="0"/>')
            if (j+i) % 2:
                motors += f'<position joint="j{j}" kp="1.4" kv=".25"/>'
            else:
                motors += f'<motor joint="j{j}" gear="{rng.choice([-1., 1.]) * rng.uniform(.2, .8)}"/>'
        body += '</body>' * n
        base = compiled(body, motors)
        ids = moving_bodies(base)
        cmds, test = [np.repeat(rng.uniform(-.4, .4, (6, n)), 3, axis=0) for _ in range(2)]
        for shift in ('mass', 'payload'):
            ratios = np.ones(n+2)
            if shift == 'mass':
                ratios[:n] = .72 if i % 2 else 1.42
            else:
                ratios[i % n] = 1.65
            truth = scaled(base, ids, np.log(ratios))
            demo = Demo(TICKS, cmds, track(truth, TICKS, cmds, ids))
            result = evaluate(runtime, base, demo, Schedule.held(TICKS, test), truth, local=True)
            rows.append(dict(world=i, shift=shift, links=n, demo=demo.digest(), results=result))
    return rows


def imported(runtime):
    panel, records, _ = baseline()
    rows = []
    for i, world in enumerate(panel):
        base = source(world).m
        ticks, commands = excitation(base, i)
        probe = Schedule.held(*excitation(base, i, 1))
        for shift in SHIFTS:
            c = records[world, shift]
            truth = private_model(c)
            demo_check(truth, c)
            demo = Demo(ticks, commands, np.array(c['positions']))
            assert demo.digest() == c['demo']
            results = evaluate(runtime, base, demo, probe, truth)
            for key in ('linear', 'nominal', 'v2'):
                np.testing.assert_allclose(results[key]['probeRMSE'], c['estimates'][key]['probeRMSE'],
                                           rtol=1e-6, atol=1e-9)
            rows.append(dict(world=world, shift=shift, demo=demo.digest(), results=results))
    return rows


def summarize(rows):
    stats = {}
    for arm in rows[0]['results']:
        scores = [row['results'][arm] for row in rows]
        stats[arm] = {k: float(np.median([s[k] for s in scores]))
                      for k in ('massLogMAE', 'probeRMSE', 'gravityError', 'frictionMAE')}
        stats[arm]['medianMs'] = float(np.median([s.get('ms', 0) for s in scores]))
        stats[arm]['betterThanNominal'] = sum(r['results'][arm]['probeRMSE'] <
                                              r['results']['nominal']['probeRMSE'] - 1e-9 for r in rows)
    return stats


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    runtime = MotorV2()
    initial = digest(runtime.encoder.state_dict())
    assert all(not p.requires_grad for p in runtime.encoder.parameters())
    report = dict(device=torch.cuda.get_device_name(), checkpoint=REPORT['weights'],
                  encoder=initial, extraParameters=sum(p.numel() for p in runtime.encoder.parameters()))
    report['flight'] = controls(runtime)
    report['torqueMass'] = torque(runtime)
    report['independentSliders'] = payload(runtime)
    report['friction'] = friction(runtime)
    # Exclude the initial CUDA/checkpoint load from legacy calibration times too.
    warm = sphere(1.)
    rest = np.zeros((18, 3))
    adapt(warm, Demo(TICKS, rest, track(warm, TICKS, rest, moving_bodies(warm))), 'v2')
    print('Pulse, loads, ambiguity, clipping, torque, timing and payload checks passed.')
    for name, fn in [('fresh', fresh), ('imported', imported)]:
        rows = fn(runtime)
        report[name] = dict(rows=rows, summary=summarize(rows))
        print(name, report[name]['summary'])
    assert digest(runtime.encoder.state_dict()) == initial
    assert digest(runtime.backbone.state_dict()) == REPORT['weights']
    report['peakAllocatedMiB'] = torch.cuda.max_memory_allocated() / 2**20
    DEST.mkdir(parents=True, exist_ok=True)
    (DEST/'results.json').write_text(json.dumps(report, allow_nan=False, indent=2) + '\n')


if __name__ == '__main__':
    main()
