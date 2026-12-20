"""Trace frozen V2 from motion to mass with paired MuJoCo interventions."""
from pathlib import Path
import json
import sys

import numpy as np
import torch

from blind_panel import SHIFTS, excitation, source
from demo_physics import Demo, residual, track
from mass_intervention import DEST, baseline
from model import mj
from v2_adapter import R, encode, moving_bodies
from verify_blind import demo_check, private_model

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from afterimage_wm.gen2_live.service import REPORT, graph, load
from afterimage_wm.gen2_live.checkpoint import digest


def scene_for(model):
    d = mj.MjData(model)
    mj.mj_forward(model, d)
    return graph(encode(model, d, moving_bodies(model)))


def tensor(x):
    return torch.as_tensor(np.asarray(x) @ R, dtype=torch.float32, device='cuda')


def frozen_trace(net, scene, prepared, positions, reference):
    """Mirror the native adapter. Read activations without modifying them."""
    activations = {}
    def hook(name):
        def record(module, inputs, output):
            if name == 'clip':
                assert inputs[0][..., 15:18].count_nonzero() == 0
                activations['features'] = inputs[0]
            activations[name] = output
        return record
    handles = [getattr(net, name).register_forward_hook(hook(name))
               for name in ('clip', 'temporal', 'mix', 'body_head')]
    ref = tensor(reference)
    try:
        program = net.condition(scene, prepared, tensor(positions), ref, torch.zeros_like(ref),
                                fps=12, prior=False)
    finally:
        for handle in handles:
            handle.remove()
    activations['pooled'] = activations['temporal'].mean(1)
    activations['mass'] = program.properties[:, 0] / scene.properties[:, 0]
    activations['gravity'] = program.gravity
    activations['friction'] = program.properties[:, 1]
    return {k: v.cpu().numpy().astype(float).ravel() for k, v in activations.items()}


def native(net, panel, records):
    rows = []
    stages = ('positions', 'features', 'clip', 'temporal', 'pooled', 'mix', 'body_head', 'mass')
    for index, world in enumerate(panel):
        base = source(world).m
        ids = moving_bodies(base)
        scene = scene_for(base)
        prepared = net.prepare(scene)
        differences = []
        for probe in (0, 1):
            ticks, commands = excitation(base, index, probe)
            ref = track(base, ticks, commands, ids)
            null = frozen_trace(net, scene, prepared, ref, ref)
            differences.append({})
            for shift in SHIFTS:
                c = records[world, shift]
                truth = private_model(c)
                if not probe:
                    demo_check(truth, c)
                    observed = np.array(c['positions'])
                    assert Demo(ticks, commands, observed).digest() == c['demo']
                else:
                    observed = track(truth, ticks, commands, ids)
                actual = frozen_trace(net, scene, prepared, observed, ref)
                if not probe:
                    for label, data in [('v2', actual), ('v2_null', null)]:
                        old = c['estimates'][label]
                        np.testing.assert_allclose(old['maxMassChange'], abs(data['mass'] - 1).max(), atol=2e-6)
                        np.testing.assert_allclose(old['gravity'], data['gravity'][0], atol=2e-5)
                delta = {k: actual[k] - null[k] for k in actual}
                delta['positions'] = (observed - ref).ravel()
                differences[probe][shift] = delta
                if not probe:
                    rows.append(dict(world=world, shift=shift, demo=c['demo'],
                        motionRMSE=residual(observed, ref),
                        relativeChange={k: float(np.linalg.norm(delta[k]) / max(np.linalg.norm(null[k]), 1e-12))
                                        for k in stages[1:]},
                        trueMassRatio=c['draw']['mass'], inferred=actual['mass'].tolist(),
                        null=null['mass'].tolist(), maxDemoEffect=float(abs(delta['mass']).max()),
                        maxCorrection=float(abs(actual['mass'] - 1).max()),
                        gravityEffect=float(delta['gravity'][0]), maxFrictionEffect=float(abs(delta['friction']).max())))
        # Within one XML, retrieve the same hidden variant under a different motor sequence.
        # No classifier or learned metric. Exact ties get fractional credit.
        for row in rows[-len(SHIFTS):]:
            matches = {}
            for k in stages:
                query = differences[1][row['shift']][k]
                distances = np.array([np.linalg.norm(query - differences[0][s][k]) for s in SHIFTS])
                winners = distances == distances.min()
                matches[k] = float(winners[SHIFTS.index(row['shift'])] / winners.sum())
            row['retrieved'] = matches
    uniform = [r for r in rows if r['shift'] == 'mass']
    return dict(rows=rows,
                medianRelativeChange={k: float(np.median([r['relativeChange'][k] for r in rows]))
                                      for k in stages[1:]},
                retrieved={k: sum(r['retrieved'][k] for r in rows) for k in stages},
                medianMotionRMSE=float(np.median([r['motionRMSE'] for r in rows])),
                medianMaxDemoEffect=float(np.median([r['maxDemoEffect'] for r in rows])),
                massOnlyMaxCorrection=max(r['maxCorrection'] for r in uniform),
                massOnlyMedianRequired=float(np.median([abs(r['trueMassRatio'][0] - 1) for r in uniform])))


def sphere(mass):
    return mj.MjModel.from_xml_string(f"""
    <mujoco>
      <option timestep="{1/120}" integrator="Euler"/>
      <worldbody><body pos="0 0 2">
        <freejoint/><geom type="sphere" size=".1" mass="{mass}"/><site name="com"/>
      </body></worldbody>
      <actuator>
        <motor site="com" gear="1 0 0 0 0 0"/>
        <motor site="com" gear="0 1 0 0 0 0"/>
        <motor site="com" gear="0 0 1 0 0 0"/>
      </actuator>
    </mujoco>""")


def flight(mass, impulse, duration):
    """Apply the same total COM impulse over 1, 10 or 180 native steps."""
    model = sphere(mass)
    d = mj.MjData(model)
    forces = np.zeros((180, 3))
    forces[:duration] = impulse / (duration * model.opt.timestep)
    observed = []
    for i, force in enumerate(forces):
        d.ctrl[:] = force
        mj.mj_step(model, d)
        if i % 10 == 9:
            observed.append(d.qpos[:3].copy())
    assert not d.warning.number.any()
    u = forces.reshape(18, 10, 3).sum(1) * model.opt.timestep
    np.testing.assert_allclose(u.sum(0), impulse, atol=1e-10)
    return np.array(observed)[:, None, :], u[:, None, :]


def control(net, masses):
    scene = scene_for(sphere(1.0))
    prepared = net.prepare(scene)
    rows = []
    for duration in (1, 10, 180):
        for impulse in ([1., 0., 0.], [0., -2., 0.], [1., 1., 2.]):
            ref, u = flight(1., np.array(impulse), duration)
            for mass in masses:
                obs, actuated = flight(mass, np.array(impulse), duration)
                np.testing.assert_array_equal(actuated, u)
                # Check force calibration independently against the known linear system.
                np.testing.assert_allclose(obs[-1] - ref[-1],
                    np.array([impulse]) * (1/mass - 1) * (180 - (duration-1)/2) / 120, atol=1e-10)
                estimates = {}
                for label, scale, prior in (('masked', 0, False), ('known', 1, False),
                                            ('known_prior', 1, True), ('masked_prior', 0, True)):
                    p = net.condition(scene, prepared, tensor(obs), tensor(ref), tensor(u * scale),
                                      fps=12, prior=prior)
                    estimates[label] = p.properties[0, 0].item()
                assert estimates['masked'] == estimates['masked_prior']
                if duration == 1:
                    np.testing.assert_allclose(estimates['known_prior'], mass * estimates['known'], rtol=1e-5)
                if duration == 180:
                    assert estimates['known'] == estimates['known_prior']
                rows.append(dict(ticks=duration, impulse=impulse, mass=mass, estimates=estimates))
    summary = {}
    for duration in (1, 10, 180):
        group = [r for r in rows if r['ticks'] == duration]
        summary[duration] = dict(
            meanAbsoluteRelativeError={k: float(np.mean([abs(r['estimates'][k]/r['mass'] - 1)
                                                       for r in group]))
                                       for k in group[0]['estimates']},
            maxCommandEffect=max(abs(r['estimates']['known'] - r['estimates']['masked']) for r in group))
    return dict(summary=summary, rows=rows)


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    panel, records, _ = baseline()
    net = load()
    assert not net.training and not any(p.requires_grad for p in net.parameters())
    data = native(net, panel, records)
    masses = [records[w, 'mass']['draw']['mass'][0] for w in panel]
    sphere_data = control(net, masses)
    assert digest(net.state_dict()) == REPORT['weights']
    report = dict(device=torch.cuda.get_device_name(), weights=REPORT['weights'],
                  native=data, control=sphere_data)
    DEST.mkdir(exist_ok=True)
    (DEST / 'context.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print({k: v for k, v in data.items() if k != 'rows'})
    print(sphere_data['summary'])


if __name__ == '__main__':
    main()
