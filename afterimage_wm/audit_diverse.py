"""Frozen forward pass over the public diverse-v1 observations. Never reads answers."""
from copy import copy
import json

import torch

from .benchmark_chains import load_model
from .freeze_delivery import ROOT, SHA, sha, verify
from .material_context import ClipEncoder, OUT as MATERIAL, observation
from .mesh_rollout import pack_plans
from .multibody import validate
from .triangle_contact import ContactSession

DATA = ROOT / "sandbox/test-output/diverse-v1"
OUT = DATA / "audit"
# Same values as the benchmark clip matcher for the four properties the
# integrator can natively change. This diagnostic is separate from the network.
GRID = [('nominal', 0), ('gravity', 4), ('gravity', 15), ('bounce', .05),
        ('bounce', .95), ('mass', .75), ('mass', 1.6), ('friction', .07), ('friction', .92)]


def read(path):
    return json.loads(path.read_bytes())


def reasons(world):
    if 'meshes' not in world:
        return ['network or wave state']
    dynamic = [b for b in world['bodies'] if b['dynamic']]
    static = [b for b in world['bodies'] if not b['dynamic']]
    errors = []
    if not 2 <= len(dynamic) <= 8:
        errors.append('body count')
    if any(b['kind'] != 'Ball' for b in dynamic):
        errors.append('moving non-sphere')
    if len(static) != 1 or static[0]['kind'] != 'Mesh' or world['floor']:
        errors.append('additional static colliders')
    for key, entries in world['systems'].items():
        if entries:
            errors.append(key)
    return errors


def decode(world):
    assert not reasons(world)
    static, = [b for b in world['bodies'] if not b['dynamic']]
    geo = world['meshes'][static['asset']]
    assert not any(static['rot']) and static['size'] == geo['size']
    mesh = (torch.tensor(geo['vertices'], dtype=torch.float32).reshape(-1, 3),
            torch.tensor(geo['indices'], dtype=torch.int32).reshape(-1, 3),
            static['pos'], static['friction'], static['bounce'])
    table = []
    for b in world['bodies']:
        if not b['dynamic']:
            continue
        assert not any(b['rot']) and len(set(b['size'])) == 1
        inertia = .4*b['mass']*(b['size'][0]/2)**2
        table.append([*b['pos'], *b['vel'], 0, 0, 0, 1, *b['spin'], *b['size'],
                      1, 1/b['mass'], b['friction'], b['bounce'], *([inertia]*3), 1, 0, 0, 0, 0])
    x = torch.tensor(table, dtype=torch.float32, device='cuda')
    g = x.new_tensor([0, -world['gravity'], 0])
    validate((x, g, 0))
    return mesh, x, g


def timed(plan):
    return [dict(tick=c['frame']*10, impulse=c['impulse']) for c in plan]


def variants(x, g):
    for key, value in GRID:
        y, gravity = x.clone(), g.clone()
        if key == 'gravity':
            gravity[1] = -value
        if key == 'mass':
            y[0, 20:23] *= value*x[0, 17]
            y[0, 17] = 1/value
        if key in ('friction', 'bounce'):
            y[0, 18 if key == 'friction' else 19] = value
        yield y, gravity


def rollout(session, x, g, plans, learned):
    """Sample exact prefixes without changing full-step rotation or score updates.
    Restart the neural clock at tick 60 only for plans with the second impulse.
    """
    batch, n = len(plans), len(x)
    state = x[:, :13].expand(batch, n, 13).contiguous()
    times = {cmd['tick'] for p in plans for cmd in p}
    t, samples, hits = 0, [], []
    while t < 180:
        end = min([t+18, 180]+[u for u in times if u > t])
        action = x.new_tensor([next((c['impulse'] for c in p if c['tick'] == t), [0, 0, 0]) for p in plans])
        u = x.new_zeros((batch, n, 3))
        u[:, 0] = action
        if learned:
            full, events, confidence = session.transition(x, g, state, u, record=True)
        else:
            confidence = None
            full, events = session.contact.step(x, g, state, u, record=True)
        hits.append(events[:, :, :, :end-t, 0].abs().flatten(1).amax(1))
        if end-t < 18:
            full, _ = session.contact.step(x, g, state, u, confidence, ticks=end-t)
        for tick in range((t//10+1)*10, end+1, 10):
            snap = full if tick == end else session.contact.step(x, g, state, u, confidence, ticks=tick-t)[0]
            samples.append(snap[..., :3])
        t, state = end, full
    assert len(samples) == 18
    return torch.stack(samples, 1), torch.stack(hits).amax(0) > 0


def run_grid(session, x, g, plans, learned):
    measured, contacts = [], None
    for i, (y, gravity) in enumerate(variants(x, g)):
        pieces = [rollout(session, y, gravity, group, learned) for group in (plans[:5], plans[5:])]
        measured.append(torch.cat([p[0] for p in pieces]))
        if not i:
            contacts = torch.cat([p[1] for p in pieces])[:8]
    return torch.stack(measured), contacts


def audit_world(session, model, x, g, request):
    assert request['frames'] == 18 and request['fps'] == 12
    plans = [timed(a) for a in request['actions']+[request['calibration']['plan']]]
    assert [len(p) for p in plans] == [1]*5+[2]*4
    assert all([c['tick'] for c in p] == [0, 60] for p in plans[5:])
    commands = pack_plans(plans[:5], len(x), horizon=180).cuda()
    for p in plans[5:]:
        try:
            pack_plans([p], len(x), horizon=180)
        except ValueError:
            continue
        raise AssertionError('Unexpected native off-grid support')
    # Original residual architecture and identical encoded surface, before
    # the contact-session integrator replaces the rollout decoder.
    residual = copy(model)
    residual.sample = session.lookup
    native = residual(x, g, 0, commands, session.lookup.surface)[0][:, -1, :, :3]
    neural, hits = run_grid(session, x, g, plans, True)
    physics, _ = run_grid(session, x, g, plans, False)
    original = session.predict((x, g, 0), commands)[:, :, :3]
    parity = (original-neural[0, :5, -1].cpu()).abs().max().item()
    assert parity < 1.e-4, parity
    # Independent exact-clock check for every reading, including the instant
    # just before the second impulse. No neural scores in this control.
    state = x[:, :13].expand(len(plans), len(x), 13).contiguous()
    action = x.new_zeros((len(plans), len(x), 3))
    samples = []
    for tick in range(0, 180, 10):
        action.zero_()
        for i, plan in enumerate(plans):
            for command in plan:
                if command['tick'] == tick:
                    action[i, 0] = x.new_tensor(command['impulse'])
        state, _ = session.contact.step(x, g, state, action, ticks=10)
        samples.append(state[..., :3])
    clock_error = (torch.stack(samples, 1)-physics[0]).abs().max().item()
    assert clock_error < 1.e-5, clock_error
    for data in (neural, physics, native):
        assert torch.isfinite(data).all()
    return dict(native=native.cpu().tolist(), contact=neural.cpu().tolist(),
                physical=physics.cpu().tolist(), hits=hits.cpu().tolist(), parity=parity, clock_error=clock_error)


def check_encoder():
    directory = MATERIAL/'varied'
    weights = directory/'encoder.pt'
    expected = read(directory/'train.json')['encoder_sha']
    assert sha(weights.read_bytes()) == expected
    encoder = ClipEncoder(weights=weights)
    fixture = read(MATERIAL/'example.json')
    assert set(fixture) == {'track', 'impulse', 'starts', 'clip'}
    estimate = encoder.estimate(**fixture)
    assert all(0 <= v <= 1 for v in estimate)
    return dict(sha=expected, parameters=sum(p.numel() for p in encoder.net.parameters()),
                fixture=estimate)


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    lock = verify()
    context = check_encoder()
    model = load_model()
    session = None
    result = dict(checkpoint=SHA, archive=lock['archive_sha256'], encoder=context, grid=GRID, inputs={},
                  device=torch.cuda.get_device_name(), panels={})
    for split in ('test', 'external', 'dev', 'reference', 'stress'):
        result['inputs'][split] = sha((DATA/split/'inputs.jsonl').read_bytes())
        worlds = read(DATA/split/'worlds.json')
        queries = [json.loads(line) for line in (DATA/split/'inputs.jsonl').read_text().splitlines()]
        panel = result['panels'][split] = {}
        for key, world in worlds.items():
            rows = [q for q in queries if q['world'] == key]
            assert rows
            flags = reasons(world)
            status = panel[key] = dict(blockers=flags, requests=len(rows))
            starts = [b['pos'] for b in world['bodies'] if b['dynamic']]
            for q in rows:
                # Even granting the material-track hint, the public clip fails.
                try:
                    observation('sphere', q['calibration']['plan'][0]['impulse'], starts,
                                q['calibration']['trajectory'])
                except ValueError:
                    continue
                raise AssertionError('Encoder contract changed')
            if flags or split not in ('test', 'external'):
                continue
            mesh, x, g = decode(world)
            status['dims'] = ((mesh[0].amax(0)-mesh[0].amin(0))/.125).floor().int().add(1).tolist()
            assert all(r['actions'] == rows[0]['actions'] and r['calibration']['plan'] ==
                       rows[0]['calibration']['plan'] for r in rows)
            with torch.autocast('cuda', dtype=torch.float16):
                if session is None:
                    session = ContactSession(model, mesh, learned=True, batch=5, capacity=(112, 96, 96))
                else:
                    session.replace_scene(mesh)
                status.update(audit_world(session, model, x, g, rows[0]))
            print(split, key[:8], len(x), 'bodies,', sum(status['hits']), 'impact plans', flush=True)
    assert verify() == lock
    result['peakMiB'] = torch.cuda.max_memory_allocated()/2**20
    (OUT/'frozen.json').write_text(json.dumps(result, allow_nan=False))
    print(context, 'peak PyTorch MiB', result['peakMiB'])


if __name__ == '__main__':
    main()
