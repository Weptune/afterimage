"""Opt-in, reset-state native planning with GPU proposals. No weight updates."""
from dataclasses import dataclass

from decision_planner import new_job
from demo_physics import adapt
from model import mj, np, require
from scenario import Monitor, bounds, build_recipe, validate
from afterimage_wm.gen2.proposal import ActionProposal, Response
from afterimage_wm.gen2.planning import (Observation, ProposalEngine, generate,
                                         sample_response, shortlist)


@dataclass
class Prepared:
    model: object
    task: dict
    world: Response
    low: np.ndarray
    high: np.ndarray
    calibration: int
    probes: int
    unstable: int
    poses: np.ndarray

    def predicted_positions(self, bank, index):
        """Reconstruct one approximate three-frame trajectory, including quaternions."""
        require(type(index) is int and 0 <= index < len(bank.score), 'Invalid candidate index.')
        q = self.poses.copy()
        delta = bank.displacement[index].detach().cpu().numpy().astype(float)
        for x, dx in zip(q, delta, strict=True):
            mj.mj_integratePos(self.model, x, dx, 1.)
        return q

    def recipes(self, commands):
        for u in commands:
            values = self.low + (.5+.5*u.astype(float))*(self.high-self.low)
            yield build_recipe(np.clip(values, self.low, self.high), self.task['steps'],
                               dict(mode='direct', kp=42, kd=9))


def directions(m, task, limit):
    """Use native axes when possible, otherwise prioritize targeted joints."""
    if m.nu <= limit:
        return np.eye(m.nu)
    joints = {r['a'] for r in task['rules'] if r['kind'] == 'joint'}
    direct = [i for i in range(m.nu) if m.actuator_trntype[i] == mj.mjtTrn.mjTRN_JOINT
              and m.actuator_trnid[i, 0] in joints][:limit]
    # Fixed, reproducible orthogonal directions shared by every latent sample.
    x = np.random.default_rng(437).normal(size=(m.nu, limit))
    if direct:
        x[:, :len(direct)] = 0
        x[direct, np.arange(len(direct))] = 1
    return np.linalg.qr(x)[0].T


def goal_errors(rules, observation, monitor):
    """Errors at or below one pass, with absolute value for two-sided goals."""
    values = []
    for i, (rule, row) in enumerate(zip(rules, observation['rows'], strict=True)):
        kind = rule['kind']
        if kind in ('joint', 'displace'):
            tol = rule['tolerance'] if kind == 'joint' else min(.01, rule['value']*.1)
            x = (row['value']-rule['value'])/tol
        elif kind == 'touch' and row['value'] is None:
            x = 2 + min(5., monitor.closest[i])
        else:
            x = 1-row['margin']
        values.append(x)
    return np.array(values)


def probe(m, task, values, d, monitor, poses=None, snapshot=None, solved=None):
    """Measure stage observables. Continuous rules retain their complete history."""
    mj.mj_resetData(m, d)
    if snapshot is not None:
        mj.mj_setState(m, d, snapshot, mj.mjtState.mjSTATE_INTEGRATION)
    monitor.begin(d)
    samples = []
    start = 0
    for i, u in enumerate(values):
        d.ctrl[:] = u
        end = (i+1)*task['steps']//3
        if monitor.continuous:
            for t in range(start+1, end):
                mj.mj_step(m, d)
                monitor.observe(d, t, False)
            mj.mj_step(m, d)
        else:
            mj.mj_step(m, d, nstep=end-start)
        if d.warning.number.any() or not np.isfinite(d.qpos).all():
            return None
        if poses is not None:
            poses[i] = d.qpos
        # Non-continuous rules refer to this boundary only, never an extremum
        # across previous boundaries. Preserve event times and continuous extrema.
        for j, r in enumerate(task['rules']):
            if not r.get('always') and r['kind'] not in ('reach', 'stayNear', 'still'):
                monitor.values[j] = None
        monitor.observe(d, end, True)
        obs = monitor.result(margins=True)
        samples.append(goal_errors(task['rules'], obs, monitor))
        start = end
    y = np.stack(samples, 1)
    if solved is not None and obs['ok'] and np.isfinite(y).all():
        solved.append(values.copy())
    return y if np.isfinite(y).all() else None


def prepare(base, task, demo=None, *, device='cuda', axes=6, snapshot=None, solved=None):
    """Build a public response map. Charge every attempted native probe."""
    steps, rules = task['steps'], task['rules']
    require(type(steps) is int and 3 <= steps <= 6000 and base.nu > 0, 'Invalid actuated horizon.')
    require(type(axes) is int and 1 <= axes <= 6, 'Choose one to six probe directions.')
    validate(base, rules, steps)
    m, info = (base, dict(simulations=0)) if demo is None else adapt(base, demo, 'linear')
    d = mj.MjData(m)
    monitor = Monitor(m, rules)
    low, _, high = bounds(m, d, 'direct')
    require(np.isfinite([low, high]).all() and (high > low).all(), 'Invalid actuator limits.')
    radius = .5*(high-low)
    basis = directions(m, task, axes)
    mid = np.broadcast_to((high+low)*.5, (3, m.nu))
    poses = np.empty((3, m.nq))
    ref = probe(m, task, mid, d, monitor, poses, snapshot, solved)
    require(ref is not None, 'Unstable midpoint. No verified proposal.')
    eq = [r['kind'] in ('joint', 'displace') for r in rules]

    def sample(axis, stage, amplitude):
        values = mid.copy()
        values[stage] += amplitude*basis[axis]*radius
        q = np.empty_like(poses)
        y = probe(m, task, values, d, monitor, q, snapshot, solved)
        if y is None:
            return None
        delta = np.zeros((3, m.nv))
        for j in range(3):
            mj.mj_differentiatePos(m, delta[j], 1., poses[j], q[j])
        return Observation(y, delta)

    actuator = np.column_stack([radius, m.actuator_gear[:, 0], m.actuator_gainprm[:, 0],
                                m.actuator_biasprm[:, 1], m.actuator_biasprm[:, 2],
                                m.actuator_dyntype != 0])
    meta = (basis**2) @ np.arcsinh(actuator)
    features = np.empty((len(basis), len(rules), 8))
    features[:, :, :6] = meta[:, None]
    features[:, :, 6] = steps*m.opt.timestep
    features[:, :, 7] = [float(r['kind'] in ('touch', 'avoid', 'reach', 'stayNear', 'still')
                               or r.get('always', False)) for r in rules]
    sampled = sample_response(ref, eq, basis, features, sample, device=device)
    return Prepared(m, task, sampled.world, low, high, info['simulations'],
                    sampled.probes, sampled.unstable, poses)


def verify(prepared, ids, commands, *, exhaustive=False):
    """Run native scenarios on the shortlist only, then replay a winner from reset."""
    job = new_job(prepared.model, prepared.task, len(ids), 3181)
    rows = []
    winner, best = None, -np.inf
    for index, recipe in zip(ids, prepared.recipes(commands), strict=True):
        result = job.assess(recipe)
        ok = bool(result and result['ok'])
        rows.append(dict(index=int(index), passed=ok, unstable=result is None))
        if ok:
            # Prefer the smallest normalized error on equality goals.
            quality = -sum(abs(result['rows'][i]['value']-r['value']) /
                           (r['tolerance'] if r['kind']=='joint' else min(.01, r['value']*.1))
                           for i, r in enumerate(prepared.task['rules']) if r['kind'] in ('joint','displace'))
            if quality > best:
                winner, best = (int(index), recipe), quality
            if not exhaustive:
                break
    replay = None
    if winner:
        replay = new_job(prepared.model, prepared.task, 1, 3181).assess(winner[1])
        require(replay is not None and replay['ok'], 'Native replay disagreed. No verified proposal.')
    return dict(verified=replay is not None, selected=winner[0] if winner else None,
                recipe=winner[1] if winner else None, outcome=replay, trials=rows,
                checks=len(rows), replays=int(replay is not None))


class MuJoCoBackend:
    """Direct control, bounded native actuator commands, reset-state replay."""
    def __init__(self, base, task, demo=None, axes=6):
        self.base, self.task, self.demo, self.axes = base, task, demo, axes

    def prepare(self, device):
        self.prepared = prepare(self.base, self.task, self.demo, device=device, axes=self.axes)
        return self.prepared

    def verify(self, ids, commands, *, exhaustive):
        result = verify(self.prepared, ids, commands, exhaustive=exhaustive)
        return dict(**result, verifiedOn='estimate' if self.demo is not None else 'provided')


class ProposalPlanner(ProposalEngine):
    """Compatibility wrapper for existing MuJoCo experiments."""
    def search(self, base, task, demo=None, *, count=4096, limit=16, seed=3181, axes=6, exhaustive=False):
        return self.plan(MuJoCoBackend(base, task, demo, axes), count=count, limit=limit,
                         seed=seed, exhaustive=exhaustive)


_engine = None


def cursor_candidates(job, seed):
    """Use the exact timeline snapshot. Search owns testing, cancellation and acceptance."""
    import torch
    global _engine
    require(job.params['mode']=='direct' and job.stages==3 and 2 <= job.budget <= 129,
            'Proposals need direct actuator controls, three stages and 2–129 trials.')
    if _engine is None:
        _engine = ProposalEngine(device='cuda' if torch.cuda.is_available() else 'cpu')
    solved = []
    p = prepare(job.m, dict(steps=job.steps, rules=job.rules), snapshot=job.snapshot,
                device=_engine.device, solved=solved)
    ids, commands = _engine.propose(p, limit=job.budget-1, seed=seed)
    actions = [np.clip(p.low+(.5+.5*u.astype(float))*(p.high-p.low), p.low, p.high)
               for u in commands]
    # The cursor job must still test these controls on its own snapshot and
    # pass timeline replay. Never accept an approximate probe error as proof.
    queue = (solved + actions)[:job.budget-1]
    return queue, dict(device=str(_engine.device), generated=4096, probes=p.probes,
                       probeCandidates=min(len(queue),len(solved)),
                       shortlisted=len(queue), unstable=p.unstable)
