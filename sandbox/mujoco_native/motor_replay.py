"""Public reset-to-clip replay. All actuator telemetry comes from the nominal model."""
from dataclasses import dataclass

from model import mj, np, require
from v2_adapter import R, moving_bodies


@dataclass(frozen=True)
class Schedule:
    """Native tick controls, optional generalized loads and world COM wrenches."""
    ticks: np.ndarray
    controls: np.ndarray
    generalized: np.ndarray | None = None
    wrenches: np.ndarray | None = None
    initial: tuple | None = None

    @classmethod
    def held(cls, ticks, commands):
        validate_ticks(ticks)
        require(commands.ndim == 2 and len(commands) == len(ticks), 'One command per interval.')
        return cls(ticks, np.repeat(commands, np.diff(ticks, prepend=0), axis=0))

    def check(self, m):
        validate_ticks(self.ticks)
        n = int(self.ticks[-1])
        for a, shape in ((self.controls, (n, m.nu)), (self.generalized, (n, m.nv)),
                         (self.wrenches, (n, m.nbody, 6))):
            if a is not None:
                require(a.shape == shape and np.isfinite(a).all(), 'Invalid motor schedule.')
        require(self.controls is not None, 'Missing controls.')
        if self.wrenches is not None:
            require(not self.wrenches[:, 0].any(), 'World body cannot receive a load.')


def validate_ticks(ticks):
    require(ticks.ndim == 1 and 2 <= len(ticks) <= 512 and np.issubdtype(ticks.dtype, np.integer)
            and ticks[0] > 0 and (ticks[1:] > ticks[:-1]).all() and ticks[-1] <= 50000,
            'Expected strictly increasing native sample ticks.')


# Each row belongs to one generalized coordinate. Linear and angular units stay separate.
CHANNELS = ('command', 'absCommand', 'absMotor', 'motor', 'direct', 'cartesian',
            'effort', 'absEffort', 'impulse', 'firstMoment', 'activeFraction',
            'velocity', 'work', 'axisX', 'axisY', 'axisZ', 'angular',
            'free', 'ball', 'slide', 'hinge')


@dataclass(frozen=True)
class Replay:
    positions: np.ndarray
    actions: np.ndarray
    owner: np.ndarray
    parents: np.ndarray
    dt: np.ndarray


def interval(m, d, view, schedule, start, end, angular, routing):
    """Capture tick-start telemetry on a scratch state, also for RK4 and servos."""
    count = end - start
    samples = np.zeros((count, m.nv, 16))
    ctrl = schedule.controls[start:end]
    forces = np.empty((count, m.nu))
    for i, t in enumerate(range(start, end)):
        apply_inputs(d, schedule, t)
        mj.mj_copyData(view, m, d)
        mj.mj_forward(m, view)
        row = samples[i]
        forces[i] = view.actuator_force
        if routing is None:
            # Nontrivial transmissions can change with configuration.
            for a, (offset, length) in enumerate(zip(view.moment_rowadr, view.moment_rownnz)):
                ix = slice(offset, offset + length)
                cols = view.moment_colind[ix]
                arm = view.actuator_moment[ix]
                row[cols, 0] += arm * ctrl[i, a]
                row[cols, 1] += abs(arm * ctrl[i, a])
                row[cols, 2] += abs(arm * forces[i, a])
        row[:, 3] = view.qfrc_actuator
        row[:, 4] = view.qfrc_applied
        if schedule.wrenches is not None:
            projected = np.zeros(m.nv)
            for b in np.flatnonzero(view.xfrc_applied.any(axis=1)):
                load = view.xfrc_applied[b]
                mj.mj_applyFT(m, view, load[:3], load[3:], view.xipos[b], int(b), projected)
            row[:, 5] = projected
        row[:, 11] = view.qvel
        row[:, 13:16] = np.where(angular[:, None], view.cdof[:, :3], view.cdof[:, 3:])
        mj.mj_step(m, d)
    if routing is not None:
        # Scalar joint transmissions have constant moment arms. Sum absolute
        # contributions separately to distinguish opposing inputs from rest.
        samples[:, :, 0] = ctrl @ routing
        samples[:, :, 1] = abs(ctrl) @ abs(routing)
        samples[:, :, 2] = abs(forces) @ abs(routing)
    effort = samples[:, :, 3:6].sum(-1)
    samples[:, :, 6] = effort
    samples[:, :, 7] = abs(effort)
    samples[:, :, 8] = effort
    samples[:, :, 9] = effort * ((np.arange(count)[:, None] + .5) / count - .5)
    samples[:, :, 10] = abs(effort) > 1e-10
    samples[:, :, 12] = effort * samples[:, :, 11]
    mean = samples.mean(0)
    mean[:, 13:16] = mean[:, 13:16] @ R
    mean[:, [8, 9, 12]] *= m.opt.timestep * count
    return mean


def apply_inputs(d, schedule, t):
    d.ctrl[:] = schedule.controls[t]
    if schedule.generalized is not None:
        d.qfrc_applied[:] = schedule.generalized[t]
    if schedule.wrenches is not None:
        d.xfrc_applied[:] = schedule.wrenches[t]


def replay(m, schedule, *, capture=False):
    """One rollout. Sample efforts at tick start, COM positions after integration."""
    schedule.check(m)
    ids = moving_bodies(m)
    require(len(ids) and m.nv, 'No moving links.')
    d = mj.MjData(m)
    if schedule.initial is not None:
        q, v = schedule.initial
        require(q.shape == d.qpos.shape and v.shape == d.qvel.shape and
                np.isfinite(q).all() and np.isfinite(v).all(), 'Invalid motor reset.')
        d.qpos[:] = q
        d.qvel[:] = v
    view = mj.MjData(m)
    positions, actions = [], []
    h = m.opt.timestep
    if capture:
        index = np.full(m.nbody, -1, dtype=int)
        index[ids] = np.arange(len(ids))
        owner = index[m.dof_bodyid]
        require((owner >= 0).all(), 'A generalized coordinate has no moving link.')
        parents = index[m.body_parentid[ids]]
        kind = m.jnt_type[m.dof_jntid]
        angular = (kind != mj.mjtJoint.mjJNT_SLIDE) & (
            (kind != mj.mjtJoint.mjJNT_FREE) | (np.arange(m.nv) - m.jnt_dofadr[m.dof_jntid] >= 3))
        static = np.column_stack((angular, np.eye(4)[kind]))
        routing = None
        joints = m.actuator_trnid[:, 0]
        if (np.all(m.actuator_trntype == mj.mjtTrn.mjTRN_JOINT)
                and np.isin(m.jnt_type[joints], [mj.mjtJoint.mjJNT_HINGE, mj.mjtJoint.mjJNT_SLIDE]).all()):
            routing = np.zeros((m.nu, m.nv))
            routing[np.arange(m.nu), m.jnt_dofadr[joints]] = m.actuator_gear[:, 0]
    start = 0
    for tick in schedule.ticks:
        end = int(tick)
        if capture:
            require((end-start) * (m.nv * 16 + m.nu) <= 8_000_000, 'Motor interval too large.')
            features = interval(m, d, view, schedule, start, end, angular, routing)
            actions.append(np.column_stack((features, static)))
        elif (schedule.wrenches is None and schedule.generalized is None
              and (schedule.controls[start:end] == schedule.controls[start]).all()):
            d.ctrl[:] = schedule.controls[start]
            mj.mj_step(m, d, nstep=end-start)
        else:
            for t in range(start, end):
                apply_inputs(d, schedule, t)
                mj.mj_step(m, d)
        if d.warning.number.any():
            raise ValueError('Unstable motor replay.')
        mj.mj_copyData(view, m, d)
        mj.mj_fwdPosition(m, view)
        positions.append(view.xipos[ids].copy())
        start = int(end)
    positions = np.stack(positions)
    require(np.isfinite(positions).all(), 'Invalid trajectory.')
    if not capture:
        return positions
    actions = np.stack(actions)
    require(np.isfinite(actions).all(), 'Invalid actuator telemetry.')
    return Replay(positions, actions, owner, parents, np.diff(schedule.ticks, prepend=0) * h)

