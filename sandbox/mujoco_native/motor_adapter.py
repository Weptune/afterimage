"""Opt-in V2 motor calibration from one reset demonstration and a public MJCF."""
from copy import copy
from dataclasses import dataclass
from pathlib import Path
import sys

from model import mj, np, require
from motor_replay import Replay, replay
from v2_adapter import R, encode, moving_bodies

ROOT = str(Path(__file__).resolve().parents[2])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def scaled(base, ids, log_ratios):
    """Use log scale factors, preserving physical mass below V2's feature floor."""
    m = copy(base)
    factors = np.exp(log_ratios)
    m.body_mass[ids] *= factors[:-2]
    m.body_inertia[ids] *= factors[:-2, None]
    m.opt.gravity[:] *= factors[-2]
    m.geom_friction[:, 0] *= factors[-1]
    mj.mj_setConst(m, mj.MjData(m))
    return m


def solve(response, error, *, use_prior=True):
    """Single local inverse. Freeze directions ambiguous in the truncated SVD."""
    a = response.reshape(-1, response.shape[-1])
    u, s, vt = np.linalg.svd(a, full_matrices=False)
    keep = s > max(1e-6 * np.sqrt(a.shape[0]), 1e-4 * s[0])
    basis = vt[keep]
    support = (basis ** 2).sum(0) > .99
    if not use_prior:
        return np.zeros(len(support)), support
    factors = basis.T @ ((u[:, keep].T @ error.ravel()) / s[keep])
    return np.where(support, factors, 0.), support


@dataclass
class Evidence:
    trace: Replay
    observed: np.ndarray
    sensitivity: np.ndarray
    prior: np.ndarray
    support: np.ndarray
    local_mass: bool
    simulations: int

    def tensors(self):
        import torch
        from afterimage_wm.gen2.motor_context import MotorClip

        def tensor(a, dtype=torch.float32):
            return torch.as_tensor(a, device='cuda', dtype=dtype)
        r = self.trace
        return MotorClip(tensor(r.actions), tensor(r.owner, torch.long),
                         tensor(r.parents, torch.long), tensor(r.dt),
                         tensor(self.observed @ R), tensor(r.positions @ R),
                         tensor(self.sensitivity @ R), tensor(self.prior),
                         tensor(self.support), self.local_mass)


def observe(base, schedule, observed, *, local_mass=False, use_prior=True, analytic_only=False):
    """Global uses three probes. Local uses one per link plus gravity and friction."""
    ids = moving_bodies(base)
    n = len(ids)
    require(observed.shape == (len(schedule.ticks), n, 3) and np.isfinite(observed).all(),
            'Expected finite T by moving links by 3 COM measurements.')
    if analytic_only:
        require(use_prior, 'Analytic calibration needs an inverse.')
        positions = replay(base, schedule)
    else:
        trace = replay(base, schedule, capture=True)
        positions = trace.positions
    nm = n if local_mass else 1
    response = np.zeros((*observed.shape, nm + 2))
    # Probe inverse mass, which is linear for a freely accelerated body.
    step = .04
    for j in range(nm + 2):
        ratios = np.zeros(n + 2)
        if j < nm:
            ratios[j if local_mass else slice(0, n)] = -np.log1p(step)
        else:
            ratios[n + j - nm] = np.log1p(step)
        try:
            delta = replay(scaled(base, ids, ratios), schedule) - positions
        except ValueError:
            continue  # unstable probe provides no evidence for this parameter
        response[..., j] = delta / step
    factors, supported = solve(response, observed - positions, use_prior=use_prior)
    log = np.log1p(factors.clip(np.expm1(-1), np.expm1(1)))
    log[:nm] *= -1
    if analytic_only:
        if not local_mass:
            log = np.r_[np.full(n, log[0]), log[-2:]]
        return positions, log, supported
    # Full cross-link derivatives enter the inverse. Each neural token receives
    # its own COM response to local/global mass, gravity and friction changes.
    columns = np.column_stack((np.arange(n) if local_mass else np.zeros(n, int),
                               np.full(n, nm), np.full(n, nm + 1)))
    sensitivity = np.stack([response[:, i][:, :, cols].transpose(0, 2, 1)
                            for i, cols in enumerate(columns)], axis=1)
    return Evidence(trace, observed, sensitivity, log[columns], supported[columns],
                    local_mass, nm + 3)


class MotorV2:
    """Reusable runtime. Never fit on the demonstration or inspect a query."""
    def __init__(self):
        import torch
        from afterimage_wm.gen2.motor_context import MotorContextEncoder
        from afterimage_wm.gen2_live.service import load
        self.backbone = load()
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(7619)
            self.encoder = MotorContextEncoder().eval().requires_grad_(False).cuda()

    def prepare(self, base):
        from afterimage_wm.gen2_live.service import graph
        d = mj.MjData(base)
        mj.mj_forward(base, d)
        scene = graph(encode(base, d, moving_bodies(base)))
        return scene, self.backbone.prepare(scene)

    def infer(self, base, schedule, observed, *, local_mass=False, use_prior=True):
        import torch
        evidence = observe(base, schedule, observed, local_mass=local_mass, use_prior=use_prior)
        with torch.inference_mode():
            estimate = self.encoder(*self.prepare(base), evidence.tensors(), use_prior=use_prior)
            log = torch.cat((estimate.log_mass, estimate.log_gravity[None],
                             estimate.log_friction[None])).cpu().numpy().astype(float)
        return checked_proposal(base, schedule, observed, evidence.trace.positions, log,
                                evidence.support, evidence.simulations, local_mass)


def checked_proposal(base, schedule, observed, reference, log, support, simulations, local_mass):
    require(np.isfinite(log).all(), 'Invalid motor prediction.')
    ids = moving_bodies(base)
    # One verification replay on the public clip. Reject damaging corrections.
    proposal = scaled(base, ids, log)
    before = np.linalg.norm(reference - observed)
    try:
        after = np.linalg.norm(replay(proposal, schedule) - observed)
    except ValueError:
        after = np.inf
    accepted = bool(after < before)
    return (proposal if accepted else copy(base)), dict(
        estimator='motor-v2', localMass=local_mass, accepted=accepted,
        supported=support.tolist(), proposedLogRatios=log.tolist(),
        simulations=simulations + 1, before=float(before),
        after=float(after) if np.isfinite(after) else None)
