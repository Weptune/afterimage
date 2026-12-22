"""Engine-independent proposal planning. No simulator or file-format imports.

Adapters own state capture, physical units, exact predicates and fresh replay.
The network receives normalized finite differences, never handles or hidden state.
"""
from dataclasses import dataclass
from typing import Protocol
from time import perf_counter

import numpy as np
import torch

from .proposal import ActionProposal, Response


def require(condition, message):
    if not condition:
        raise ValueError(message)


@dataclass(frozen=True)
class Observation:
    errors: np.ndarray  # [rules,3], signed error in tolerance units
    delta: np.ndarray   # [3,state dimensions], relative to the reference path


@dataclass(frozen=True)
class Sampled:
    world: Response
    probes: int
    unstable: int


class Backend(Protocol):
    def prepare(self, device) -> Sampled:
        """Capture a response around an immutable starting state."""
        ...

    def verify(self, ids, commands, *, exhaustive) -> dict:
        """Test bounded normalized commands from that state and replay a winner."""
        ...


def sample_response(reference, equal, basis, features, sample, *, device, stages=3,
                    amplitudes=(.25, .9)):
    """Sample signed pulses in basis order. The adapter supplies the reference.

    sample(axis, stage, signed amplitude) returns Observation or None if unstable.
    A single launch has one active command but still predicts three observations.
    """
    ref = np.asarray(reference, dtype=float)
    basis = np.asarray(basis, dtype=float)
    equal = np.asarray(equal)
    features = np.asarray(features, dtype=float)
    require(stages in (1, 3) and ref.ndim == 2 and ref.shape[1] == 3
            and 1 <= len(ref) <= 6 and equal.shape == (len(ref),) and equal.dtype == bool,
            'Expected one or three stages and one to six goal channels.')
    require(basis.ndim == 2 and 1 <= len(basis) <= 6 and basis.shape[1] > 0
            and np.allclose(basis@basis.T, np.eye(len(basis)), atol=1e-6)
            and features.shape == (len(basis), len(ref), 8), 'Invalid control basis or features.')
    require(len(amplitudes) and all(0 < a <= 1 for a in amplitudes), 'Invalid pulse amplitude.')
    slope = np.zeros((len(ref), 3, len(basis), 3))
    motion = None
    calls, unstable = 1, 0
    for amplitude in amplitudes:
        for a in range(len(basis)):
            for stage in range(stages):
                valid = []
                for sign in (1, -1):
                    x = sample(a, stage, sign*amplitude)
                    calls += 1
                    if x is None:
                        unstable += 1
                        continue
                    require(x.errors.shape == ref.shape and x.delta.ndim == 2
                            and x.delta.shape[0] == 3 and x.delta.shape[1] > 0
                            and np.isfinite(x.errors).all() and np.isfinite(x.delta).all(),
                            'Invalid probe observation.')
                    if motion is None:
                        motion = np.zeros((*x.delta.shape, len(basis), 3))
                    require(x.delta.shape == motion.shape[:2], 'Inconsistent motion dimensions.')
                    valid.append((sign, x))
                if valid:
                    scale = len(valid)*amplitude
                    if len(valid)==2:
                        diff = valid[0][1].errors - valid[1][1].errors
                    else:
                        diff = valid[0][0]*(valid[0][1].errors-ref)
                    slope[:, :, a, stage] = diff/scale
                    motion[:, :, a, stage] = sum(sign*x.delta for sign,x in valid)/scale
        gap = np.where(equal, np.abs(ref[:, -1]), ref[:, -1])-1
        if np.all(gap <= np.abs(slope[:, -1]).sum((1, 2))):
            break
    require(motion is not None, 'All probes unstable. No proposal.')
    response = slope[:, -1].reshape(len(ref), -1)
    inverse = np.linalg.solve(response@response.T + .04*np.eye(len(ref)), response).T
    def tensor(x):
        require(np.isfinite(x).all() and np.max(np.abs(x)) < 1e20, 'Nonfinite response.')
        return torch.as_tensor(x, dtype=torch.float32, device=device)
    world = Response(tensor(ref), tensor(slope), torch.tensor(equal, device=device),
                     tensor(inverse), tensor(basis), tensor(features), tensor(motion), stages)
    return Sampled(world, calls, unstable)


class ProposalEngine:
    """A single reusable network. Plans can be split across a simulator process boundary."""
    def __init__(self, net=None, device='cuda'):
        self.device = torch.device(device)
        if net is None:
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(7759)
                net = ActionProposal()
        self.net = net.to(self.device).eval()

    @torch.inference_mode()
    def propose(self, prepared, *, count=4096, limit=16, seed=3181):
        bank = generate(self.net, prepared, count, seed)
        ids, commands = shortlist(bank, limit)
        return ids, commands[:, :prepared.world.stages]

    @torch.inference_mode()
    def plan(self, backend: Backend, *, count=4096, limit=16, seed=3181, exhaustive=False):
        start = perf_counter()
        prepared = backend.prepare(self.device)
        ready = perf_counter()
        ids, commands = self.propose(prepared, count=count, limit=limit, seed=seed)
        proposed = perf_counter()
        result = backend.verify(ids, commands, exhaustive=exhaustive)
        end = perf_counter()
        require(1 <= result['checks'] <= len(ids) and result['replays']==int(result['verified'])
                and (not result['verified'] or result['selected'] in ids[:result['checks']]),
                'Invalid backend verification receipt.')
        calibration = getattr(prepared, 'calibration', 0)
        calls = calibration+prepared.probes+result['checks']+result['replays']
        return dict(**result, generated=count, shortlisted=len(ids), simulations=calls,
                    calibration=calibration, probes=prepared.probes, unstableProbes=prepared.unstable,
                    setupMs=1000*(ready-start), proposalMs=1000*(proposed-ready),
                    verificationMs=1000*(end-proposed), totalMs=1000*(end-start))


def prepare_packet(packet, device):
    """Decode public probes identically for live inference and offline datasets."""
    require(packet.get('version') == 1, 'Unsupported planning protocol.')
    stages = packet['stages']
    require(type(stages) is int and stages in (1, 3), 'Invalid control stages.')
    basis = np.asarray(packet['basis'], dtype=float)
    require(basis.ndim == 2 and 1 <= basis.shape[0] <= 6 and 1 <= basis.shape[1] <= 64,
            'Invalid control axes.')
    samples = packet['samples']
    require(len(samples)==2*len(basis)*stages, 'Missing probe samples.')
    amplitude = packet['amplitude']
    def sample(axis, stage, amount):
        row = samples[2*(axis*stages+stage)+int(amount < 0)]
        if row is None:
            return None
        delta = np.asarray(row['delta'], dtype=float)
        require(delta.ndim == 2 and delta.shape[1] <= 128, 'Invalid wire state size.')
        return Observation(np.asarray(row['errors'], dtype=float), delta)
    return sample_response(packet['reference'], packet['equal'], basis, packet['features'], sample,
                           device=device, stages=stages, amplitudes=(amplitude,))


def propose_packet(engine, packet):
    """Local wire contract for backends outside Python. Return a shortlist only."""
    p = prepare_packet(packet, engine.device)
    ids, commands = engine.propose(p, count=packet['count'], limit=packet['limit'], seed=packet['seed'])
    return dict(version=1, ids=ids.tolist(), commands=commands.tolist(), probes=p.probes,
                generated=packet['count'], unstable=p.unstable, verified=False)


@torch.inference_mode()
def score_launches(engine, packet):
    """Rank a caller's bounded launch bank. Only the simulator can accept a plan."""
    prepared = prepare_packet(packet, engine.device)
    w = prepared.world
    require(w.stages == 1 and w.basis.shape[1] == 3, 'Expected launch probes.')
    actions = torch.as_tensor(packet['launches'], dtype=torch.float32, device=engine.device)
    require(actions.ndim == 2 and actions.shape[1] == 3 and 1 <= len(actions) <= 512
            and actions.isfinite().all() and actions.abs().max() <= 1, 'Invalid launch bank.')
    coeff = torch.nn.functional.pad((actions @ w.basis.T).unsqueeze(-1), (0, 2))
    _, scores = engine.net.predict(w, engine.net.context(w), coeff)
    require(scores.isfinite().all(), 'Nonfinite launch scores.')
    return dict(version=1, verified=False, scores=scores.tolist())


def generate(net, prepared, count=4096, seed=3181):
    """One pass over all latent samples. No simulator calls."""
    require(type(count) is int and 32 <= count <= 16384, 'Expected 32 to 16384 proposals.')
    require(type(seed) is int and 0 <= seed < 2**32, 'Invalid proposal seed.')
    w = prepared.world
    rng = torch.Generator(device=w.basis.device).manual_seed(seed)
    noise = torch.rand(count, len(w.basis), w.stages, generator=rng, device=w.basis.device)
    return net(w, torch.nn.functional.pad(2*noise-1, (0, 3-w.stages)))


def shortlist(bank, limit=16):
    """Combine predicted quality with distance in normalized action space."""
    k = len(bank.score)
    require(type(limit) is int and 1 <= limit <= min(k, 128), 'Invalid verification limit.')
    # Bound host traffic. Include broad samples independent of predictor score.
    pool = min(k, max(128, 8*limit))
    elite = bank.score.topk(pool).indices
    explore = torch.arange(4, min(k, 5*pool), 5, device=elite.device)
    ids = torch.cat((elite, explore))
    rows = torch.cat((ids[:, None], bank.score[ids, None], bank.controls[ids].flatten(1)), 1)
    data = rows.cpu().numpy()
    require(np.isfinite(data).all(), 'Nonfinite proposals.')
    actions = data[:, 2:]
    # Higher rank breaks ties. Spread out within the high-scoring pool, and
    # reserve one in five checks for candidates outside the local approximation.
    distance = np.full(len(ids), np.inf)
    rank = np.linspace(1, 0, pool)
    picks = []
    for i in range(limit):
        if i % 5 == 4 and distance[pool:].max() > 1e-8:
            j = pool + distance[pool:].argmax()
        else:
            utility = rank + .8*np.minimum(distance[:pool], .5)
            utility[distance[:pool] <= 1e-8] = -np.inf
            if np.isneginf(utility).all():
                if distance[pool:].max() <= 1e-8:
                    break
                j = pool + distance[pool:].argmax()
            else:
                j = utility.argmax()
        picks.append(j)
        distance = np.minimum(distance, np.mean((actions-actions[j])**2, axis=1))
    chosen = data[picks]
    return chosen[:, 0].astype(int), chosen[:, 2:].reshape(len(chosen), 3, -1)
