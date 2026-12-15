"""Search for a physical record that carries information and tests the next image."""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from itertools import product
import json
from pathlib import Path

import numpy as np

OUT = Path("docs/evidence/physical-record")
STALE = .30
FEE = .04
WEIGHTS = np.linspace(0., 1., 9)
SEEDS = range(26301, 26306)


@dataclass(frozen=True)
class Scene:
    positions: int
    anchor: bool = True
    replay: str = "opening"
    misread: float = 0.
    write_failure: float = 0.

    def states(self):
        return np.array(list(product(range(self.positions), (0, 1), (0, 1))))

    def views(self):
        return (self.positions if self.anchor else 1) * 4 * self.positions


def camera_law(scene, start, write, fresh):
    n = scene.positions
    current = (1 - scene.write_failure) * np.eye(n)[write] + scene.write_failure * np.eye(n)[start]
    if fresh or scene.replay == "after_write":
        seen = current
    elif scene.replay == "opening":
        seen = np.eye(n)[start]
    elif scene.replay == "archive":
        seen = np.full(n, 1 / n)
    else:
        raise ValueError(scene.replay)
    if n > 1:
        seen = (1 - scene.misread) * seen + scene.misread * (1 - seen) / (n - 1)
    return seen


def outcome_trials(scene):
    """Enumerate public observations and the two separately scored answers."""
    states = scene.states()
    n = scene.positions
    shape = (len(states), n, 2, 2, n)
    obs = np.empty(shape, dtype=np.int16)
    other = np.empty_like(obs)
    prob = np.empty(shape, dtype=float)
    modes = np.broadcast_to(np.arange(2)[None, None, :, None, None], shape)
    for i, (r, a, b) in enumerate(states):
        for w, fresh, card in product(range(n), (0, 1), (0, 1)):
            clue = (a, b)[card]
            obs[i, w, fresh, card] = 4 * n * (r if scene.anchor else 0) + (2 * card + clue) * n + np.arange(n)
            other[i, w, fresh, card] = (b, a)[card]
            prob[i, w, fresh, card] = .5 * (1 - STALE if fresh else STALE) * camera_law(scene, r, w, fresh)
    np.testing.assert_allclose(prob.sum((2, 3, 4)), 1.)
    return obs, other, modes, prob


def evidence(scene, samples=None, rng=None):
    """Joint mass of public observation and answer under each opening and write."""
    states = scene.states()
    obs, other, modes, pr = outcome_trials(scene)
    joint = np.zeros((len(states), scene.positions, 2, scene.views(), 2))
    for i, w in product(range(len(states)), range(scene.positions)):
        mass = pr[i, w].ravel()
        if samples is not None:
            mass = rng.multinomial(samples, mass) / samples
        for question, truth in enumerate((other[i, w], modes[i, w])):
            np.add.at(joint[i, w, question], (obs[i, w].ravel(), truth.ravel()), mass / len(states))
    moves = (states[:, 0, None] != np.arange(scene.positions)) / len(states)
    return joint, moves


def possible_codes(n, width, left, stop):
    return (np.arange(left, stop, dtype=np.int64)[:, None] // (n ** np.arange(width))) % n


def best_writers(scene, joint, moves, weights):
    """Exhaustive search. With a public reference, different starts separate exactly."""
    n = scene.positions
    groups = np.array_split(np.arange(len(joint)), n if scene.anchor else 1)
    chosen = np.zeros((len(weights), len(joint)), dtype=np.int64)
    for group in groups:
        tables = joint[group].reshape(len(group), n, -1)
        if scene.anchor:
            r = int(scene.states()[group[0], 0])
            tables = joint[group, :, :, 4*n*r:4*n*(r+1), :].reshape(len(group), n, -1)
        num_codes = n ** len(group)
        best = np.full(len(weights), -np.inf)
        for left in range(0, num_codes, 8192):
            codes = possible_codes(n, len(group), left, min(num_codes, left + 8192))
            pred = np.zeros((len(codes), tables.shape[-1]))
            paid = np.zeros(len(codes))
            for j, i in enumerate(group):
                pred += tables[j, codes[:, j]]
                paid += moves[i, codes[:, j]]
            scores = pred.reshape(len(codes), 2, -1, 2).max(-1).sum(-1)
            objective = scores[:, 0, None] * weights + scores[:, 1, None] * (1 - weights) - FEE * paid[:, None]
            idx = objective.argmax(0)
            vals = objective[idx, np.arange(len(weights))]
            win = vals > best + 1e-13
            best[win] = vals[win]
            chosen[np.ix_(win, group)] = codes[idx[win]]
    return chosen


def score(code, joint, moves, decoder=None, recall_weight=.5):
    idx = np.arange(len(code))
    dist = joint[idx, code].sum(0)
    if decoder is None:
        # Unseen records guess arbitrary past bits and the more likely camera mode.
        decoder = np.where(dist.sum(-1) > 0, dist.argmax(-1), np.array([[0], [1]]))
    values = np.take_along_axis(dist, decoder[..., None], axis=-1).sum(1).ravel()
    written = moves[idx, code].sum()
    return dict(recall=float(values[0]), live_status=float(values[1]), moves=float(written),
                utility=float(recall_weight * values[0] + (1 - recall_weight) * values[1] - FEE * written),
                code=code.tolist()), decoder


def controls(scene):
    r, a, b = scene.states().T
    n = scene.positions
    return {"leave": r, "liveness_only": (r + 1) % n, "first_bit": a % n,
            "parity_fixed": (a ^ b) % n, "parity_relative": (r + 1 + (a ^ b)) % n}


def frozen_camera_error(scene, code, decoder):
    """Conditional error rates for the original camera decision on a new law."""
    obs, _, modes, probs = outcome_trials(scene)
    ids = np.arange(len(code))
    given = modes[ids, code]
    predicted = decoder[1, obs[ids, code]]
    mass = probs[ids, code]
    return dict(false_live=float(mass[(given == 0) & (predicted == 1)].sum() / (len(code) * STALE)),
                false_stale=float(mass[(given == 1) & (predicted == 0)].sum() / (len(code) * (1 - STALE))))


def compute():
    scenarios = {
        "one_position": Scene(1),
        "two_positions": Scene(2),
        "three_positions": Scene(3),
        "no_anchor": Scene(3, anchor=False),
        "misread": Scene(3, misread=.10),
        "archive": Scene(3, replay="archive"),
        "failed_write": Scene(3, write_failure=.20),
        "after_write_replay": Scene(3, replay="after_write"),
    }
    results = {}
    for name, scene in scenarios.items():
        joint, moves = evidence(scene)
        codes = best_writers(scene, joint, moves, WEIGHTS)
        points = [dict(weight=float(w), **score(c, joint, moves, recall_weight=w)[0])
                  for w, c in zip(WEIGHTS, codes)]
        results[name] = dict(scene=asdict(scene), possible_writers=scene.positions ** len(joint),
                             frontier=points, baseline={k: score(c, joint, moves)[0]
                                                       for k, c in controls(scene).items()})
        print(name, {k: round(points[4][k], 4) for k in ("recall", "live_status", "moves", "utility")})
    scene = scenarios["three_positions"]
    joint, moves = evidence(scene)
    code = np.array(results["three_positions"]["frontier"][4]["code"])
    _, decoder = score(code, joint, moves)
    transfer = {}
    for name in ("three_positions", "misread", "archive", "failed_write", "after_write_replay"):
        target = scenarios[name]
        test, _ = score(code, *evidence(target), decoder)
        transfer[name] = {**test, **frozen_camera_error(target, code, decoder)}
    learned = {}
    for samples in (32, 128):
        rows = []
        for seed in SEEDS:
            train, _ = evidence(scene, samples, np.random.default_rng(seed))
            code, = best_writers(scene, train, moves, np.array([.5]))
            fit, decoder = score(code, train, moves)
            test, _ = score(code, joint, moves, decoder)
            rows.append(dict(seed=seed, train=fit, exact_test=test))
        learned[str(samples)] = rows
    return {"stale_probability": STALE, "move_fee": FEE, "scenarios": results,
            "fitted": learned, "frozen_transfer": transfer}


def reference_binary():
    """Independent direct enumeration of the basic two-position experiment."""
    best = []
    for mapping in product((0, 1), repeat=8):
        recall, status = {}, {}
        moved = 0
        for r, a, b in product((0, 1), repeat=3):
            w = mapping[4*r + 2*a + b]
            moved += (w != r)/8
            for fresh, p in ((False, .3), (True, .7)):
                for j, clue, missing in ((0, a, b), (1, b, a)):
                    public = r, j, clue, w if fresh else r
                    recall.setdefault(public, [0., 0.])[missing] += p / 16
                    status.setdefault(public, [0., 0.])[fresh] += p / 16
        best.append(.5 * (sum(map(max, recall.values())) + sum(map(max, status.values()))) - FEE * moved)
    return max(best)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    result = compute()
    fresh = result["scenarios"]
    np.testing.assert_allclose(fresh["two_positions"]["frontier"][4]["utility"], reference_binary(), atol=1e-12)
    np.testing.assert_allclose(fresh["three_positions"]["frontier"][4]["recall"], 1 - .5*STALE)
    np.testing.assert_allclose(fresh["three_positions"]["frontier"][4]["live_status"], 1.)
    np.testing.assert_allclose(fresh["after_write_replay"]["frontier"][4]["live_status"], 1 - STALE)
    np.testing.assert_allclose(result["frozen_transfer"]["after_write_replay"]["false_live"], 1.)
    formatted = json.dumps(result, indent=2) + "\n"
    path = OUT / "results.json"
    if args.write:
        OUT.mkdir(exist_ok=True, parents=True)
        path.write_text(formatted, encoding="utf8")
    else:
        existing = json.loads(path.read_text(encoding="utf8"))
        if existing != result:
            raise ValueError("Saved and regenerated exact results differ")
    print("Verified exhaustive search, the independent binary bound and the replay control.")


if __name__ == "__main__":
    main()
