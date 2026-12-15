"""Exact repair decisions with optional paid checks under the delayed-question law."""
from __future__ import annotations

import argparse
from itertools import permutations, product
import json
from pathlib import Path

import numpy as np

ROOT = Path("docs/evidence")
OUT = ROOT / "epwm-self-cal" / "repair_stopping.json"
PHYSICAL = np.array([[0., .8, .8, .95], [.8, 0., .8, .95],
                     [0., 0., 0., .95], [0., 0., 0., .95],
                     [0., 0., 0., 0.], [0., 0., 0., 0.]])
PRIOR = np.array([.25, .25, .125, .125, .125, .125])
ACTIONS = ("first candidate", "other candidate", "excluded door", "flash")
DEFER = .70
PRICES = np.arange(17) / 200


def channel(tables=None):
    """P(detector outcome | hidden room, physical check)."""
    if tables is None:
        return np.stack((1 - PHYSICAL, PHYSICAL), axis=-1)
    names = ("push", "push", "push", "flash")
    null = np.array([tables[k]["prob_y0"] for k in names])
    live = np.array([tables[k]["prob_y1"] for k in names])
    return null + PHYSICAL[..., None] * (live - null)


def stop_statistics(mass):
    """Mass-weighted correct, wrong, deferred and check counts if stopping now."""
    targets = mass.reshape(-1, 3, 2).sum(1)
    total = targets.sum(1)
    success = targets.max(1)
    repair = success > DEFER * total + 1e-14
    return np.column_stack((np.where(repair, success, 0.),
                            np.where(repair, total - success, 0.),
                            np.where(repair, 0., total),
                            np.zeros(len(mass))))


def utility(stats, fee):
    return stats[..., 0] + DEFER * stats[..., 2] - fee * stats[..., 3]


class Tree:
    """All unnormalized history masses, with hypothetical actions on a separate axis."""

    def __init__(self, law, depth):
        self.actions, self.bins = law.shape[1:]
        self.masses = [PRIOR[None, :]]
        self.stops = [stop_statistics(self.masses[0])]
        self.fixed = [self.stops[0]]
        for level in range(1, depth + 1):
            previous = self.masses[-1]
            children = previous[:, None, None, :] * law.transpose(1, 2, 0)
            np.testing.assert_allclose(children.sum(2).sum(-1),
                                       np.repeat(previous.sum(1, keepdims=True), self.actions, axis=1))
            self.masses.append(children.reshape(-1, len(PRIOR)))
            scores = stop_statistics(self.masses[-1])
            self.stops.append(scores)
            shape = (self.actions, self.bins) * level + (4,)
            sums = scores.reshape(shape).sum(axis=tuple(range(1, 2 * level, 2)))
            sums = sums.reshape(-1, 4)
            sums[:, 3] = level
            self.fixed.append(sums)

    def adaptive(self, budget, fee, optional):
        children = self.stops[budget]
        root_action = -1
        for depth in range(budget - 1, -1, -1):
            masses = self.masses[depth].sum(1)
            trial = children.reshape(-1, self.actions, self.bins, 4).sum(2)
            trial[..., 3] += masses[:, None]
            win = utility(trial, fee).argmax(1)
            children = trial[np.arange(len(win)), win]
            if optional:
                stop = self.stops[depth]
                skip = utility(stop, fee) >= utility(children, fee) - 1e-13
                children[skip] = stop[skip]
                win[skip] = -1
            root_action = int(win[0])
        return children[0], root_action

    def best_fixed(self, budget, fee):
        stats = np.concatenate(self.fixed[:budget + 1])
        return stats[utility(stats, fee).argmax()]

    def price_limit(self, budget):
        lo, hi = 0., 1.
        for _ in range(44):
            mid = (lo + hi) / 2
            stats, _ = self.adaptive(budget, mid, True)
            if utility(stats, mid) > DEFER + 1e-11:
                lo = mid
            else:
                hi = mid
        return lo


def brute(law, mass, remaining, fee, optional):
    """Slow direct enumeration for checking the vectorized two-check recursion."""
    p = mass.reshape(3, 2).sum(0)
    stop = max(float(p.max()), DEFER * float(p.sum()))
    if remaining == 0:
        return stop
    best = stop if optional else -np.inf
    for action in range(law.shape[1]):
        expected = -fee * mass.sum()
        for obs in range(law.shape[2]):
            expected += brute(law, mass * law[:, action, obs], remaining - 1, fee, optional)
        best = max(best, expected)
    return best


def symmetry(law):
    maps = np.asarray(list(permutations(range(4))))
    swap = np.array([1, 0, 2, 3])
    partner = np.array([np.flatnonzero((maps == swap[p]).all(1))[0] for p in maps])
    state_swap = np.arange(6) ^ 1
    joints = np.stack([law[:, p] for p in maps])
    np.testing.assert_array_equal(joints, joints[partner][:, state_swap])
    np.testing.assert_array_equal(PRIOR, PRIOR[state_swap])
    rng = np.random.default_rng(20602)
    max_target_error = 0.
    max_mapping_error = 0.
    for _ in range(128):
        mapping = np.full(24, 1. / 24)
        for _ in range(16):
            m = mapping[:, None] * PRIOR
            for _ in range(3):
                a = rng.integers(4)
                b = rng.choice(law.shape[-1], p=np.einsum("ps,psb->b", m, joints[:, :, a]))
                m *= joints[:, :, a, b]
                m /= m.sum()
                max_target_error = max(max_target_error, abs(m[:, ::2].sum() - .5))
                mapping = m.sum(1)
                max_mapping_error = max(max_mapping_error, abs(mapping - mapping[partner]).max())
    assert max_target_error < 1e-12 and max_mapping_error < 1e-12
    return dict(histories=128, rooms=16, checks_per_room=3, max_target_error=max_target_error,
                max_mapping_error=max_mapping_error)


def record(stats, fee):
    np.testing.assert_allclose(stats[:3].sum(), 1.)
    return dict(net=float(utility(stats, fee)), correct=float(stats[0]),
                wrong=float(stats[1]), deferred=float(stats[2]), expected_checks=float(stats[3]))


def compute():
    cal = json.loads((ROOT / "delayed-question-ladder" / "vision_calibration.json").read_text())
    channels = {"clean_binary": channel()}
    channels.update({f"noise_stale_{s}": channel(row["soft4_channels"]["noise_stale"])
                     for s, row in cal["pu_seeds"].items()})
    results = {}
    for name, law in channels.items():
        tree = Tree(law, 3)
        for policy, budget, cost in product((False, True), range(1, 3), (.0, .05, .075)):
            observed = utility(tree.adaptive(budget, cost, policy)[0], cost)
            np.testing.assert_allclose(observed, brute(law, PRIOR, budget, cost, policy), atol=1e-12)
        rows = {}
        for budget in (1, 2, 3):
            price_rows = []
            for fee in PRICES:
                optional, a = tree.adaptive(budget, fee, True)
                forced, _ = tree.adaptive(budget, fee, False)
                fixed = tree.best_fixed(budget, fee)
                vals = [utility(x, fee) for x in (optional, forced, fixed)]
                assert vals[0] + 1e-12 >= max(vals[1:]) and vals[0] + 1e-12 >= DEFER
                price_rows.append(dict(fee=float(fee), stop=record(optional, fee),
                                       forced=record(forced, fee), fixed=record(fixed, fee),
                                       first_check=ACTIONS[a] if a >= 0 else None))
            gain = price_rows[10]["stop"]["net"] - DEFER
            # Strictly exceed the immediate deferral baseline after paying for a perfect map.
            n = int(np.floor(.4 / gain)) + 1 if gain > 1e-10 else None
            rows[str(budget)] = dict(limit=tree.price_limit(budget), grid=price_rows,
                                     rooms_to_beat_deferral_given_perfect_map=n)
        results[name] = rows
    return dict(baseline=DEFER, channels=results, symmetry=symmetry(channels["noise_stale_19101"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    formatted = json.dumps(compute(), indent=2) + "\n"
    if args.write:
        OUT.write_text(formatted, encoding="utf8")
    elif json.loads(formatted) != json.loads(OUT.read_text(encoding="utf8")):
        raise ValueError("Exact repair economics differ from the saved results")
    print("Verified the exact repair stopping policies and the candidate-swap symmetry.")


if __name__ == "__main__":
    main()
