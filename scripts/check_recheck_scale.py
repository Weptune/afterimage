"""Reconstruct width comparisons and check the one-way ceiling by enumeration."""
from itertools import product
from math import comb
import json
from pathlib import Path
import numpy as np

ROOT = Path("docs/evidence/active-recheck")


def ceiling(k):
    return sum(comb(6, m)*(3/8)**m*(5/8)**(6-m)*(2/3)**max(m-k, 0) for m in range(7))


def enumerate_oracle():
    # For a specified a->b, the 8 equally likely outcomes of each true
    # two-bit label and independent coin encode all possible measurements.
    elementary = np.array(list(product(range(8), repeat=6)), dtype=np.uint8)
    actual = elementary//2
    observed = np.where(elementary == 1, 1, actual)
    affected = observed == 1
    rank = np.cumsum(affected, axis=1)
    return [float(((actual == observed) | (affected & (rank <= k))).all(1).mean())
            for k in range(7)]


def summarize():
    limits = enumerate_oracle()
    assert np.allclose(limits, [ceiling(k) for k in range(7)])
    with np.load(ROOT.parent/"active-calibration"/"family.npz") as bank:
        y = bank["answers"][:, json.loads((ROOT/"scores.json").read_text())["order"][:6]]
    with np.load(ROOT/"sparse.npz") as bank:
        truth = y[bank["ids"][:, -1]]
        obs = y[bank["twins"][:, -1]]
    wrong = obs != truth
    n = len(obs)
    ix = np.arange(n)
    unchanged = ~wrong.any(1)
    results = dict(oracle=limits, runs={}, means={})
    with np.load(ROOT/"scale-scores.npz") as scores:
        assert len(scores.files) == 30
        for rate in (.003, .0003):
            for width in (32, 256, 1024):
                tag = f"w{width}_lr{rate}"
                exacts, metrics = [], []
                for seed in range(1, 6):
                    key = f"{tag}_{seed}"
                    p = scores[key]
                    assert p.shape == (2*n, 6) and ((p >= 0) & (p <= 1)).all()
                    q = p[:n].argmax(1)
                    buy = p.max(1) > .10
                    fixes = (wrong.sum(1) == 1) & wrong[ix, q]
                    exact = unchanged | (buy[:n] & fixes)
                    exacts.append(exact)
                    row = dict(exact=float(exact.mean()), forced=float((unchanged | fixes).mean()),
                               buy=float(buy[:n].mean()), healthy=float(buy[n:].mean()),
                               brier=float(((p[:n]-wrong)**2).mean(dtype=float)/2 +
                                           (p[n:]**2).mean(dtype=float)/2),
                               net=float(exact.mean()-.1*buy[:n].mean()))
                    results["runs"][key] = row
                    metrics.append(row)
                summary = {k:float(np.mean([r[k] for r in metrics])) for k in metrics[0]}
                if width == 32:
                    baseline = np.array(exacts, float)
                else:
                    delta = np.array(exacts, float)-baseline
                    summary["per_seed_delta"] = delta.mean(1).tolist()
                    summary["delta"] = float(delta.mean())
                    rng = np.random.default_rng(4923)
                    changes = delta.mean(0)
                    draws = np.concatenate([changes[rng.integers(n, size=(100, n))].mean(1)
                                            for _ in range(50)])
                    summary["history_interval"] = np.quantile(draws, [.025, .975]).tolist()
                results["means"][tag] = summary
    return results


if __name__ == "__main__":
    result = summarize()
    assert result == json.loads((ROOT/"scale.json").read_text())
    print("Verified 30 policies and 262,144 equally likely fault outcomes for each budget.")
