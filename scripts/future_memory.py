"""Exact and fitted finite memories for noisy parity. python -m scripts.future_memory"""
from collections import Counter
from fractions import Fraction as F
from itertools import product
import json
from pathlib import Path

REGIMES = {"fixed": (75,), "variable": (55, 75)}
OUT = Path("docs/evidence/memory-action")
N = 65536


def distribution(regime):
    # Index x = 2 * first vote + strength. Context j = 2 * late reliability index + late vote.
    qs = REGIMES[regime]
    table = {}
    for x, j, y in product(range(4), range(2 * len(qs)), range(2)):
        r, q = (60, 90)[x % 2], qs[j // 2]
        table[x, j, y] = F((r if x // 2 == y else 100-r) * (q if j % 2 == y else 100-q),
                           40000 * len(qs))
    assert sum(table.values()) == 1
    return table


def codebook(k):
    # Restricted growth strings remove label permutations.
    for code in product(range(k), repeat=4):
        if all(v <= 1 + max(code[:i], default=-1) for i, v in enumerate(code)):
            yield code


def fit(table, k):
    """Empirical risk minimization. Future inputs are available only to the decoder."""
    width = 1 + max(j for x, j, y in table)
    best = None
    for code in codebook(k):
        counts = Counter()
        for (x, j, y), p in table.items():
            counts[code[x], j, y] += p
        rule = []
        score = 0
        for m, j in product(range(k), range(width)):
            a, b = counts[m, j, 0], counts[m, j, 1]
            rule.append(int(b > a))
            score += max(a, b)
        if best is None or score > best[0]:
            best = score, code, rule
    return best


def evaluate(table, code, rule):
    width = 1 + max(j for x, j, y in table)
    overall = good = conflict = 0
    for (x, j, y), p in table.items():
        ok = rule[width * code[x] + j] == y
        overall += p * ok
        if x // 2 != j % 2:
            conflict += p
            good += p * ok
    return overall, good / conflict


def frontier():
    t = distribution("fixed")
    scores = {evaluate(t, e, d) for e in product(range(2), repeat=4)
              for d in product(range(2), repeat=4)}
    return sorted((a,b) for a,b in scores if not any(
        i >= a and j >= b and (i,j) != (a,b) for i,j in scores))


def sample(seed, regime):
    import numpy as np
    # Identical first cue and latent classes across regimes.
    rng = np.random.default_rng([seed, 1226])
    y = rng.integers(2, size=N)
    strength = rng.integers(2, size=N)
    x = 2*(y ^ (rng.random(N) >= (.6 + .3*strength))) + strength
    u, v = rng.random((2, N))
    qi = (u >= .5).astype(int) if regime == "variable" else np.zeros(N, int)
    j = 2*qi + (y ^ (v >= np.array(REGIMES[regime])[qi]/100))
    return Counter(zip(x.tolist(), j.tolist(), y.tolist()))


def neural(counts, k, seed):
    """Learn stochastic encoder + binary decoder by empirical expected accuracy.
    Average over possible messages while fitting. Test one hard message, never a soft vector.
    """
    import torch
    torch.manual_seed(seed)
    width = 1 + max(j for x,j,y in counts)
    data = torch.zeros(4, width, 2)
    for key, count in counts.items():
        data[key] = count/N
    enc = torch.randn(4, k, requires_grad=True)
    dec = torch.randn(k, width, requires_grad=True)
    opt = torch.optim.Adam([enc, dec], lr=.06)
    for _ in range(600):
        p = enc.softmax(1) @ dec.sigmoid()
        loss = ((data[:,:,0]-data[:,:,1])*p).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return enc.argmax(1).tolist(), (dec > 0).int().flatten().tolist()


def run():
    import torch
    torch.set_num_threads(1)
    result = {"frontier": [[str(a),str(b)] for a,b in frontier()], "sample_size": N}
    for regime in REGIMES:
        t = distribution(regime)
        results = []
        for k in range(1, 5):
            bound, enc, dec = fit(t, k)
            records = []
            for seed in range(1, 6):
                counts = sample(seed, regime)
                _, e, d = fit(counts, k)
                for method, code, rule in [("empirical", e, d), ("gradient", *neural(counts, k, seed))]:
                    acc, conflict = evaluate(t, code, rule)
                    assert acc <= bound
                    records.append(dict(method=method, seed=seed, code=code, rule=rule,
                                        accuracy=str(acc), conflict=str(conflict), regret=str(bound-acc)))
            results.append(dict(states=k, optimum=str(bound), code=enc, rule=dec, trials=records))
            print(regime, k, bound, Counter((r["method"], r["accuracy"]) for r in records), flush=True)
        result[regime] = results
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/"future.json").write_text(json.dumps(result, indent=1)+"\n")


if __name__ == "__main__":
    run()
