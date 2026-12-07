"""Development-only precision simulation for the primary controlled DCE (false swap vs removal).

Resamples per-world effects from a pilot rows.json and reports the 95% bootstrap CI half-width and the
probability that the interval excludes zero, for candidate world counts. Uses development data only.
"""
import json, sys
import numpy as np

rows = json.load(open(sys.argv[1]))
cond = sys.argv[2] if len(sys.argv) > 2 else "direct"
d = np.array([(r["p_swap"] - r["truth"]) ** 2 - (r["p_removed"] - r["truth"]) ** 2
              for r in rows if r["recontact"] == cond])
rng = np.random.default_rng(0)
print(f"pilot worlds={len(d)} mean={d.mean():.4f} sd={d.std(ddof=1):.4f}")
for n in (50, 100, 200, 400, 800):
    halfs, excl = [], 0
    for _ in range(300):
        s = rng.choice(d, n)
        b = rng.choice(s, (500, n)).mean(1)
        lo, hi = np.percentile(b, [2.5, 97.5])
        halfs.append((hi - lo) / 2)
        excl += lo > 0
    print(f"n={n:4d} CI half-width={np.mean(halfs):.4f} P(CI excludes 0)={excl / 300:.2f}")
