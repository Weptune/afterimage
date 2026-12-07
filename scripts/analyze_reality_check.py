"""Paired policy comparison for the one-glance reality check (world-level bootstrap per seed)."""
import json, sys
from pathlib import Path
import numpy as np

root = Path(sys.argv[1]); seeds = (1729, 1730, 1731, 1732, 1733)
rng = np.random.default_rng(0)
out = {}
for dream in ("own", "swap"):
    for budget in (1, 2):
        per = {}
        for s in seeds:
            rows = json.load(open(root / f"rc-s{s}-{dream}" / "rows.json"))
            for pol in ("random", "fixed", "uncertainty", "oracle"):
                sub = sorted([r for r in rows if r["budget"] == budget and r["policy"] == pol], key=lambda r: r["seed"])
                per[(s, pol)] = {k: np.array([r[k] for r in sub], float) for k in ("brier_gain", "facts_corrected", "collateral_flips", "wrong_before")}
        line = {"wrong_facts_before_mean": float(np.mean([per[(s, "random")]["wrong_before"].mean() for s in seeds]))}
        for pol in ("random", "fixed", "uncertainty", "oracle"):
            for k in ("brier_gain", "facts_corrected", "collateral_flips"):
                line[f"{pol}.{k}"] = float(np.mean([per[(s, pol)][k].mean() for s in seeds]))
        for a, b in (("uncertainty", "random"), ("uncertainty", "fixed"), ("oracle", "uncertainty")):
            diffs, lows = [], []
            for s in seeds:
                d = per[(s, a)]["brier_gain"] - per[(s, b)]["brier_gain"]
                idx = rng.integers(0, len(d), (1000, len(d)))
                diffs.append(d.mean()); lows.append(np.percentile(d[idx].mean(1), 2.5))
            line[f"{a}-{b}.brier_gain"] = {"per_seed": np.round(diffs, 3).tolist(), "mean": float(np.mean(diffs)),
                                           "seeds_ci_above_0": int(sum(l > 0 for l in lows))}
        out[f"dream={dream},budget={budget}"] = line
print(json.dumps(out, indent=1))
json.dump(out, open(root / "rc-analysis.json", "w"), indent=1)
