"""Combine per-seed assay summaries. Seed variation is reported separately from world-level intervals."""
import json, sys
import numpy as np

paths = sys.argv[1:]
data = [json.load(open(p)) for p in paths]
for cond in ("direct", "partial"):
    est = [d["summary"][cond]["DCE_false_swap_vs_removal_brier"] for d in data]
    means = np.array([e["mean"] for e in est])
    print(f"{cond}: per-seed DCE = {np.round(means, 4).tolist()}")
    print(f"   seeds with world-level 95% CI above 0: {sum(e['ci95'][0] > 0 for e in est)}/{len(est)}")
    print(f"   across-seed mean={means.mean():.4f} sd={means.std(ddof=1) if len(means) > 1 else float('nan'):.4f} min={means.min():.4f} max={means.max():.4f}")
