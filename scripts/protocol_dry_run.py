"""Dry run of the draft four-door confirmatory scoring on development rows (no reserved data).

Reads archived development rows for the filter and a comparator, keeps held-out decisive pairs,
and reports pair success with a layout-cluster bootstrap (all rows of a layout resampled together,
across folds and initializations), plus the paired difference.

    python -m scripts.protocol_dry_run --filter filter --comparator unstructured --out docs/evidence/fourdoor-development/protocol_dry_run.json
"""
import argparse
import csv
import gzip
import io
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

RUNS = Path("docs/evidence/fourdoor-development/parity_runs")


def pair_results(model, readout):
    out = defaultdict(list)                  # layout -> list of pair successes (held-out decisive)
    for d in sorted(RUNS.glob(f"f?-{model}-i*")):
        by = defaultdict(dict)
        for r in csv.DictReader(io.StringIO(gzip.open(d / "rows.csv.gz", "rt").read())):
            if not r["readout"].endswith(":" + readout) or not r["kind"].startswith("opposite") or r["held"] != "1":
                continue
            by[(r["layout"], r["pair"], r["kind"])][r["which"]] = int(r["correct"])
        for (layout, _, _), m in by.items():
            out[layout].append(int(m["a"] and m["b"]))
    return out


def boot(per_layout, rng, B=2000):
    layouts = sorted(per_layout)
    stats = []
    for _ in range(B):
        pick = rng.choice(len(layouts), len(layouts))
        v = np.concatenate([per_layout[layouts[i]] for i in pick])
        stats.append(v.mean())
    return float(np.quantile(stats, 0.025)), float(np.quantile(stats, 0.975))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--filter", default="filter")
    p.add_argument("--comparator", default="unstructured")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    rng = np.random.default_rng(0)
    f = pair_results(a.filter, "joint")
    c = pair_results(a.comparator, "none")
    common = sorted(set(f) & set(c))
    res = dict(layouts=len(common), filter_pairs=int(sum(len(f[l]) for l in common)), comparator_pairs=int(sum(len(c[l]) for l in common)))
    res["filter_rate"] = float(np.mean(np.concatenate([f[l] for l in common])))
    res["filter_ci"] = boot({l: np.array(f[l]) for l in common}, rng)
    res["comparator_rate"] = float(np.mean(np.concatenate([c[l] for l in common])))
    res["comparator_ci"] = boot({l: np.array(c[l]) for l in common}, rng)
    diffs = []
    for _ in range(2000):
        pick = rng.choice(len(common), len(common))
        fv = np.concatenate([f[common[i]] for i in pick]).mean()
        cv = np.concatenate([c[common[i]] for i in pick]).mean()
        diffs.append(fv - cv)
    res["difference"] = res["filter_rate"] - res["comparator_rate"]
    res["difference_ci"] = (float(np.quantile(diffs, 0.025)), float(np.quantile(diffs, 0.975)))
    res["note"] = "Development rows only; intervals are conditional on the fixed trained initializations."
    a.out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
