"""Frozen analysis for the preregistered primary decision. Reads assay summaries only.

Usage: final_analysis.py --cohort A=<dir template with {seed}> --cohort B=<template> --pc A=<template> ...
Template example: runs/dream-contamination-v1/final-A-s{seed}. Verifies file hashes against the freeze manifest
unless --dry-run (development data), in which case the output says DRY RUN and carries no confirmatory meaning.
"""
import argparse, hashlib, json
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--cohort", action="append", required=True)
ap.add_argument("--pc", action="append", default=[])
ap.add_argument("--manifest", default="docs/final_freeze_manifest.json")
ap.add_argument("--expect-worlds", type=int, default=400)
ap.add_argument("--dry-run", action="store_true")
a = ap.parse_args()
SEEDS = (1729, 1730, 1731, 1732, 1733)
problems = []
if not a.dry_run:
    man = json.load(open(a.manifest))
    for f, h in man["file_sha256"].items():
        if hashlib.sha256(Path(f).read_bytes()).hexdigest() != h:
            problems.append(f"hash mismatch: {f}")


def load(template):
    out = {}
    for s in SEEDS:
        p = Path(template.format(seed=s)) / "summary.json"
        out[s] = json.load(open(p))
    return out


def primary(summ, key="DCE_false_swap_vs_neutral_armprobe_brier"):
    res = {}
    for s, d in summ.items():
        direct = d["summary"]["direct"]
        if direct["worlds"] != a.expect_worlds and not a.dry_run:
            problems.append(f"seed {s}: {direct['worlds']} worlds, expected {a.expect_worlds}")
        e = direct[key]
        res[s] = {"mean": e["mean"], "ci95": e["ci95"], "positive_ci": e["ci95"][0] > 0,
                  "probe_auc": direct["probe_quality"]["auc_removal_readout"]}
    return res


report = {"mode": "DRY RUN (development data, not confirmatory)" if a.dry_run else "CONFIRMATORY", "cohorts": {}}
supported = []
for item in a.cohort:
    name, tmpl = item.split("=", 1)
    r = primary(load(tmpl))
    n_pos = sum(v["positive_ci"] for v in r.values())
    mean = sum(v["mean"] for v in r.values()) / len(r)
    report["cohorts"][name] = {"per_seed": {str(k): v for k, v in r.items()}, "across_seed_mean": mean,
                               "seeds_with_ci_above_zero": n_pos, "meets_rule": mean > 0 and n_pos >= 4,
                               "min_probe_auc": min(v["probe_auc"] for v in r.values())}
    supported.append(mean > 0 and n_pos >= 4)
report["positive_control"] = {}
for item in a.pc:
    name, tmpl = item.split("=", 1)
    r = primary(load(tmpl))
    report["positive_control"][name] = {"seeds_with_ci_above_zero": sum(v["positive_ci"] for v in r.values()),
                                        "valid": all(v["positive_ci"] for v in r.values())}
pc_ok = all(v["valid"] for v in report["positive_control"].values()) if report["positive_control"] else False
report["run_valid"] = pc_ok and not problems
report["problems"] = problems
report["verdict"] = ("INVALID RUN" if not report["run_valid"] else
                     "content-specific contamination SUPPORTED in both cohorts" if all(supported)
                     else "NOT supported: report no reliable effect")
print(json.dumps(report, indent=1))
