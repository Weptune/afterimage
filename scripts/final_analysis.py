"""Frozen analysis for the preregistered primary decision. Recomputes direct scores from registered raw rows.

Usage: final_analysis.py --cohort A=<dir template with {seed}> --cohort B=<template> --pc A=<template> ...
Template example: runs/dream-contamination-v1/final-A-s{seed}. Verifies file hashes against the freeze manifest
unless --dry-run (development data), in which case the output says DRY RUN and carries no confirmatory meaning.
"""
import argparse, json
from pathlib import Path
from scripts.study_lock import digest, load_lock, validate_run, validate_rows
from afterimage.contamination import summarize

ap = argparse.ArgumentParser()
ap.add_argument("--cohort", action="append", required=True)
ap.add_argument("--pc", action="append", default=[])
ap.add_argument("--manifest", default="docs/final_freeze_manifest.json")
ap.add_argument("--expect-worlds", type=int, help="Optional additional world-count check")
ap.add_argument("--dry-run", action="store_true")
ap.add_argument("--lock-sha256")
a = ap.parse_args()
SEEDS = (1729, 1730, 1731, 1732, 1733)
problems = []
if not a.dry_run:
    if not a.lock_sha256:
        ap.error("Supply the recorded --lock-sha256 for confirmatory analysis")
    man = load_lock(a.manifest, a.lock_sha256)
    names = [item.split("=", 1)[0] for item in a.cohort]
    controls = [item.split("=", 1)[0] for item in a.pc]
    if sorted(names) != ["A", "B"] or sorted(controls) != ["A", "B"]:
        ap.error("Supply cohorts A and B once each for both standard and positive-control runs")


def load(template, name, persistence):
    out = {}
    for s in SEEDS:
        p = Path(template.format(seed=s)) / "summary.json"
        result = json.loads(p.read_text())
        if not a.dry_run:
            run = result["manifest"]
            if run.get("lock_sha256") != a.lock_sha256:
                raise ValueError(f"{p}: run lock mismatch")
            validate_run(man, name, s, persistence, run)
            raw_rows = (p.parent / "rows.json").read_bytes()
            if digest(raw_rows) != run.get("rows_sha256"):
                raise ValueError(f"{p}: raw row digest mismatch")
            rows = json.loads(raw_rows)
            validate_rows(rows, man["cohorts"][name])
            direct = summarize(rows)["direct"]
            if direct != result["summary"]["direct"]:
                raise ValueError(f"{p}: direct estimates differ from raw records")
        out[s] = result
    return out


def primary(summ, current_cohort, key="DCE_false_swap_vs_neutral_armprobe_brier"):
    res = {}
    for s, d in summ.items():
        direct = d["summary"]["direct"]
        if a.expect_worlds is not None and direct["worlds"] != a.expect_worlds:
            problems.append(f"seed {s}: {direct['worlds']} worlds, expected {a.expect_worlds}")
        e = direct[key]
        res[s] = {"mean": e["mean"], "ci95": e["ci95"], "positive_ci": e["ci95"][0] > 0,
                  "probe_auc": direct["probe_quality"]["auc_removal_readout"]}
    return res


report = {"mode": "DRY RUN (development data, not confirmatory)" if a.dry_run else "CONFIRMATORY", "cohorts": {}}
supported = []
for item in a.cohort:
    name, tmpl = item.split("=", 1)
    r = primary(load(tmpl, name, 0.0), name)
    n_pos = sum(v["positive_ci"] for v in r.values())
    mean = sum(v["mean"] for v in r.values()) / len(r)
    report["cohorts"][name] = {"per_seed": {str(k): v for k, v in r.items()}, "across_seed_mean": mean,
                               "seeds_with_ci_above_zero": n_pos, "meets_rule": mean > 0 and n_pos >= 4,
                               "min_probe_auc": min(v["probe_auc"] for v in r.values())}
    supported.append(mean > 0 and n_pos >= 4)
report["positive_control"] = {}
for item in a.pc:
    name, tmpl = item.split("=", 1)
    r = primary(load(tmpl, name, 0.9), name)
    report["positive_control"][name] = {"seeds_with_ci_above_zero": sum(v["positive_ci"] for v in r.values()),
                                        "valid": all(v["positive_ci"] for v in r.values())}
pc_ok = all(v["valid"] for v in report["positive_control"].values()) if report["positive_control"] else False
if not a.dry_run:
    pc_ok = report["positive_control"]["A"]["valid"]  # preregistered gate is on A
report["run_valid"] = pc_ok and not problems
report["problems"] = problems
report["verdict"] = ("INVALID RUN" if not report["run_valid"] else
                     "donor-state effect SUPPORTED in both cohorts" if all(supported)
                     else "NOT supported: report no reliable effect")
print(json.dumps(report, indent=1))

if not report["run_valid"]:
    raise SystemExit(1)
