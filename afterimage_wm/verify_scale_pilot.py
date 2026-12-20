"""Replay the eight locked final checkpoints and compare paired scaling effects."""
import argparse
import csv
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import torch

from .analyze_scale import decisions
from .build_cascade import digest
from .scale_validation import TRANSFER, development, fingerprint
from .train_scale import CHECKS, DOC, OUT, checked_plan, evaluation, initialize, write_json


def compare_factors(cases, effects):
    """Compute the four simple effects and compare the mean effects directly."""
    names = ("size", "volume", "diversity")
    means, simple = {}, {}
    for axis, name in enumerate(names):
        changes = {}
        for levels, (run, x) in cases.items():
            if levels[axis]:
                continue
            high = list(levels)
            high[axis] = True
            paired_run, y = cases[tuple(high)]
            changes[run+" to "+paired_run] = y-x
        assert len(changes) == 4
        simple[name] = {k: float(v.mean()) for k,v in changes.items()}
        means[name] = np.mean(list(changes.values()), axis=0)
        np.testing.assert_allclose(means[name].mean(), effects[name]["gain"], atol=1e-12)
        np.testing.assert_allclose(means[name].mean(1),
                                   [effects[name]["by_law"][law] for law in TRANSFER], atol=1e-12)
    # Additional exploratory intervals for differences between main effects.
    pairs = {a+"_minus_"+b: means[a]-means[b] for a,b in combinations(names,2)}
    delta = np.stack(list(pairs.values()))
    center = delta.mean((1,2))
    rng = np.random.default_rng(18122904)
    draws = np.zeros((10000,len(pairs)))
    for k in range(delta.shape[1]):
        n = delta.shape[2]
        counts = rng.multinomial(n,np.full(n,1/n),size=len(draws))
        draws += counts @ delta[:,k].T / (n*delta.shape[1])
    radius = np.quantile(abs(draws-center).max(1), .95)
    comparisons = {k:dict(difference=float(d), simultaneous95=[float(d-radius),float(d+radius)])
                   for k,d in zip(pairs,center,strict=True)}
    return simple, comparisons


@torch.inference_mode()
def verify(out):
    if not __debug__:
        raise RuntimeError("Enable assertions for verification")
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    locked = json.loads((out/"locked.json").read_text())
    plan, _ = checked_plan()
    assert plan == locked["protocol"] == json.loads((out/"protocol.json").read_text())
    assert digest(out/"effects.json") == locked["summary"]
    effects = json.loads((out/"effects.json").read_text())
    dev = development()
    assert {k:fingerprint(b) for k,b in dev.items()} == plan["validation"]
    rows, cases, hashes = [], {}, {}
    for job in plan["jobs"]:
        name = job["run"]
        log = locked["results"][name]
        assert log == json.loads((out/(name+".json")).read_text())
        assert job == log["job"] and log["history"][-1]["step"] == job["steps"]
        assert set(log["validation"]) == set(map(str,CHECKS))
        for ext, field in ((".pt","weights"),(".npz","decisions")):
            assert digest(out/(name+ext)) == log[field]
        net = initialize(job,"cuda").eval()
        net.load_state_dict(torch.load(out/(name+".pt"),map_location="cpu",weights_only=True))
        report, paths = evaluation(net,dev,"cuda",job)
        saved = log["validation"][str(job["steps"])]
        assert report == {k:v for k,v in saved.items() if k!="train_seconds"}
        hashes[name] = {k:report[k]["forecast_sha256"] for k in dev}
        with np.load(out/(name+".npz")) as archive:
            for law in TRANSFER:
                for k,arr in decisions(dev[law],paths[law]).items():
                    np.testing.assert_array_equal(arr,archive[law+"_"+k])
            gain = np.stack([archive[k+"_excess"] for k in TRANSFER])
        axes = job["width"]==224, job["pairs"]==12288, job["families"]==12
        cases[axes] = name, gain
        for step in CHECKS:
            record = log["validation"][str(step)]
            row = dict(run=name, parameters=job["parameters"], pairs=job["pairs"],
                       laws=job["families"], step=step, fit_seconds=record["train_seconds"],
                       run_peak_reserved_mib=log["peak_reserved_mib"])
            for split in ("source",*TRANSFER):
                score = record[split]["methods"]["model"]
                for metric in ("above_blind","matched_minus_swapped","mean_error_mm","utility"):
                    row[split+"_"+metric] = score[metric]
            for k,v in record.items():
                if k.startswith("transfer_"):
                    row[k] = v
            rows.append(row)
        print(name, "forecasts and choices reproduced", flush=True)
        del net, paths
    assert len(cases)==len(locked["results"])==8
    simple, comparisons = compare_factors(cases,effects["contrasts"])
    with (DOC/"pilot-scores.csv").open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json(DOC/"pilot-effects.json",dict(**effects, simple_effects=simple,
               exploratory_effect_differences=comparisons, forecast_hashes=hashes,
               locked_sha256=digest(out/"locked.json"), scores_sha256=digest(DOC/"pilot-scores.csv")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=OUT)
    verify(parser.parse_args().out)
