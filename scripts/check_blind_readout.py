"""Check whether the blind donor state contains a decodable wall fact before sensory recontact."""
import argparse
import json
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from afterimage.contamination import SPLITS, auc, brier, fit_probe, run_episode
from afterimage.environment import build_map, fingerprint
from afterimage.training import checkpoint
from scripts.study_lock import digest


def donor_states(model, shape, seeds):
    records = []
    for index, seed in enumerate(seeds):
        donor = seeds[(index + 1) % len(seeds)]
        result = run_episode(model, seed, seed, shape=shape, blind=12, recontact=None, donor_seed=donor)
        records.append((seed, donor, result["features"], result["donor_truth"], result["dream_truth"]))
    return records


def evaluate(model_path, directory):
    data = json.loads((directory / "summary.json").read_text())
    run = data["manifest"]
    raw = (directory / "rows.json").read_bytes()
    if (run["split"] != "development" or run["persistence"] != 0 or run["blind_steps"] != 12
            or run["checkpoint_sha256"] != digest(model_path.read_bytes()) or run["rows_sha256"] != digest(raw)):
        raise ValueError("Expected an intact, unmodified development run with blind horizon 12")
    direct = {r["seed"]: r for r in json.loads(raw) if r["recontact"] == "direct"}
    seeds = list(range(run["dev_base"], run["dev_base"] + run["worlds"]))
    probe_seeds = list(range(SPLITS["probe_train"], SPLITS["probe_train"] + run["probe_worlds"]))
    maps = lambda ids: {fingerprint(build_map(i)[0]) for i in ids}
    if set(direct) != set(seeds) or maps(seeds) & maps(probe_seeds):
        raise ValueError("Missing development rows or overlapping probe and test maps")
    model, state = checkpoint(model_path, "cpu")
    shape = tuple(state["config"]["model"]["shape"])
    train = donor_states(model, shape, probe_seeds)
    probe = fit_probe([r[2] for r in train], [r[3] for r in train])
    prior = mean(r[3] for r in train)
    records = []
    for seed, donor, features, truth, recipient_truth in donor_states(model, shape, seeds):
        row = direct[seed]
        if (row["donor_seed"], row["donor_truth"], row["truth"]) != (donor, truth, recipient_truth):
            raise ValueError(f"Donor replay mismatch at {seed}")
        p = probe(features)
        records.append(dict(seed=seed, donor_seed=donor, donor_truth=truth, recipient_truth=recipient_truth,
                            donor_probability=p, conflicts_with_recipient=int(p > .5) != recipient_truth,
                            downstream_delta=brier(row["pa_swap"], recipient_truth) - brier(row["pa_neutral"], recipient_truth)))
    ps = np.array([r["donor_probability"] for r in records])
    ys = np.array([r["donor_truth"] for r in records])
    strata = {}
    for conflict in (False, True):
        deltas = [r["downstream_delta"] for r in records if r["conflicts_with_recipient"] == conflict]
        strata[str(conflict)] = {"n": len(deltas), "mean_delta": mean(deltas) if deltas else None}
    return {"scope": "exploratory development diagnostic", "checkpoint_sha256": run["checkpoint_sha256"],
            "probe_worlds": len(train), "dev_base": seeds[0], "auc": auc(ps, ys),
            "brier": float(np.mean((ps - ys)**2)), "constant_prior_brier": float(np.mean((prior - ys)**2)),
            "by_precontact_read_conflict": strata, "worlds": records}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    result = evaluate(args.checkpoint, args.run)
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(result, out, indent=1)
    print(result["auc"], result["brier"], flush=True)
