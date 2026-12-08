"""Measure map-specific wall information under identical blind actions on development pairs."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from afterimage.contamination import Agent, Evaluator, Observation, SPLITS, action_plan, fit_probe
from afterimage.environment import build_map, fingerprint
from afterimage.training import checkpoint
from scripts.check_blind_readout import donor_states
from scripts.study_lock import digest


BASE = 1_600_000
PAIRS = 100


def forecast(model, shape, seed, actions, probe):
    world = Evaluator(seed, shape)
    agent = Agent(model)
    agent.see(Observation(world.world.observe(), 0))
    for action in actions:
        agent.imagine(action)
        world.world.advance(action)
    return {"seed": seed, "map": world.fingerprint, "truth": world.wall_ahead(),
            "p": probe(agent.features())}


def summarize_pairs(rows):
    correct = []
    gain = []
    for row in rows:
        a, b = row["a"], row["b"]
        # Mean Brier score of exchanged forecasts minus score with the correct pairing.
        difference = (a["p"] - b["p"]) * (a["truth"] - b["truth"])
        gain.append(difference)
        if a["truth"] != b["truth"]:
            correct.append(float(np.sign(difference) + 1) / 2)
    def interval(values):
        if not values:
            return {"mean": None, "ci95": None}
        values = np.asarray(values)
        draws = np.random.default_rng(1729).choice(values, (10000, len(values)), replace=True)
        return {"mean": float(values.mean()), "ci95": np.quantile(draws.mean(1), [.025, .975]).tolist()}
    return {"discordant": len(correct), "fraction_correct": interval(correct),
            "paired_brier_gain": interval(gain)}


def evaluate(path):
    model, state = checkpoint(path, "cpu")
    shape = tuple(state["config"]["model"]["shape"])
    probe_seeds = list(range(SPLITS["probe_train"], SPLITS["probe_train"] + 150))
    used = {fingerprint(build_map(s)[0]) for s in probe_seeds}
    training = donor_states(model, shape, probe_seeds)
    probe = fit_probe([r[2] for r in training], [r[3] for r in training])
    rows = []
    for i in range(PAIRS):
        a_seed = BASE + 2 * i
        _, actions = action_plan(np.random.default_rng(a_seed), 12)
        a, b = [forecast(model, shape, s, actions, probe) for s in (a_seed, a_seed + 1)]
        if a["map"] == b["map"] or {a["map"], b["map"]} & used:
            raise ValueError("Repeated map fingerprint in probe or development pairs")
        used.update([a["map"], b["map"]])
        rows.append({"actions": actions, "a": a, "b": b})
    return {"scope": "exploratory development", "checkpoint_sha256": digest(path.read_bytes()),
            "probe_base": probe_seeds[0], "probe_worlds": len(training), "dev_base": BASE,
            "pairs": PAIRS, "summary": summarize_pairs(rows), "rows": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    result = evaluate(args.checkpoint)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=1)
    print(json.dumps(result["summary"]))
