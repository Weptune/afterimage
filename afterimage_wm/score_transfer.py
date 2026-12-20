"""Score paired blind trajectory archives using the locked transfer suite functions."""
import argparse
import json
from pathlib import Path

import numpy as np

from .audit_suite import independent_motion
from .build_cascade import digest
from .score_suite import aggregate, choose, load_prediction, metrics, paired, read_data
from .suite_tasks import TASKS, marker, utilities
from .suite_worlds import WORLDS
from .transfer_models import OUT, KINDS, SEEDS


def score(out):
    root = out/"evaluation"
    frozen = json.loads((out/"forecasts.json").read_text())
    if frozen["test"] != digest(root/"manifest.json") or frozen["lock"] != digest(out/"locked.json"):
        raise ValueError("Forecast commitment mismatch")
    methods = (*KINDS, "independent")
    stats = {k:{} for k in methods}
    motion = {k:{} for k in methods}
    delta, controls, table = {}, {}, {}
    for w in WORLDS:
        obs, goals, tasks, u, truth = read_data(root/"test"/w)
        s, a = obs.data["scene"], obs.data["actions"]
        table[w+"_truth"] = u
        rows = {}
        for k in methods:
            if k == "independent":
                paths = np.stack([independent_motion(b, sc, act) for b, sc, act in
                                  zip(obs.data["bodies"], s, a)])[None]
            else:
                name = f"{k}/{w}.npz"
                if digest(out/name) != frozen["files"][name]:
                    raise ValueError("Changed forecasts")
                paths, _ = load_prediction(out/name, obs, list(SEEDS))
            scores = np.stack([utilities(path, s, a, goals, tasks) for path in paths])
            detail, rows[k] = metrics(u, scores, a)
            stats[k][w] = {task:detail[i] for i, task in enumerate(tasks)}
            table[w+"_"+k] = choose(scores, a)[..., 0].astype(np.uint8)
            err = np.stack([np.linalg.norm(marker(paths[:, i], sc)-marker(truth[i], sc),
                                           axis=-1) for i, sc in enumerate(s)])
            motion[k][w] = dict(mean_m=float(err.mean()), final_m=float(err[..., -1].mean()),
                                by_seed=err.mean((0, 2, 3)).tolist())
            del paths
        delta[w] = rows["rollout"]-rows["direct"]
        controls[w] = rows["rollout"]-rows["independent"]
        print(w, "averaged over all objectives", {k:round(float(v.mean()),4) for k,v in rows.items()},
              "motion mm", [round(1000*motion[k][w]["mean_m"],1) for k in methods], flush=True)
    np.savez_compressed(out/"choices.npz", **table)
    result = dict(methods={k:dict(cells=aggregate(stats[k]), worlds=stats[k], marker_error=motion[k])
                          for k in methods}, rollout_minus_direct=paired(delta, TASKS),
                  rollout_minus_independent=paired(controls, TASKS),
                  per_world={w:paired({w:delta[w]}, TASKS) for w in WORLDS},
                  timing=frozen["timing"], seeds=SEEDS, choices_sha256=digest(out/"choices.npz"))
    for cell, pair in result["rollout_minus_direct"].items():
        print(cell, [round(result["methods"][k]["cells"][cell]["utility"],5) for k in methods],
              "gain", pair, flush=True)
    (out/"summary.json").write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    score(parser.parse_args().out)
