"""Evaluate frozen forecast archives. Every task uses the very same physical forecast."""
import argparse
import json
from pathlib import Path

import numpy as np

from .build_suite import ALLOWED, ROOT, Observations, archive
from .suite_tasks import ACTIONS, KNOWN, TASKS, marker, utilities
from .suite_worlds import SLOTS, SOURCE, STEPS


def choose(values, actions):
    """Per-layout tie breaking by smallest impulse, then X and Y."""
    order = np.lexsort((actions[..., 1], actions[..., 0], (actions**2).sum(-1)))
    order = np.broadcast_to(order[:, None, None, :], values.shape)
    idx = np.take_along_axis(values, order, -1).argmax(-1, keepdims=True)
    return np.take_along_axis(order, idx, -1)


def realized(u, estimated, actions):
    return np.take_along_axis(np.broadcast_to(u, estimated.shape),
                              choose(estimated, actions), -1)[..., 0]


def cell_name(world, task):
    return ("seen_world" if world in SOURCE else "new_world") + (
        "/seen_goal" if task in KNOWN else "/new_goal")


def read_data(folder):
    obs = Observations(folder)
    with np.load(archive(folder, "goals")) as g, np.load(archive(folder, "truth")) as t:
        tasks = tuple(g["tasks"].tolist())
        expected = KNOWN if folder.parent.name in ("dev", "train") else TASKS
        if tasks != expected:
            raise ValueError("Wrong objectives in split")
        return obs, g["goals"], tasks, t["utility"], t["paths"]


def load_prediction(file, obs, expected):
    with np.load(file) as f:
        if f["inputs"].item() != obs.fingerprint:
            raise ValueError(f"Different observations in {file}")
        seeds, paths = f["seeds"].tolist(), f["paths"]
    if (not seeds or len(seeds) != len(set(seeds)) or (expected is not None and seeds != expected)
            or paths.shape != (len(seeds), len(obs), ACTIONS, STEPS, SLOTS, 6)
            or not np.isfinite(paths).all()):
        raise ValueError(f"Incompatible forecast or seed order in {file}")
    return paths, seeds


def metrics(u, estimated, actions):
    """Inputs [seed, layout, task, query, action]. Report one row per task."""
    scores = realized(u, estimated, actions)
    best = u.max(-1)
    rows = {}
    for i in range(u.shape[1]):
        gap = best[:, i].mean()-u[:, i].mean()
        value = scores[:, :, i].mean()
        regret = best[:, i].mean()-value
        rows[i] = dict(utility=float(value), best=float(best[:, i].mean()),
                       random=float(u[:, i].mean()), regret=float(regret),
                       normalized_regret=float(regret/gap) if gap > 1e-8 else None,
                       utility_mse=float(((estimated[:, :, i]-u[:, i])**2).mean()),
                       by_seed=scores[:, :, i].mean((1, 2)).tolist())
    return rows, scores


def aggregate(rows):
    cells = {}
    for world, tasks in rows.items():
        for task, row in tasks.items():
            cells.setdefault(cell_name(world, task), []).append(row)
    return {key: {m: float(np.mean([r[m] for r in group])) if all(r[m] is not None for r in group)
                  else None for m in ("utility", "best", "random", "regret", "normalized_regret")}
            for key, group in cells.items()}


def paired(deltas, tasks, draws=10000):
    """Each row is [seed, layout, task, query]. Resample whole layouts per world.
    Share resamples across objectives on the same layout. Worlds are fixed strata.
    """
    rng = np.random.default_rng(18122662)
    samples, seeds = {}, {}
    for world, diff in deltas.items():
        idx = rng.integers(len(diff[0]), size=(draws, len(diff[0])))
        for i, task in enumerate(tasks):
            key = cell_name(world, task)
            values = diff[:, :, i].mean(-1)
            samples.setdefault(key, []).append(values.mean(0)[idx].mean(-1))
            seeds.setdefault(key, []).append(values.mean(1))
    result = {}
    for key in samples:
        by_seed = np.mean(seeds[key], 0)
        result[key] = dict(gain=float(by_seed.mean()), by_seed=by_seed.tolist(),
                           ci95=np.quantile(np.mean(samples[key], 0), [.025, .975]).tolist())
    return result


def evaluate(root, split, forecasts, baseline=None):
    if split not in ("dev", "probe", "test"):
        raise ValueError(split)
    rows, motion, delta, seeds = {}, {}, {}, None
    for world in ALLOWED[split]:
        obs, goals, tasks, u, truth = read_data(root/split/world)
        a, s = obs.data["actions"], obs.data["scene"]
        for index, files in enumerate((forecasts, baseline)):
            if files is None:
                continue
            paths, seeds = load_prediction(files/(world+".npz"), obs, seeds)
            estimates = np.stack([utilities(p, s, a, goals, tasks) for p in paths])
            if not np.isfinite(estimates).all():
                raise ValueError("Nonfinite utilities")
            detail, chosen = metrics(u, estimates, a)
            if index == 0:
                rows[world] = {task:detail[i] for i, task in enumerate(tasks)}
                errors = np.stack([np.linalg.norm(marker(paths[:, i], scene)-marker(truth[i], scene),
                                                  axis=-1) for i, scene in enumerate(s)])
                motion[world] = dict(mean_m=float(errors.mean()), final_m=float(errors[..., -1].mean()))
                delta[world] = chosen
            else:
                delta[world] = delta[world]-chosen
    out = dict(split=split, seeds=seeds, cells=aggregate(rows), worlds=rows, marker_error=motion)
    if baseline is not None:
        out["candidate_minus_baseline"] = paired(delta, tasks)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("forecasts", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--split", choices=("dev", "probe", "test"), default="probe")
    args = parser.parse_args()
    print(json.dumps(evaluate(args.root, args.split, args.forecasts, args.baseline), indent=2))
