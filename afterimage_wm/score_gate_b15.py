"""Score B1.5 decisions from archived predictions. No model loading or fitting."""
from __future__ import annotations

import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np

from .build_gate_b15 import DEFAULT_ROOT, GRID_MM, NOMINAL, TRIPLETS, digest, write_json

AIM = GRID_MM[NOMINAL]
# Common deterministic tie-break: smallest distance from center, then lower offset.
ORDER = np.lexsort((AIM, abs(AIM)))
PAIRS = {"geometry": ((0, 2), (1, 3)), "push": ((0, 1), (2, 3))}


def choose(utility):
    return ORDER[np.argmax(utility[..., ORDER], axis=-1)]


def gather(u, idx):
    return np.take_along_axis(u, idx[..., None], axis=-1)[..., 0]


def bootstrap(values):
    """Resample whole layouts, including all four combinations and every shot."""
    means = np.asarray(values).reshape(len(values), -1).mean(axis=1)
    idx = np.random.default_rng(151218).integers(len(means), size=(10000, len(means)))
    return np.quantile(means[idx].mean(axis=1), [.025, .975]).round(5).tolist()


def aim_from_rgb(frame, home, first):
    """Simple camera-calibrated collision-normal extrapolation. No scene state or fitted data."""
    red, green, blue = frame.transpose(2, 0, 1)
    # Use the central playing strip. The off-table yellow marker can be orange
    # under warm lighting, and highlights on the puck can exceed G=190.
    strip = np.abs(np.arange(196)[:, None] - 97.5) < 34
    rows, cols = np.nonzero(strip & (red > 160) & (green < 230) & (blue < 90))
    if len(rows) < 8:
        raise ValueError("Puck not detectable from initial image")
    # Fixed B1 camera and cylinder geometry. Intersect centroid ray with puck top plane.
    focal = 98 / np.tan(np.deg2rad(22))
    u, v = (cols.mean() - 97.5)/focal, (97.5 - rows.mean())/focal
    depth = (1.12 - .046) / (.992 - .126*v)
    x, y = depth*u, -.14 + depth*(.126 + .992*v)
    # Approximate the first strike as horizontal through its lateral waypoint.
    dy = np.clip(y - first[0, 1], -.050, .050)
    slope = dy / np.sqrt(.051**2 - dy**2)
    # Home is 33 cm left of the bridge center in this apparatus.
    return 1000 * (y - home[1] + slope*(home[0] + .33 - x))


def baselines(root, n):
    tracker, lane = [], []
    for i in range(n):
        with np.load(root / f"family_{i:03d}.npz") as f:
            a, home, rgb = f["first"], f["home"], f["rgb"]
        lane.append([70 * np.sign(home[1] - c[0, 1]) for c in np.tile(a, (2, 1, 1))])
        tracker.append([aim_from_rgb(fr[0], home, a[j % 2]) for j, fr in enumerate(rgb)])
    targets = {"center": 0, "fixed_upper": 70, "fixed_lower": -70,
               "lane_rule": lane, "rgb_geometry": tracker}
    return {k: choose(-abs(AIM - np.broadcast_to(v, (n, 4))[..., None])) for k, v in targets.items()}


def compare_pairs(u, contact, exits):
    results = {}
    for name, pairs in PAIRS.items():
        left, right = (np.array(i) for i in zip(*pairs))
        a, b = u[:, left], u[:, right]
        optimal_a = a == a.max(-1, keepdims=True)
        optimal_b = b == b.max(-1, keepdims=True)
        solvable = (a.max(-1) > 0) & (b.max(-1) > 0)
        disjoint = ~(optimal_a & optimal_b).any(-1) & solvable
        replay = np.stack([gather(b, choose(a)), gather(a, choose(b))], -1)
        ca, cb = contact[:, left], contact[:, right]
        results[name] = {
            "pairs": int(solvable.size), "both_solvable": int(solvable.sum()),
            # An oracle choosing one common offset per pair with no access to
            # the varied factor cannot do better than this even in hindsight.
            "common_choice_ceiling": float(((a+b)/2).max(axis=-1).mean()),
            "different_exit_sets": int((exits[:, left] != exits[:, right]).any(-1).sum()),
            "disjoint_best_sets": int(disjoint.sum()),
            "disjoint_pair_indices": np.argwhere(disjoint).tolist(),
            "zero_utility_replays": int((replay == 0).sum()), "replays": int(replay.size),
            "both_hit": int((ca & cb).sum()), "both_miss": int((~ca & ~cb).sum()),
            "only_one_hit": int((ca != cb).sum())}
    return results


def score(root):
    manifest = json.loads((root/"dataset.json").read_text())
    for filename, sha in manifest["files"].items():
        if digest(root/filename) != sha:
            raise ValueError(filename)
    with np.load(root/"truth.npz") as f:
        rows = f["rows"]
    n = len(rows)
    if rows.shape != (len(manifest["families"]), 4, len(GRID_MM), 4):
        raise ValueError("Invalid truth shape")
    hit, exited = rows[..., 0].astype(bool), rows[..., 1].astype(bool)
    utility = exited[..., TRIPLETS].mean(-1)
    nominal = exited[..., NOMINAL]
    best = utility.max(-1)
    solvable = best > 0
    pairs = compare_pairs(utility, hit[..., NOMINAL], nominal)
    top_two = max((float(np.maximum(utility[..., i], utility[..., j]).mean()), int(AIM[i]), int(AIM[j]))
                  for i, j in itertools.combinations(range(len(AIM)), 2))
    report = dict(layouts=n, contexts=4*n, physical_outcomes=int(hit.size),
                  unsolvable=int((~solvable).sum()), perfect_available=int((best==1).sum()),
                  contacts=int(hit.sum()), exits=int(exited.sum()), hit_no_exit=int((hit & ~exited).sum()),
                  no_contact_exit=int((~hit & exited).sum()), paired=pairs,
                  lane_oracle=float(utility[..., [5,19]].max(-1).mean()), best_fixed_pair_oracle=top_two,
                  methods={}, contrasts={})
    all_rows, results = [], {}

    def record(name, idx, pred=None):
        chosen = gather(utility, idx)
        results[name] = chosen
        score = dict(success=float(chosen.mean()), ci95=bootstrap(chosen),
                     regret=float((best-chosen).mean()), nominal=float(gather(nominal, idx).mean()),
                     solvable_success=float(chosen[solvable].mean()) if solvable.any() else None,
                     optimal=int((chosen==best).sum()),
                     by_delay={str(d):float(chosen[[f["delay"]==d for f in manifest["families"]]].mean())
                               for d in sorted({f["delay"] for f in manifest["families"]})})
        for axis, comparisons in PAIRS.items():
            swapped = idx[:, [2,3,0,1] if axis=="geometry" else [1,0,3,2]]
            mask = np.zeros_like(solvable)
            for k, j in pairs[axis]["disjoint_pair_indices"]:
                mask[k, list(comparisons[j])] = True
            score[axis] = dict(replay_other_selection=float(gather(utility, swapped).mean()),
                               changed_choice_pairs=int(np.sum(idx!=swapped)//2),
                               challenge_success=float(chosen[mask].mean()) if mask.any() else None)
        if pred is not None:
            p = pred[..., NOMINAL, :]
            forecast = pred[..., TRIPLETS, 0].mean(-1)
            score.update(mean_selected_exit_score=float(gather(forecast, idx).mean()),
                         mean_abs_geometry_score_change=float(abs(forecast[:, :2]-forecast[:, 2:]).mean()),
                         tied_maxima=int(((forecast == forecast.max(-1, keepdims=True)).sum(-1)>1).sum()),
                         exit_acc=float(((p[...,0]>=.5)==nominal).mean()),
                         contact_acc=float(((p[...,1]>=.5)==hit[...,NOMINAL]).mean()),
                         exit_brier=float(((p[...,0]-nominal)**2).mean()),
                         xy_mae_m=float(np.abs(p[...,2:4]-rows[...,NOMINAL,2:4])[nominal].mean())
                         if nominal.any() else None)
            if pred.shape[-1] == 6:
                probe_idx = choose(pred[..., TRIPLETS, 4].mean(-1))
                score["probe_choice_success"] = float(gather(utility, probe_idx).mean())
        report["methods"][name] = score
        for i, j in np.ndindex(idx.shape):
            all_rows.append([i, j//2, j%2, name, int(AIM[idx[i,j]]), int(nominal[i,j,idx[i,j]]),
                             round(float(chosen[i,j]), 5), round(float(best[i,j]-chosen[i,j]), 5)])

    record("oracle", choose(utility))
    for name, idx in baselines(root, n).items():
        record(name, idx)
    for path in sorted((root/"predictions").glob("*.npz")):
        meta = json.loads(path.with_suffix(".json").read_text())
        if meta["sha256"] != digest(path) or meta["dataset"] != digest(root/"dataset.json"):
            raise ValueError(path)
        with np.load(path) as f:
            for mode in f.files:
                pred = f[mode]
                if pred.shape[:3] != hit.shape or not np.isfinite(pred).all():
                    raise ValueError(path)
                record(path.stem+"/"+mode, choose(pred[..., TRIPLETS, 0].mean(-1)), pred)
    for mode in ("imagined","observed"):
        key = "persistent_mem/"+mode
        if key in results:
            for other in ("rgb_geometry","lane_rule","dense_mem/"+mode,"persistent_mem_erased/"+mode):
                if other in results:
                    diff = results[key]-results[other]
                    report["contrasts"][key+" minus "+other] = [float(diff.mean()), bootstrap(diff)]
    write_json(root/"summary.json", report)
    with (root/"choices.csv").open("w", newline="", encoding="utf8") as fp:
        w = csv.writer(fp)
        w.writerow(["family","geometry","push","method","offset_mm","nominal_exit","utility","regret"])
        w.writerows(all_rows)
    with (root/"intervals.csv").open("w", newline="", encoding="utf8") as fp:
        w = csv.writer(fp)
        w.writerow(["family","geometry","push","delay","nominal_exit_mm","optimal_mm"])
        for i,j in np.ndindex(best.shape):
            w.writerow([i,j//2,j%2,manifest["families"][i]["delay"],
                        " ".join(map(str,AIM[nominal[i,j]])),
                        " ".join(map(str,AIM[utility[i,j]==best[i,j]])) if solvable[i,j] else ""])
    print("method                              robust   nominal  regret")
    for name, s in report["methods"].items():
        print(f"{name:36s} {s['success']:6.1%}   {s['nominal']:6.1%}   {s['regret']:6.1%}")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    score(parser.parse_args().root)
