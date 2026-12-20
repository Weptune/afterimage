"""No fitting. Check physical replays, split boundaries, shortcuts and task separation."""
import argparse
import json
from pathlib import Path

import numpy as np

from .build_cascade import digest
from .build_suite import ALLOWED, ROOT, Observations, archive
from .score_suite import choose, evaluate, read_data
from .suite_tasks import ACTIONS, KNOWN, TASKS, utilities
from .suite_worlds import DT, STEPS, SUB, WORLDS, rollout


def independent_motion(bodies, scene, actions):
    """Fixed control with constant gravity and drag. Ignores all interactions and fields."""
    x = np.broadcast_to(bodies[:, :6], (len(actions), len(bodies), 6)).copy()
    dynamic = bodies[:, 8] > 0
    trajectory = []
    for t in range(STEPS):
        if t == scene[3]:
            x[:, int(scene[2]), 2:4] += actions
        for _ in range(SUB):
            x[..., :2] += x[..., 2:4]*DT
            x[..., 4] += x[..., 5]*DT
            x[..., 2:4] *= scene[1]**DT
            x[:, dynamic, 3] += scene[0]*DT
        trajectory.append(x.copy())
    return np.stack(trajectory, 1).astype(np.float32)


def known_physics(bodies, scene, actions):
    """Diagnostic only. Keep source-world physics, remove novel force laws/constraints."""
    source = scene.copy()
    source[6:] = 0
    return np.stack([rollout(bodies, source, cmd)[0] for cmd in actions])


def objective_audit(u, actions):
    best = u.max(-1)
    picks = choose(u, actions)
    result = {}
    for j, name in enumerate(TASKS):
        values, high = u[:, j], best[:, j]
        near = values >= high[..., None]-.05
        # Optimistically choose the better of the familiar policies in hindsight.
        reuse = np.maximum.reduce([np.take_along_axis(values, picks[:, i], -1)[..., 0]
                                   for i in range(len(KNOWN))])
        result[name] = dict(ceiling=float(high.mean()), random=float(values.mean()),
                            flat=int((np.ptp(values, axis=-1) < .05).sum()),
                            median_near_best=float(np.median(near.sum(-1))),
                            reuse_gap=float((high-reuse).mean()),
                            reuse_loses_005=int(((high-reuse) > .05).sum()))
    return result


def verify_data(root):
    manifest = json.loads((root/"manifest.json").read_text())
    for name, sha in manifest["source"].items():
        if digest(Path(__file__).with_name(name+".py")) != sha:
            raise ValueError(f"Source drift in {name}")
    seen, replays, rows = set(), 0, 0
    for split, count in manifest["counts"].items():
        if {d.name for d in (root/split).iterdir() if d.is_dir()} != set(ALLOWED[split]):
            raise ValueError(f"Wrong worlds in {split}")
        for world in ALLOWED[split]:
            folder = root/split/world
            obs, goals, tasks, utility, paths = read_data(folder)
            if len(obs) != count or not np.isfinite(paths).all():
                raise ValueError("Missing or invalid trajectories")
            p = obs.data
            np.testing.assert_allclose(utilities(paths, p["scene"], p["actions"], goals, tasks),
                                       utility, atol=1e-9)
            with np.load(archive(folder, "truth")) as f:
                events = f["contacts"]
            for i, (b, s) in enumerate(zip(p["bodies"], p["scene"])):
                if b.tobytes() in seen:
                    raise ValueError("Family reused across splits")
                seen.add(b.tobytes())
                fork = int(s[3])
                if fork:
                    pre = paths[i, :, :fork]
                    if np.any(pre != pre[:1]) or np.any(p["current"][i, ~p["visible"][i]]):
                        raise ValueError("Action affected prefix or hidden state visible")
            for i in sorted({0, count//2, count-1}):
                for a in (24, 4, 12, 0):
                    actual, bits = rollout(p["bodies"][i], p["scene"][i], p["actions"][i,a])
                    np.testing.assert_array_equal(paths[i,a], actual)
                    np.testing.assert_array_equal(events[i,a], bits)
                    replays += 1
            rows += utility.size//ACTIONS
    return dict(layouts=len(seen), branches=len(seen)*ACTIONS, decisions=rows,
                exact_replays=replays, files=len(manifest["files"]))


def run(root):
    checks = verify_data(root)
    print(checks, flush=True)
    stats = {}
    predictions = root/"controls"/"independent"
    predictions.mkdir(parents=True, exist_ok=True)
    source_predictions = root/"controls"/"known_physics"
    source_predictions.mkdir(parents=True, exist_ok=True)
    for world in WORLDS:
        folder = root/"probe"/world
        obs, goals, tasks, u, paths = read_data(folder)
        data = obs.data
        with np.load(archive(folder, "truth")) as f:
            contacts = f["contacts"]
        guessed = np.stack([independent_motion(b, s, a) for b, s, a in
                            zip(data["bodies"], data["scene"], data["actions"])])
        obs.save(predictions/(world+".npz"), guessed[None], [0])
        known = np.stack([known_physics(b, s, a) for b, s, a in
                          zip(data["bodies"], data["scene"], data["actions"])])
        obs.save(source_predictions/(world+".npz"), known[None], [0])
        picked = objective_audit(u, data["actions"])
        stats[world] = dict(tasks=picked,
            decisions_per_task=len(obs)*2,
            blind_goal_loss=float(u.max(-1).mean()-u.mean(1).max(-1).mean()),
            contact_fraction=float((contacts != 0).any(-1).mean()),
            distinct_contact_sets=int(len(np.unique(np.bitwise_or.reduce(contacts, axis=-1)))),
            rotation_radians=float(np.abs(paths[:, :, -1, 0, 4]-data["bodies"][:, None, 0, 4]).mean()))
        print(world, "familiar action gaps", [round(x["reuse_gap"], 3) for x in picked.values()],
              "flat", [x["flat"] for x in picked.values()], flush=True)
    baseline = evaluate(root, "probe", predictions)
    print(baseline["cells"])
    physics = evaluate(root, "probe", source_predictions)
    print("Source laws", physics["cells"])
    output = dict(checks=checks, worlds=stats, independent=baseline, known_physics=physics)
    (root/"audit.json").write_text(json.dumps(output, indent=2)+"\n")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    run(parser.parse_args().root)
