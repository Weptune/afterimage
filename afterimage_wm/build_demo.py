"""Short demonstrations from a separate reset, paired with untouched test queries."""
import argparse
import json
from pathlib import Path

import numpy as np

from .build_cascade import digest
from .build_suite import ROOT, Observations
from .suite_tasks import queries
from .suite_worlds import HELD, DT, SUB, STEPS, sample, rollout

OUT = Path("runs/demo-memory-v1")
CHECKPOINTS = Path("runs/transfer-paired-v1")
SEED = 18122682
N = 256


def support_start(rng, world, bodies, scene):
    """Keep the apparatus unchanged. Move only the launch point, without observations."""
    b = bodies.copy()
    if world == "pegs":
        b[0, 1] += rng.choice([-1., 1.])*rng.uniform(.045, .085)
    elif world == "swing":
        angle = rng.choice([-1., 1.])*rng.uniform(.14, .32)
        x, y = b[0, :2]-scene[6:8]
        c, s = np.cos(angle), np.sin(angle)
        b[0, :2] = scene[6:8]+[c*x-s*y, s*x+c*y]
    else:
        angle = rng.uniform(-np.pi, np.pi)
        b[0, :2] += rng.uniform(.055, .13)*np.array([np.cos(angle), np.sin(angle)])
    return b


def alternate(world, start, b, s):
    """Only used to render the mismatched observation. Both starts remain legal."""
    other, scene = b.copy(), s.copy()
    if world == "field":
        scene[12] *= -1
    elif world == "tether":
        scene[9] = 33. if s[9] < 22.5 else 12.
        scene[6] = .18 if s[6] < 0 else -.18
    elif world == "pegs":
        # Reflect the internal pegs about the centerline between both rails.
        other[3:, 1] = b[1, 1]+b[2, 1]-b[3:, 1]
    elif world == "swing":
        # Choose a second pivot on the perpendicular bisector of the two starts.
        mid = (start+b[0, :2])/2
        axis = s[6:8]-mid
        scene[8] = .39 if s[8] > .50 else .61
        scene[6:8] = mid + axis/np.linalg.norm(axis)*np.sqrt(
            scene[8]**2-np.sum((start-mid)**2))
    else:
        raise ValueError(world)
    return other, scene


def make(rng, world):
    bodies, scene, actions, refs = sample(rng, world)
    demo = support_start(rng, world, bodies, scene)
    lo, hi = actions.min(0), actions.max(0)
    triangle = np.array([[0., .81], [.84, -.63], [-.84, -.63]])
    triangle[:, 1] *= rng.choice([-1., 1.])
    commands = (hi+lo)/2 + rng.permutation(triangle)*(hi-lo)/2
    other, altered = alternate(world, bodies[0, :2], demo, scene)
    if np.linalg.norm(bodies[0, :2]-demo[0, :2]) < .04:
        raise ValueError("Insufficient separation")
    if np.min(np.linalg.norm(actions[:, None]-commands, axis=-1)) < 1e-6:
        raise ValueError("Repeated query action")

    def trajectories(b, s, menu):
        return np.stack([rollout(b, s, a)[0] for a in menu])

    observed = trajectories(demo, scene, commands)[:, :, 0, :2]
    mismatch = trajectories(other, altered, commands)[:, :, 0, :2]
    goals = queries(trajectories(bodies, scene, refs), scene, rng)
    target = trajectories(bodies, scene, actions)[:, :, 0, :2]
    masked = scene.copy()
    masked[6:] = 0.  # hide anchor, stiffness, pin and angular rate
    assert not scene[3:6].any() and not scene[2]
    public = dict(bodies=bodies, scene=masked, actions=actions, demo_bodies=demo,
                  demo_actions=commands)
    # Only tracked XY is needed because all four held-out worlds have no marker offset.
    return public, dict(observed=observed, mismatch=mismatch), dict(
        goals=goals, target=target, scene=scene, wrong_scene=altered, wrong_bodies=other)


def archive(root, world, section):
    file = root/world/(section+".npz")
    meta = json.loads((root/"manifest.json").read_text())
    if digest(file) != meta["files"][world+"/"+file.name]:
        raise ValueError("Data changed")
    with np.load(file) as f:
        return dict(f)


def build(out, n=N, seed=SEED):
    out.mkdir(exist_ok=True, parents=True)
    if any(out.iterdir()):
        raise FileExistsError("Use an empty output directory")
    weights = json.loads((CHECKPOINTS/"locked.json").read_text())
    manifest = dict(seed=seed, count=n, dt=DT*SUB, frames=STEPS, files={},
                    checkpoint_lock=digest(CHECKPOINTS/"locked.json"),
                    checkpoints={k:[row["sha256"] for row in rows] for k, rows in weights["results"].items()},
                    primary="three matching clips minus zero clips, macro utility over 4 worlds and 5 tasks",
                    controls=["one", "mismatch", "demonstrations_only", "independent_motion"],
                    source={name:digest(Path(__file__).with_name(name+".py")) for name in
                            ("demo_memory", "build_demo", "suite_worlds", "suite_tasks", "transfer_models")})
    seen = set()
    for root, split in [(ROOT,"probe"), (CHECKPOINTS/"evaluation","test")]:
        for world in HELD:
            seen.update(b.tobytes() for b in Observations(root/split/world).data["bodies"])
    for i, world in enumerate(HELD):
        folder = out/world
        folder.mkdir()
        rng = np.random.default_rng([seed, i])
        rows = [make(rng, world) for _ in range(n)]
        for index, section in enumerate(("inputs", "clips", "truth")):
            table = {key:np.stack([r[index][key] for r in rows]) for key in rows[0][index]}
            if section == "inputs":
                for field in ("bodies", "demo_bodies"):
                    for b in table[field]:
                        if b.tobytes() in seen:
                            raise ValueError("Repeated start")
                        seen.add(b.tobytes())
            path = folder/(section+".npz")
            np.savez_compressed(path, **table)
            manifest["files"][world+"/"+path.name] = digest(path)
        print(world, n, "independent queries", flush=True)
    (out/"manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    build(args.out)
