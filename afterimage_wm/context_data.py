"""Fresh paired launches for training on source worlds only."""
from pathlib import Path
import json

import numpy as np

from .build_cascade import digest
from .suite_worlds import SOURCE, sample, rollout

OUT = Path("runs/context-v1")
SEED = 18122701
SIZES = {"train": 256, "dev": 32}


def row(rng, world):
    if world not in SOURCE:
        raise ValueError("Source worlds only")
    b, s, a, _ = sample(rng, world)
    demo = b.copy()
    # x separation already prevents overlap in the four multi-body worlds.
    # Bank and flight keep at least 5 cm of clearance from the rails.
    demo[0, 1] += rng.choice([-1., 1.])*rng.uniform(.045, .085)
    lo, hi = a.min(0), a.max(0)
    triangle = np.array([[0., .81], [.84, -.63], [-.84, -.63]])
    triangle[:, 1] *= rng.choice([-1., 1.])
    commands = (hi+lo)/2 + rng.permutation(triangle)*(hi-lo)/2
    if s[6:].any() or b[4:, 6].any() or np.min(np.linalg.norm(a[:, None]-commands, axis=-1)) < 1e-6:
        raise ValueError("Invalid source pair")
    paths = np.stack([rollout(b, s, action)[0][:, :4] for action in a])
    clips = np.stack([rollout(demo, s, c)[0][:, 0, :2] for c in commands])
    return dict(bodies=b[:4], scene=s, actions=a, demo_bodies=demo[:4],
                demo_actions=commands, observed=clips, paths=paths)


def build(out=OUT):
    out.mkdir(exist_ok=True, parents=True)
    manifest = dict(seed=SEED, sizes=SIZES, files={}, sources={
        name: digest(Path(__file__).with_name(name+".py")) for name in ("context_data", "suite_worlds")})
    seen = set()
    for split, count in SIZES.items():
        for i, w in enumerate(SOURCE):
            path = out/f"{split}_{w}.npz"
            if path.exists():
                raise FileExistsError(path)
            rng = np.random.default_rng([SEED, list(SIZES).index(split), i])
            rows = [row(rng, w) for _ in range(count)]
            data = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
            for b in np.concatenate([data["bodies"], data["demo_bodies"]]):
                if b.tobytes() in seen:
                    raise ValueError("Duplicate start")
                seen.add(b.tobytes())
            np.savez_compressed(path, **data)
            manifest["files"][path.name] = digest(path)
            print(split, w, count, flush=True)
    (out/"source.json").write_text(json.dumps(manifest, indent=2)+"\n")


if __name__ == "__main__":
    build()
