"""Generate hidden-physics pairs. Reserve a separate post-checkpoint test draw."""
import argparse
import json
from pathlib import Path

import numpy as np

from .build_cascade import digest
from .hidden_physics import BANDS, REGIMES, coefficients, layout, simulate

OUT = Path("runs/hidden-physics-v1")
SEED = 18122801
SIZES = {"train": 256, "dev": 64, "probe": 128, "test": 256}
PUBLIC = ("bodies","scene","actions","demo_bodies","demo_actions")


def groups(split):
    if split not in SIZES:
        raise ValueError(split)
    for regime, factors in REGIMES.items():
        if split in ("train","dev") and regime != "familiar":
            continue
        for factor in factors:
            yield regime, factor


def make(split, regime, factor, n, seed=SEED):
    if (regime,factor) not in groups(split):
        raise ValueError("Physics outside the allowed split")
    index = list(groups(split)).index((regime,factor))
    streams = np.random.SeedSequence([seed,list(SIZES).index(split),index]).spawn(3)
    public, goals = layout(np.random.default_rng(streams[0]), n)
    params = coefficients(np.random.default_rng(streams[1]),regime,factor,n)
    # Shuffle twins independently of public content. Pair identity is private.
    order = np.random.default_rng(streams[2]).permutation(n*2)
    d = {k:x[order//2] for k,x in public.items()}
    p = params.reshape(-1,5)[order]
    obs = simulate(d["demo_bodies"],d["demo_actions"],p)
    xy = simulate(d["bodies"],d["actions"],p)
    return dict(inputs=d, clips=dict(observed=obs), goals=dict(goals=goals[order//2]),
                truth=dict(target=xy,params=p,twin=np.argsort(order)[order^1]))


def read(root, group, section):
    file = root/group/(section+".npz")
    record = json.loads((root/"manifest.json").read_text())
    if digest(file) != record["files"][group+"/"+file.name]:
        raise ValueError("Archive changed")
    with np.load(file) as f:
        return dict(f)


def observations(root, group):
    """Only arrays for prediction. Do not forward the group name to a model."""
    d = read(root,group,"inputs")
    if set(d) != set(PUBLIC):
        raise ValueError("Unexpected public fields")
    return d, read(root,group,"clips")["observed"]


def build(out=OUT, splits=("train","dev","probe"), lock=None):
    if "test" in splits and (splits != ("test",) or lock is None):
        raise ValueError("Use a separate test directory with the final checkpoint lock")
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(out)
    meta = dict(seed=SEED, pairs={}, files={}, bands=BANDS, numpy=np.__version__,
                checkpoint_lock=digest(lock) if lock else None,
                source={k:digest(Path(__file__).with_name(k+".py")) for k in
                        ("hidden_physics","build_hidden","score_hidden","suite_tasks","score_demo")},
                primary="macro realized utility minus optimal common-action ceiling, "
                        "separate extreme, composition and new_law scores",
                controls=["matched", "swapped twins", "identical predictions", "replay", "source ID"])
    for split in splits:
        for regime, factor in groups(split):
            key = f"{split}/{regime}/{factor}"
            folder = out/key
            folder.mkdir(parents=True)
            n = SIZES[split]
            arrays = make(split,regime,factor,n)
            meta["pairs"][key] = n
            for name, values in arrays.items():
                file = folder/(name+".npz")
                np.savez_compressed(file, **values)
                meta["files"][key+"/"+file.name] = digest(file)
            print(key, n, "pairs", flush=True)
    (out/"manifest.json").write_text(json.dumps(meta,indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=OUT)
    parser.add_argument("--test-lock",type=Path)
    args = parser.parse_args()
    if args.test_lock:
        build(args.out, ("test",), args.test_lock)
    else:
        build(args.out)
