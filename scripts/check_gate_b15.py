"""NumPy-only verification of B1.5 inputs, saved predictions, decisions and outcomes."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(root):
    ds = json.loads((root / "dataset.json").read_text())
    summary = json.loads((root / "summary.json").read_text())
    for file, expected in ds["files"].items():
        assert sha(root/file) == expected, file
    n = len(ds["families"])
    assert n > 0 and n == summary["layouts"] and ds["split"] == "development"
    assert len({tuple(m["layout"]["arch_xy"]) for m in ds["families"]}) == n
    grid = np.arange(-125, 126, 5)
    np.testing.assert_array_equal(grid, ds["grid_mm"])
    for i, meta in enumerate(ds["families"]):
        with np.load(root/f"family_{i:03d}.npz") as f:
            assert set(f.files) == {"rgb","first","home","menu"}
            rgb, first, home, menu = f["rgb"], f["first"], f["home"], f["menu"]
        assert rgb.shape == (4,7,196,196,3) and first.shape == (2,6+meta["delay"],2)
        assert menu.shape == (51,7,2)
        assert (rgb[::2,0] == rgb[1::2,0]).all()
        assert (rgb[:,6] == rgb[0,6]).all() and not np.array_equal(rgb[0,0],rgb[2,0])
        assert meta["visible_delay_pixels"] == meta["delay_rgb_max_diff"] == 0
        assert meta["max_linear"] < .02 and meta["max_angular"] < .05
        assert meta["checked_frames"] == 4*(1+meta["delay"])
        assert np.all(first[:,2:] == home) and not np.array_equal(first[0], first[1])
        assert (menu[:,:,0] == menu[0,:,0]).all()
        assert np.max(np.abs((menu[:,:,1]-home[1])*1000 - grid[:,None])) < .001
    with np.load(root/"truth.npz") as f:
        truth = f["rows"]
    assert truth.shape == (n,4,51,4) and np.isfinite(truth).all()
    assert np.isin(truth[...,:2], [0,1]).all()
    exits = truth[...,1]
    counts = exits[...,0:-2:2]+exits[...,1::2]+exits[...,2::2]
    choices = {}
    with (root/"choices.csv").open(encoding="utf8") as fp:
        for row in csv.DictReader(fp):
            key = row["method"], int(row["family"]), 2*int(row["geometry"])+int(row["push"])
            assert key not in choices and int(row["offset_mm"]) % 10 == 0
            choices[key] = int(row["offset_mm"]) // 10 + 12
    hits = set()
    for path in sorted((root/"predictions").glob("*.npz")):
        meta = json.loads(path.with_suffix(".json").read_text())
        assert sha(path) == meta["sha256"] and sha(root/"dataset.json") == meta["dataset"]
        with np.load(path) as f:
            assert set(f.files) == {"observed","imagined"}
            for mode in f.files:
                pred = f[mode]
                assert np.isfinite(pred).all() and pred.shape == (n,4,51,len(meta["fields"]))
                assert ((pred[...,:2]>=0)&(pred[...,:2]<=1)).all()
                name = path.stem+"/"+mode
                hits.add(name)
                # Independently reconstruct the expected best action in each context.
                confidence = pred[...,0]
                totals = confidence[...,:-2:2]+confidence[...,1::2]+confidence[...,2::2]
                for i,j in np.ndindex(n,4):
                    k = max(range(25),key=lambda a:(totals[i,j,a],-abs(a-12),-a))
                    assert choices[name,i,j] == k, (name,i,j)
    assert hits == {m for m in summary["methods"] if "/" in m}
    assert len(choices) == len(summary["methods"])*n*4
    for method, stats in summary["methods"].items():
        scored, nominal = [], []
        for i,j in np.ndindex(n,4):
            k = choices[method,i,j]
            assert 0 <= k <= 24
            scored.append(counts[i,j,k]/3)
            nominal.append(exits[i,j,2*k+1])
        assert abs(np.mean(scored) - stats["success"]) < 1e-7
        assert abs(np.mean(nominal) - stats["nominal"]) < 1e-7
        assert abs(counts.max(-1).mean()/3 - np.mean(scored) - stats["regret"]) < 1e-7
    print(f"Verified {n} families, {len(hits)} prediction tables, {len(choices)} decisions and all method totals.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/gate-b15/dev"))
    check(parser.parse_args().root)
