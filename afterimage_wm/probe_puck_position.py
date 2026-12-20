"""Low-data position readouts on frozen traces. Group all fits and folds by layout."""
import argparse
import json
from pathlib import Path

import numpy as np

from .fit_puck_position import dataset, score, SPLITS, FRESH_SEED
from .puck_position import OUT as POSITION
from .score_gate_b15 import TRIPLETS, AIM, choose, bootstrap, digest, write_json
from .trace_puck_position import BASES, OUT

LAMBDAS = (.0001, .003, .1, 1., 10., 100.)
N = 64*4


def gram(x):
    x = x.reshape(len(x), -1).astype(np.float64)
    # The fixed translation cancels exactly in all centered kernels.
    x -= x[0].copy()
    return x @ x.T


def centered(k, train):
    avg = k[:, train].mean(1)
    c = k - avg[:, None] - avg[None, :] + avg[train].mean()
    return c / max(c.diagonal()[train].mean(), 1e-16)


def kernels(matrices, train):
    for name, raw in matrices.items():
        k = centered(raw, train)
        yield name, k
        d = k.diagonal()
        distances = (d[:, None]+d[None, :]-2*k).clip(min=0)
        yield name+"_rbf", np.exp(-.5*distances)


def solve(k, train, test, targets, controls, reg):
    """Kernel ridge with unpenalized intercept and optional linear side information."""
    x = controls[train]
    x0 = controls[test]
    y = targets[train]
    # QR/SVD basis keeps intercept and commands unregularized even for rank-deficient controls.
    pinv = np.linalg.pinv(x, rcond=1e-10)
    p = np.eye(len(train)) - x @ pinv
    a = k[np.ix_(train, train)]
    b = k[np.ix_(test, train)]
    ev, v = np.linalg.eigh(p @ a @ p)
    w = (b - x0 @ pinv @ a) @ p @ v
    yy = v.T @ p @ y
    base = x0 @ pinv @ y
    return np.stack([base + (w / (ev.clip(0) + r)) @ yy for r in reg])


def probe(matrices, y, side):
    """Select kernel and regularization by four out-of-fold training-layout predictions."""
    errors = {}
    for f in range(4):
        ix = np.arange(N)
        held = ix//4 % 4 == f
        tr, va = ix[~held], ix[held]
        for key, k in kernels({s:v[:N,:N] for s,v in matrices.items()}, tr):
            pred = solve(k, tr, va, y, side, LAMBDAS)
            errors.setdefault(key, []).append(abs(pred[..., 1] - y[va, 1]).mean(1))
    cv, key, reg = min((float(v), s, r) for s, folds in errors.items()
                       for v, r in zip(np.mean(folds, axis=0), LAMBDAS))
    tr = np.arange(N)
    k = next(k for s,k in kernels(matrices, tr) if s == key)
    estimates = solve(k, tr, np.arange(len(side)), y, side, (reg,))[0]
    return estimates.reshape(-1, 4, 4), dict(kernel=key, ridge=reg, cv_y=cv)


def registered(x, home):
    """Sample 3x3 neighboring tokens around a *nominal* table location.
    Only the static camera and the known home command locate this crop.
    """
    # Inverse of the fixed camera projection in score_gate_b15, at nominal start.
    u = home[:, 0] + .135
    v = home[:, 1] + .14
    depth = (1.12-.046)*.992 + v*.126
    f = 98/np.tan(np.deg2rad(22))
    col = 6.5 + f*u/depth/14
    row = 6.5 - f*(.992*v-.126*(1.12-.046))/depth/14
    a, b = np.mgrid[-1:2,-1:2].reshape(2,-1)
    xx, yy = col[:, None]+b, row[:, None]+a
    ix, iy = xx.astype(int), yy.astype(int)
    assert min(ix.min(),iy.min())>=0 and max(ix.max(),iy.max())<13
    r, t = (xx-ix)[...,None], (yy-iy)[...,None]
    pick = lambda j,i: x[np.arange(len(x))[:,None], 14*(iy+j)+ix+i]
    return ((1-t)*((1-r)*pick(0,0)+r*pick(0,1)) +
            t*((1-r)*pick(1,0)+r*pick(1,1)))


def evaluate(xy, data):
    row = score(xy[..., 1], data, xy[..., :2])
    row["start_y_mae"] = float(abs(xy[..., 3] - data["starts"][..., 1]).mean())
    return row


def read_inputs(out):
    index = json.loads((out/"index.json").read_text())
    assert digest(Path(__file__).with_name("trace_puck_position.py")) == index["code"]
    fields, homes, paths, seen = {}, [], [], set()
    for name, base in BASES.items():
        spec = (64,FRESH_SEED) if name == "fresh" else SPLITS[base.name]
        data = dataset(base, spec, seen)
        fields[name] = data
        record = index["sets"][name]
        assert record["manifest"] == data["manifest"]
        for i in range(spec[0]):
            path = out/name/f"{i:03d}.npz"
            assert digest(path) == record["files"][path.name]
            paths.append(path)
            with np.load(base/f"frames_{i:03d}.npz") as f:
                homes.extend([f["home"]]*4)
                commands = (np.tile(f["first"][:, :2].astype(float),(2,1,1))-f["home"])*1000
                np.testing.assert_allclose(data["x"][i,:,2:], commands.reshape(4,4)[:,1:])
    return fields, paths, np.array(homes, dtype=float)


def stage_summary(x):
    z = x.reshape(-1, 4, np.prod(x.shape[1:])).astype(float)
    return {k:float(np.sqrt(np.mean((z[:,a]-z[:,b])**2)))
            for k,a,b in (("geometry_rms",[0,1],[2,3]),("push_rms",[0,2],[1,3]))}


def run(out):
    fields, paths, home = read_inputs(out)
    n = len(home)
    z = np.ones((n,1))
    cmd = np.concatenate([d["x"][...,2:] for d in fields.values()]).reshape(n,3)
    side = np.column_stack((z, home*1000, cmd))
    # Only train labels ever enter probe() or the linear fits.
    y = np.concatenate([fields["train"][k] for k in ("y","starts")],-1).reshape(N,4)
    result = dict(source=digest(out/"index.json"), code=digest(__file__), methods={}, stages={})
    def add(name, xy, settings):
        rec = dict(settings=settings)
        start = 0
        for split,d in fields.items():
            end = start+len(d["y"])
            rec[split] = evaluate(xy[start:end], d)
            start = end
        result["methods"][name] = rec
        f = rec["fresh"]
        print(f"{name:30} {f['y_mae']:6.2f} mm {f['exits']:3} exits "
              f"shift errors {f['geometry']['shift_mae']:5.1f} {f['push']['shift_mae']:5.1f}", flush=True)

    for name, inp in (("command",side), ("calibrated",np.column_stack((z,
                       np.concatenate([d["x"] for d in fields.values()]).reshape(n,5))))):
        xy = inp @ np.linalg.lstsq(inp[:N], y, rcond=None)[0]
        add(name, xy.reshape(-1,4,4), dict(kernel="linear"))
    combined = {}
    with np.load(paths[0]) as f:
        keys = f.files
    for key in keys:
        if key.endswith("slots_hidden"):
            # Bit-identical to slots_cut, verified during capture.
            continue
        def load(path):
            with np.load(path) as f:
                return f[key]
        x = np.concatenate([load(path) for path in paths])
        assert np.isfinite(x).all()
        result["stages"][key] = stage_summary(x)
        if key.endswith("_scores"):
            # Evaluate the original policy without fitting any mapping.
            idx = choose(x[...,0][:,TRIPLETS].mean(-1))
            offset = AIM[idx].reshape(-1,4)
            start = 0
            rec = {}
            for split, d in fields.items():
                end = start + len(d["y"])
                rec[split] = score(offset[start:end], d)
                start = end
            result[key+"_native"] = rec
        matrices = {"full":gram(x)}
        if x.shape[1]==196:
            matrices["registered"] = gram(registered(x,home))
        for mode in ("imagined","observed"):
            if key in (mode+"_grid_cut", mode+"_slots_cut"):
                combined.setdefault(mode, []).append(matrices["full"])
        for label, ctrl in (("", z), ("+push",side)):
            add(key+label, *probe(matrices, y, ctrl))
        del x
    for mode, mats in combined.items():
        assert len(mats)==2
        joint = sum(centered(k, np.arange(N)) for k in mats)
        for label, ctrl in (("",z),("+push",side)):
            add(mode+"_joint"+label, *probe({"joint":joint},y,ctrl))
    for split in ("train","dev"):
        assert result["methods"]["calibrated"][split]["exits"] == (655 if split=="train" else 158)
    write_json(out/"results.json",result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=OUT)
    run(p.parse_args().out)
