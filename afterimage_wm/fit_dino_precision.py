"""Fit diagnostic position readouts only. No gradient updates to any network."""
import argparse
import json
from pathlib import Path

import numpy as np

from .encode_dino_precision import (OUT, SOURCES, SHIFTS, LAYERS, project, unproject,
                                     digest, write_json)

RIDGES = (1e-6,1e-4,.003,.03,.3,3.)
BANDS = (0., .15, .5, 1.5)


def features(folder,name,j=0):
    meta = json.loads((folder/"index.json").read_text())
    assert meta["code"] == digest(Path(__file__).with_name("encode_dino_precision.py"))
    src = folder/f"{name}_{j}.npz"
    assert digest(src)==meta["files"][src.name]
    with np.load(src) as f:
        return dict(f)


def start_xy(name):
    # Only called for train and dev during model selection.
    if name not in ("train","dev"):
        raise ValueError(name)
    m = json.loads((SOURCES[name]/"manifest.json").read_text())
    return np.concatenate([(np.asarray(f["starts"])-f["layout"]["home_xy"])*1000
                           for f in m["families"]])


def normalize(x,mu,scale):
    return (x.reshape(len(x),-1).astype(float)-mu)/scale


def kernel(x,base,band):
    k = x @ base.T
    if not band:
        return k
    dist = (x*x).sum(1)[:,None]+(base*base).sum(1)[None,:]-2*k
    return np.exp(-band*dist.clip(min=0))


def xy_from_output(out,row,registered):
    if registered:
        return out
    return (unproject(out+row["anchor"])-row["home"])*1000


def decode(fit,row):
    key = str(fit["layer"])
    x = normalize(row[key],fit["mu"],fit["scale"])
    k = kernel(x,fit["base"],float(fit["band"]))
    return xy_from_output(k@fit["alpha"]+fit["offset"],row,key=="registered")


def fit_one(x,y,dev,target,key):
    """Choose interpolation length and regularization using only dev XY error."""
    mu = x.reshape(len(x),-1).mean(0,dtype=float)
    scale = np.sqrt(np.square(x.reshape(len(x),-1)-mu).sum(1).mean())
    tr = normalize(x,mu,scale)
    va = normalize(dev[key],mu,scale)
    best = None
    for band in BANDS:
        g = kernel(tr,tr,band)
        h = kernel(va,tr,band)
        avg = g.mean(0)
        g = g-avg[None,:]-avg[:,None]+avg.mean()
        val,v = np.linalg.eigh(g)
        w = v.T @ (y-y.mean(0))
        for ridge in RIDGES:
            alpha = v @ (w/(val.clip(0)[:,None]+ridge))
            alpha -= alpha.mean(0)
            offset = y.mean(0)-avg@alpha
            pred = xy_from_output(h@alpha+offset,dev,key=="registered")
            err = abs(pred-target).mean(0)
            # Select for both coordinates in mm, before any evaluation labels.
            if best is None or err.mean()<best[0]:
                best = (err.mean(),dict(layer=key,band=band,alpha=alpha,offset=offset,
                                         base=tr,mu=mu,scale=scale,ridge=ridge),err)
    return best[1],best[2]


def run(out):
    folder = out/"features"
    dest = out/"readouts"
    dest.mkdir(exist_ok=False)
    tr = [features(folder,"train",j) for j in range(len(SHIFTS))]
    dev = features(folder,"dev")
    xy,target = start_xy("train"),start_xy("dev")
    uv = project(xy/1000+tr[0]["home"])
    meta = dict(code=digest(__file__),features=digest(folder/"index.json"),methods={},
                labels="start XY in mm, 2 unique images per layout",
                criterion="minimum mean dev absolute XY error across both axes")
    for key in ("registered",*LAYERS):
        for count in ((1,) if key=="registered" else (1,len(SHIFTS))):
            name = key+("_aug" if count>1 else "")
            x = np.concatenate([t[key] for t in tr[:count]])
            y = xy if key=="registered" else np.concatenate(
                [uv+delta-t["anchor"] for delta,t in zip(SHIFTS,tr[:count])])
            fit,err = fit_one(x,y,dev,target,key)
            path = dest/f"{name}.npz"
            np.savez(path,**fit)
            with np.load(path) as saved:
                v = abs(decode(saved,dev)-target).mean(0)
                np.testing.assert_allclose(v,err,atol=1e-7)
            meta["methods"][name] = dict(sha=digest(path),dev=err.tolist(),band=fit["band"],
                                         ridge=fit["ridge"],n=len(x))
            print(name,err.round(3),fit["band"],fit["ridge"],flush=True)
    ranked = sorted(meta["methods"],key=lambda k:sum(meta["methods"][k]["dev"]))
    meta["best_layer"] = next(k for k in ranked if k not in ("registered","final","final_aug"))
    meta["best_final"] = next(k for k in ranked if k in ("final","final_aug"))
    write_json(dest/"lock.json",meta)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=OUT)
    run(p.parse_args().out)
