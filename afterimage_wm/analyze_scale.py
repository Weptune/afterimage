"""Compact paired decision records and eight-cell factorial contrasts."""
from itertools import combinations, product
import json

import numpy as np

from .scale_validation import TRANSFER
from .score_demo import value
from .score_suite import choose


def decisions(bank,pred):
    goals = bank["goals"]["goals"]
    actions = bank["inputs"]["actions"]
    t = bank["truth"]
    u = value(t["target"][None],goals,actions)[0]
    picks = choose(value(pred[None],goals,actions),actions)[0]
    hit = np.take_along_axis(u,picks,-1)[...,0]
    wrong = np.take_along_axis(u,picks[t["twin"]],-1)[...,0]
    left = np.where(np.arange(len(u))<t["twin"])[0]
    right = t["twin"][left]
    common = ((u[left]+u[right])/2).max(-1)
    excess = ((hit[left]+hit[right])/2-common).mean((1,2))
    swap = ((hit-wrong)[left]+(hit-wrong)[right]).mean((1,2))/2
    return dict(excess=excess,swap=swap,picks=picks[...,0].astype(np.uint8))


def save_decisions(path,dev,paths):
    arrays = {key+"_"+k:v for key in TRANSFER
              for k,v in decisions(dev[key],paths[key]).items()}
    np.savez_compressed(path,**arrays)


def effects(table):
    """Keys are (-1,+1) triples. Use natural high-minus-low units, including interactions."""
    if set(table)!=set(product((-1,1),repeat=3)):
        raise ValueError("Need all eight matched cells")
    names = ("size","volume","diversity")
    result = {}
    for degree in (1,2,3):
        for subset in combinations(range(3),degree):
            name = "_x_".join(names[k] for k in subset)
            result[name] = sum(np.prod([key[k] for k in subset])*x
                               for key,x in table.items())/(2**(3-degree))
    return result


def analyze(out,results):
    table,means = {},{}
    for name,r in results.items():
        cell = tuple(1 if r["job"][k]==hi else -1
                     for k,hi in (("width",224),("pairs",12288),("families",12)))
        with np.load(out/(name+".npz")) as f:
            table[cell] = np.stack([f[k+"_excess"] for k in TRANSFER])
            swap = np.stack([f[k+"_swap"] for k in TRANSFER])
        final = r["validation"]["4800"]
        np.testing.assert_allclose(table[cell].mean(),final["transfer_above_blind"],atol=1e-9)
        np.testing.assert_allclose(swap.mean(),final["transfer_matched_minus_swapped"],atol=1e-9)
        means[name] = dict(excess=float(table[cell].mean()),evidence_gain=float(swap.mean()),
                           seconds=r["train_seconds"],peak_mib=r["peak_reserved_mib"])
    contrasts = effects(table)
    x = np.stack(list(contrasts.values()))
    rng = np.random.default_rng(18122903)
    # Paired bootstrap across the same layouts in every cell. Resample within law.
    boot = np.zeros((10000,len(x)))
    for law in range(x.shape[1]):
        n = x.shape[2]
        counts = rng.multinomial(n,np.full(n,1/n),size=len(boot))
        boot += counts@x[:,law].T/(n*x.shape[1])
    mean = x.mean((1,2))
    radius = np.quantile(np.max(abs(boot-mean),axis=1),.95)
    result = dict(cells=means,scope="Development only, one seed and panel. Intervals cover layout variation.",
                  contrasts={name:dict(gain=float(mean[i]),simultaneous95=[
                      float(mean[i]-radius),float(mean[i]+radius)],
                      by_law=dict(zip(TRANSFER,x[i].mean(1).tolist())))
                      for i,name in enumerate(contrasts)})
    (out/"effects.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    return result
