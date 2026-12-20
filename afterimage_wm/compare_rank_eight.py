"""Paired ranked-minus-control differences on B1.6 eight-layout forecasts."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .build_gate_b16 import ROOT, digest, write_json
from .build_gate_b15 import TRIPLETS
from .score_eight import MODES, exact_inputs, choose_exact, curve
from .score_gate_b15 import bootstrap, choose, gather
from .score_gate_b16 import truth
from .overfit_gate_b16 import OUT as CONTROL, IDS


def paired_summary(old, new):
    delta = new.astype(float)-old.astype(float)
    return dict(control=float(old.mean()), ranked=float(new.mean()),
                delta=float(delta.mean()), ci95=bootstrap(delta),
                improved=int((delta>0).sum()), declined=int((delta<0).sum()),
                unchanged=int((delta==0).sum()))


def discrimination(p, y):
    """Within each menu, rank exits above misses. Skip single-class menus."""
    valid = y[..., :, None] & ~y[..., None, :]
    n = valid.sum((-2, -1))
    diff = p[..., :, None]-p[..., None, :]
    hits = (((diff>0)+.5*(diff==0))*valid).sum((-2, -1))
    return float((hits[n>0]/n[n>0]).mean())


def contrast(y, aims, old, new):
    # Exact menus are unsorted single executions. Grid utilities average
    # triplets. In either case, assess geometry at all raw command offsets.
    if aims is None:
        u = y[..., TRIPLETS].mean(-1)
        picks = [choose(p[..., TRIPLETS].mean(-1)) for p in (old, new)]
    else:
        u = y.astype(float)
        picks = [choose_exact(p, aims) for p in (old, new)]
    success = [gather(u, idx) for idx in picks]
    best = u.max(-1)
    opt = u == best[..., None]
    disjoint = (best[:, :2]>0) & (best[:, 2:]>0) & ~(opt[:, :2] & opt[:, 2:]).any(-1)
    both = [int((disjoint & (s[:, :2]==best[:, :2]) & (s[:, 2:]==best[:, 2:])).sum())
            for s in success]
    # Which side scores higher for identical commands when only one exits?
    direction = y[:, :2].astype(int)-y[:, 2:].astype(int)
    valid = direction != 0
    ordering, within, signed, gaps, logistic = [], [], [], [], []
    for p, idx, s in zip((old, new), picks, success):
        diff = (p[:, :2]-p[:, 2:])*direction
        # Reconstruct margins from the stored post-sigmoid probabilities.
        q = np.clip(p.astype(float), 1e-12, 1-1e-12)
        logits = np.log(q/(1-q))
        margin = ((logits[:, :2]-logits[:, 2:])*direction)[valid]
        logistic.append(float(np.logaddexp(0, -margin).mean()))
        signed.append(float(diff[valid].mean()))
        ordering.append(float(((diff[valid]>0)+.5*(diff[valid]==0)).mean()))
        within.append(discrimination(p, y))
        gaps.append(s-gather(u, idx[:, [2,3,0,1]]))
    return dict(success=paired_summary(*success), replay_gap=paired_summary(*gaps),
                geometry_ordering=ordering, geometry_signed_gap=signed, ranking_loss=logistic,
                same_command_flips=int(valid.sum()), within_menu_auc=within,
                disjoint=int(disjoint.sum()), both_optimal=both)


def read(path):
    return json.loads(path.read_text())


def compare(out):
    a, b = CONTROL, out
    old, new = [read(d/"train.json") for d in (a,b)]
    assert new["control"] == digest(a/"train.json")
    assert new["rank_code"] == digest(Path(__file__).with_name("rank_eight.py"))
    assert new["rank_weight"] == 1.0
    for k in ("training","seed","name","probe","files","code","warmup_transitions",
              "ids","params","dtype","device"):
        assert old[k] == new[k], k
    labels, aims = exact_inputs(IDS)
    records = [curve(d, log, labels, aims) for d, log in ((a,old),(b,new))]
    assert len(new["history"]) == len(old["history"]) == 40
    total = active = 0
    for left, right in zip(old["history"], new["history"]):
        for k in ("epoch","lr","updates","exposure"):
            assert left[k] == right[k]
        active += right["active_batches"]
        total += right["comparisons"]
        if "exact" in left:
            filename = f"epoch_{left['epoch']:02d}.npz"
            with np.load(a/filename) as x, np.load(b/filename) as y:
                np.testing.assert_array_equal(x["counts"], y["counts"])
                counts = y["counts"]
    assert total == int((counts*(labels[:, :2, :, 1]!=labels[:, 2:, :, 1])).sum())
    manifests = [read(d/"eval/forecasts.json") for d in (a,b)]
    assert manifests[0]["datasets"] == manifests[1]["datasets"]
    grids = {}
    for split in ("train","val"):
        rows, _, _ = truth(split, manifests[0]["datasets"][split])
        grids[split] = (rows[IDS] if split=="train" else rows)[..., 1].astype(bool)
    result = dict(comparisons=total, active_updates=active, order=["control","ranked"],
                  curves=records, comparisons_by_step={})
    for step in (580,1160):
        values = []
        for folder, meta, log in zip((a,b), manifests, (old,new)):
            file = folder/f"eval/step{step}.npz"
            assert digest(file) == meta["files"][file.name]
            assert meta["weights"][file.stem] == log["history"][step//29-1]["sha256"]
            with np.load(file) as f:
                values.append(dict(f))
        results = {}
        for split in ("exact", "train","val"):
            for mode in MODES:
                key = mode if split=="exact" else split+"_"+mode
                y, offsets = (labels[..., 1], aims) if split=="exact" else (grids[split], None)
                x = contrast(y, offsets, *(f[key][...,0] for f in values))
                results[split+"_"+mode] = x
                print(step, split, mode, x["success"], "ordering",x["geometry_ordering"],
                      "AUC", x["within_menu_auc"], "both",x["both_optimal"])
        result["comparisons_by_step"][str(step)] = results
    write_json(b/"eval/paired.json", result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("runs/gate-b16-eight-ranked"))
    compare(p.parse_args().out)
