"""Score readouts through the second push and compare paired errors across layouts."""
import argparse
import json
from pathlib import Path

import numpy as np

from .probe_puck_position import (N, OUT, bootstrap, digest, evaluate, gram, probe,
                                   read_inputs, registered, write_json)


def paired(methods, y):
    pairs = [
        ("dino", "imagined_projection"), ("dino", "imagined_slots_initial"),
        ("imagined_grid_strike", "imagined_grid_retract"),
        ("imagined_grid_hidden", "imagined_grid_cut"),
        ("imagined_grid_cut", "imagined_delta"),
        ("dino", "imagined_delta"), ("imagined_grid_cut", "terminal"),
        ("terminal", "conv_1"), ("conv_1", "conv_2"), ("conv_2", "conv_3"),
        ("conv_3","penultimate"), ("penultimate","center_scores"),
        ("terminal","center_scores"), ("imagined_delta","imagined_scores")]
    rows = {}
    for a,b in pairs:
        for suffix in ("","+push"):
            before, after = a+suffix,b+suffix
            def err(key):
                return abs(np.asarray(methods[key]["fresh"]["predicted_y"])-y)
            diff = err(after) - err(before)
            rows[f"{before} to {after}"] = dict(change=float(diff.mean()), ci95=bootstrap(diff))
    return rows


def run(out):
    fields, paths, home = read_inputs(out)
    root = out/"follow"
    index = json.loads((root/"index.json").read_text())
    assert index["trace"] == digest(out/"index.json")
    assert index["code"] == digest(Path(__file__).with_name("trace_puck_head.py"))
    files = [root/path.relative_to(out) for path in paths]
    for p in files:
        assert index["files"][p.relative_to(root).as_posix()] == digest(p)
    z = np.ones((len(home),1))
    cmd = np.concatenate([d["x"][...,2:] for d in fields.values()]).reshape(-1,3)
    side = np.column_stack((z,home*1000,cmd))
    y = np.concatenate([fields["train"][k] for k in ("y","starts")],-1).reshape(N,4)
    methods = {}
    with np.load(files[0]) as f:
        keys = f.files
    for key in keys:
        def load(path):
            with np.load(path) as f:
                return f[key]
        x = np.concatenate([load(path) for path in files])
        matrices = {"full":gram(x)}
        if x.shape[1]==196:
            matrices["registered"] = gram(registered(x,home))
        for suffix, ctrl in (("",z),("+push",side)):
            xy, settings = probe(matrices, y, ctrl)
            rec = dict(settings=settings)
            start = 0
            for split,d in fields.items():
                end = start+len(d["y"])
                rec[split] = evaluate(xy[start:end],d)
                start = end
            methods[key+suffix] = rec
            print(key+suffix, round(rec["fresh"]["y_mae"],2),rec["fresh"]["exits"],flush=True)
    base = json.loads((out/"results.json").read_text())
    assert base["code"] == digest(Path(__file__).with_name("probe_puck_position.py"))
    diffs = paired({**base["methods"],**methods},fields["fresh"]["y"][...,1])
    write_json(out/"follow.json", dict(source=digest(root/"index.json"),code=digest(__file__),
                                       methods=methods, paired=diffs))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=OUT)
    run(p.parse_args().out)
