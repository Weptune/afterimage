"""Recorded side-by-side method selector on the 64 new Experiment A layouts."""
import argparse
import json
from pathlib import Path

import numpy as np

from .build_position_holdout import OUT, digest
from .score_gate_b15 import TRIPLETS
from .view_puck_position import PAGE, png

LABELS = {"delta":"A · spatial difference", "small":"Small supervised predictor",
          "ridge":"Earlier ridge decoder", "dino":"A · initial DINO", "reference":"A · reference",
          "grid":"A · combined grid", "standalone":"A · standalone", "linear":"Calibrated linear"}


def build(out):
    s = json.loads((out/"summary.json").read_text())["holdout"]
    m = s["methods"]
    base = out/"holdout/val"
    assert s["manifest"] == digest(base/"manifest.json")
    assert s["replay"] == digest(base/"planning_check.npz")
    meta = json.loads((base/"manifest.json").read_text())
    with np.load(base/"planning_check.npz") as f:
        counts = f["truth"][...,1][...,TRIPLETS].sum(-1).astype(int)
    rows = []
    for i in range(len(counts)):
        path = base/f"frames_{i:03d}.npz"
        assert digest(path) == meta["sha256"][path.name]
        with np.load(path) as f:
            ids,rgb = f["frame_ids"],f["rgb"]
            images = [png(rgb[ids[j,0,0]]) for j in (0,2)]
        models = {k:[m[k][field][i] for field in ("predicted_y","aim_mm","selected_exits")]
                  for k in LABELS}
        rows.append(dict(models=models,images=images,short=s["limited"][i],
                         truth=np.array(s["true_xy"])[i,:,1].tolist(),counts=counts[i].tolist()))
    left = PAGE.index("<option")
    right = PAGE.index("</select>",left)
    menu = "".join(f'<option value="{key}">{label}</option>' for key,label in LABELS.items())
    page = (PAGE[:left]+menu+PAGE[right:]).replace("Milestone 01","Experiment A")
    start = page.index("The image rule")
    end = page.index("</small>",start)
    page = (page[:start]+"Change methods to compare the same four situations. The small predictor and "
            "linear fit use an RGB puck detector. The new heads use frozen patch features."+page[end:])
    (out/"comparison.html").write_text(page.replace("__ROWS__",json.dumps(rows,separators=(",",":"))),
                                       encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=OUT)
    build(p.parse_args().out)
