"""Compare recorded decisions and true trajectories from Experiment B."""
import argparse
import json
from pathlib import Path

import numpy as np

from .build_rollout_positions import OUT, digest
from .score_gate_b15 import TRIPLETS
from .view_puck_position import PAGE, png

LABELS = {"trajectory":"B · throughout rollout","endpoint":"Endpoint only","A":"A · frozen backbone",
          "dino":"Direct DINO","small":"Small supervised predictor","linear":"Calibrated linear fit"}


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
    page = (PAGE[:left]+menu+PAGE[right:]).replace("Milestone 01","Experiment B")
    start = page.index("The image rule")
    end = page.index("</small>",start)
    page = (page[:start]+"Switch methods to replay the same four situations. The small predictor and "
            "linear fit use a calibrated RGB puck detector."+page[end:])
    table = '<section style="overflow:auto"><header>Mean lateral error in mm by rollout step</header>'
    table += '<table style="width:100%;text-align:right"><tr><th>Training</th>'
    table += '<th>Aim</th><th>Strike</th><th>Retract</th><th>Hidden</th><th>Final stop</th></tr>'
    for key,stages in s["stages"].items():
        table += '<tr><td style="text-align:left">'+LABELS[key]+'</td>'
        table += ''.join(f'<td>{stages[t]["y"]:.2f}</td>' for t in ("aim","strike","retract","hidden","cut"))
        table += '</tr>'
    table += '</table><small>The moving phases use training-set calibration. The final stop determines the shot.</small></section>'
    page = page.replace('<footer>',table+'<footer>')
    (out/"comparison.html").write_text(page.replace("__ROWS__",json.dumps(rows,separators=(",",":"))),
                                       encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=OUT)
    build(p.parse_args().out)
