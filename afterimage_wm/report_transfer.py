"""Verify all chosen actions independently and package the transfer evidence."""
import json
from pathlib import Path
import shutil
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np

from .build_cascade import digest
from .suite_tasks import TASKS
from .suite_worlds import SOURCE, HELD, WORLDS
from .transfer_models import OUT, KINDS, SEEDS

DOC = Path("docs/evidence/afterimage-wm-transfer-first")


def publish(out=OUT, doc=DOC):
    lock = json.loads((out/"locked.json").read_text())
    report = json.loads((out/"summary.json").read_text())
    if digest(out/"choices.npz") != report["choices_sha256"]:
        raise ValueError("Choices changed")
    rows = {}
    with np.load(out/"choices.npz") as f:
        for world in WORLDS:
            u = f[world+"_truth"]
            layout, task, query = np.indices(u.shape[:3])
            row = {}
            for k in (*KINDS, "independent"):
                ids = f[world+"_"+k]
                scores = u[layout, task, query, ids]
                for i, name in enumerate(TASKS):
                    stats = report["methods"][k]["worlds"][world][name]
                    np.testing.assert_allclose(scores[:, :, i].mean((1, 2)), stats["by_seed"])
                row[k] = scores
            rows[world] = row
    for label, subset in (("seen_world", SOURCE), ("new_world", HELD)):
        for tag, sl in (("seen_goal", slice(0, 2)), ("new_goal", slice(2, 5))):
            name = label+"/"+tag
            values = {k:np.stack([rows[w][k][:, :, sl] for w in subset]).mean((0, 2, 3, 4))
                      for k in (*KINDS, "independent")}
            np.testing.assert_allclose(values["rollout"]-values["direct"],
                                       report["rollout_minus_direct"][name]["by_seed"])
            print(name)
            for k in (*KINDS, "independent"):
                x = report["methods"][k]["cells"][name]
                print(k, np.round([x[n] for n in ("utility","best","random","normalized_regret")], 5))
    doc.mkdir(parents=True, exist_ok=True)
    with ZipFile(doc/"weights.zip", "w", ZIP_DEFLATED) as z:
        for k in KINDS:
            for i, seed in enumerate(SEEDS):
                path = out/f"{k}_{seed}.pt"
                assert digest(path) == lock["results"][k][i]["sha256"]
                z.write(path, path.name)
    for name in ("locked.json", "holdout.json", "evaluation/manifest.json",
                 "forecasts.json", "summary.json", "choices.npz"):
        shutil.copyfile(out/name, doc/Path(name).name)
    for world in WORLDS:
        print(world)
        for key, r in report["per_world"][world].items():
            sl = slice(0,2) if key.endswith("/seen_goal") else slice(2,5)
            print(key, [round(float(rows[world][k][:, :, sl].mean()), 4)
                        for k in (*KINDS, "independent")], "diff",
                  np.round([r["gain"], *r["ci95"]],4), "wins",sum(x > 0 for x in r["by_seed"]))
    for group in (SOURCE, HELD):
        print("Marker mm", [np.mean([report["methods"][k]["marker_error"][w]["mean_m"]
                                     for w in group])*1000 for k in (*KINDS, "independent")])
        for j, key in enumerate(TASKS):
            print(key, [round(float(np.mean([rows[w][k][:,:,j].mean() for w in group])),4)
                        for k in (*KINDS, "independent")])


if __name__ == "__main__":
    publish()
