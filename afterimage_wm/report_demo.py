"""Verify replay integrity and chosen utilities, including a field-exclusion check."""
import json
from pathlib import Path
import shutil
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np

from .build_cascade import digest
from .build_demo import OUT, archive
from .score_demo import contrast
from .suite_worlds import HELD, rollout

DOC = Path("docs/evidence/afterimage-wm-short-demo")


def run(root=OUT, doc=DOC):
    report = json.loads((root/"summary.json").read_text())
    if digest(root/"choices.npz") != report["choices_sha256"]:
        raise ValueError("Decisions changed")
    rows = {}
    checked = 0
    with np.load(root/"choices.npz") as f:
        for w in HELD:
            rows[w] = {}
            d, clips, labels = [archive(root, w, key) for key in ("inputs", "clips", "truth")]
            assert not d["scene"][:, 6:].any()
            u = f[w+"_truth"]
            layout, task, query = np.indices(u.shape[:-1])
            for name, stats in report["worlds"][w]["methods"].items():
                chosen = f[w+"_"+name]
                values = u[layout, task, query, chosen]
                np.testing.assert_allclose(values.mean((1,2,3)), stats["seed_means"], atol=1e-10)
                rows[w][name] = values.mean((2, 3))
            for i in np.linspace(0, len(u)-1, 8, dtype=int):
                for b, s, actions, paths, indices in (
                        (d["bodies"], labels["scene"], d["actions"], labels["target"], (0,12,24)),
                        (d["demo_bodies"], labels["scene"], d["demo_actions"], clips["observed"], (0,1,2)),
                        (labels["wrong_bodies"], labels["wrong_scene"], d["demo_actions"], clips["mismatch"], (0,1,2))):
                    for k in indices:
                        path = rollout(b[i], s[i], actions[i,k])[0]
                        np.testing.assert_array_equal(path[:,0,:2], paths[i,k])
                        checked += 1
    other = {k:v for k,v in rows.items() if k != "field"}
    extra = dict(replayed=checked, without_field={})
    for key in other["pegs"]:
        extra["without_field"][key] = float(np.mean([r[key] for r in other.values()]))
    for a,b in (("rollout_three","memory_observed"), ("rollout_three","direct_three"),
                ("rollout_three","rollout_zero"), ("direct_three","direct_zero")):
        x = contrast(other,a,b)
        extra["without_field"][a+"_minus_"+b] = dict(mean=x["gain"], ci=x["ci"])
    print(extra)
    doc.mkdir(exist_ok=True, parents=True)
    (doc/"checks.json").write_text(json.dumps(extra, indent=2)+"\n")
    for file in ("summary.json", "choices.npz", "manifest.json", "forecasts.json"):
        shutil.copyfile(root/file, doc/file)
    with ZipFile(doc/"trials.zip", "w", ZIP_DEFLATED) as f:
        for w in HELD:
            for key in ("inputs", "clips", "truth"):
                file = root/w/(key+".npz")
                f.write(file, file.relative_to(root).as_posix())


if __name__ == "__main__":
    run()
