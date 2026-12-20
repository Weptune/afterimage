"""Offline review of the first two test layouts in each world, using seed 451."""
import json
from pathlib import Path

import numpy as np

from .report_transfer import DOC
from .score_suite import read_data, choose
from .suite_tasks import marker, utilities
from .suite_worlds import WORLDS
from .transfer_models import OUT, KINDS


def compact(x):
    return x.astype(float).round(5).tolist()


def build(out=OUT, doc=DOC):
    records = []
    with np.load(out/"choices.npz") as f:
        for w in WORLDS:
            obs, goals, tasks, u, truth = read_data(out/"evaluation"/"test"/w)
            s = obs.data["scene"][:2]
            a = obs.data["actions"][:2]
            paths = [truth[:2]]
            for k in KINDS:
                with np.load(out/k/(w+".npz")) as p:
                    paths.append(p["paths"][0, :2])
            scores = [utilities(path, s, a, goals[:2], tasks) for path in paths]
            picks = [choose(v, a)[..., 0] for v in scores]
            for j,k in enumerate(KINDS):
                np.testing.assert_array_equal(picks[j+1], f[w+"_"+k][0, :2])
            rows = []
            for i in range(2):
                b = obs.data["bodies"][i]
                start = marker(b, s[i])
                marks = np.stack([marker(path[i], s[i]) for path in paths])
                marks = np.concatenate([np.broadcast_to(start, (3, 25, 1, 2)), marks], axis=2)
                rows.append(dict(bodies=compact(b[b[:, 6] > 0]), commands=compact(a[i]),
                                 scene=compact(s[i]), goal=compact(goals[i]), paths=compact(marks),
                                 scores=compact(np.stack(scores)[:,i]), picks=np.stack(picks)[:,i].tolist()))
            records.append(rows)
    page = Path(__file__).with_name("transfer_review.html").read_text(encoding="utf-8")
    (doc/"paths.html").write_text(page.replace("/*DATA*/", json.dumps(records, separators=(",",":"))),
                                  encoding="utf-8")


if __name__ == "__main__":
    build()
