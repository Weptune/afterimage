"""Display demonstration paths and paired forecasts for the first two fresh queries."""
from pathlib import Path
import json

import numpy as np

from .build_demo import OUT, archive
from .report_demo import DOC
from .suite_worlds import HELD


def compact(arr):
    return np.asarray(arr,dtype=float).round(5).tolist()


def build():
    data = []
    with np.load(OUT/"choices.npz") as choices:
        for w in HELD:
            d, clips, t = [archive(OUT,w,k) for k in ("inputs","clips","truth")]
            with np.load(OUT/w/"predictions.npz") as f:
                predictions = {k:f[k][0,:2] for k in f.files}
            rows = []
            for i in range(2):
                rows.append(dict(start=compact(d["bodies"][i,0,:2]),
                    demo=compact(d["demo_bodies"][i,0,:2]),
                    impulses=compact(d["demo_actions"][i]), menu=compact(d["actions"][i]),
                    observations={k:compact(v[i]) for k,v in clips.items()},
                    paths={k:compact(v[i]) for k,v in predictions.items()},
                    actual=compact(t["target"][i]), goals=compact(t["goals"][i]),
                    reward=compact(choices[w+"_truth"][i]),
                    picks={k:choices[w+"_"+k][0,i].tolist() for k in predictions}))
            data.append(rows)
    html = Path(__file__).with_name("demo_review.html").read_text(encoding="utf-8")
    (DOC/"review.html").write_text(html.replace("/*DATA*/",json.dumps(data,separators=(",",":"))),
                                    encoding="utf-8")


if __name__ == "__main__":
    build()
