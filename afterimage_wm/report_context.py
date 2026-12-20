"""Package compact results and the first two layouts of each held-out world."""
import json
from pathlib import Path
import shutil
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np

from .build_demo import archive
from .context_data import OUT
from .suite_worlds import HELD
from .view_demo import compact

DOC = Path("docs/evidence/afterimage-wm-context")


def report():
    root = OUT/"test"
    DOC.mkdir(exist_ok=True, parents=True)
    for name in ("choices.npz","summary.json","checks.json","manifest.json","forecasts.json"):
        shutil.copyfile(root/name, DOC/name)
    for name in ("locked.json","source.json"):
        shutil.copyfile(OUT/name, DOC/name)
    with ZipFile(DOC/"weights.zip", "w", ZIP_DEFLATED) as f:
        for name in json.loads((OUT/"locked.json").read_text())["results"]:
            f.write(OUT/(name+".pt"), name+".pt")
    with ZipFile(DOC/"trials.zip", "w", ZIP_DEFLATED) as f:
        for w in HELD:
            for section in ("inputs", "clips", "truth"):
                file = root/w/(section+".npz")
                f.write(file, file.relative_to(root))
    data = []
    with np.load(root/"choices.npz") as choices:
        for w in HELD:
            d, clips, t = [archive(root,w,k) for k in ("inputs","clips","truth")]
            with np.load(root/w/"predictions.npz") as f:
                predictions = {k:f[k][0,:2] for k in f.files if k != "independent"}
            rows = []
            for i in range(2):
                rows.append(dict(start=compact(d["bodies"][i,0,:2]),
                    demo=compact(d["demo_bodies"][i,0,:2]),
                    menu=compact(d["actions"][i]),
                    observations={k:compact(v[i]) for k,v in clips.items()},
                    paths={k:compact(v[i]) for k,v in predictions.items()},
                    actual=compact(t["target"][i]), goals=compact(t["goals"][i]),
                    reward=compact(choices[w+"_truth"][i]),
                    picks={k:choices[w+"_"+k][0,i].tolist() for k in predictions}))
            data.append(rows)
    labels = dict(context="Learned context", context_mismatch="Learned · wrong trials",
                  context_blank="Learned · encoder off", hybrid="Replay + learned correction",
                  hybrid_mismatch="Hybrid · wrong trials", hybrid_wrong_code="Hybrid · wrong encoder input",
                  hybrid_blank="Hybrid · encoder off", external="Previous external correction",
                  parent="Previous networks · no trials")
    options = "".join(f'<option value="{key}">{label}</option>' for key,label in labels.items())
    html = Path(__file__).with_name("demo_review.html").read_text(encoding="utf-8")
    start = html.index("<option", html.index('id="mode"'))
    end = html.index("</select>", start)
    html = html[:start]+options+html[end:]
    start = html.index("The networks have no native")
    end = html.index("The first two layouts", start)
    html = html[:start]+("The hybrid adds a learned correction to replay. Encoder off removes "
        "the learned signal. Wrong encoder input changes only the learned signal, keeping replay "
        "correct. Trials alone always uses the paths shown. The previous networks use no trials "
        "unless the external correction is selected. ")+html[end:]
    html = html.replace("What do three trials change?", "Can learned context beat replay?")
    html = html.replace("mode='three'", "mode='context'").replace("mode==='mismatch'", "mode.endsWith('_mismatch')")
    html = html.replace("count=mode==='zero'?0:mode==='one'?1:3", "count=3")
    html = html.replace("FROZEN CHECKPOINTS", "PHYSICS CONTEXT")
    html = html.replace("/*DATA*/", json.dumps(data,separators=(",",":")))
    (DOC/"review.html").write_text(html,encoding="utf-8")


if __name__ == "__main__":
    report()
