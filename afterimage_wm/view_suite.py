"""Export an offline inspection page with recorded paths from the public probe."""
from pathlib import Path
import json
import shutil

import numpy as np

from .build_suite import ROOT
from .score_suite import choose, read_data
from .suite_worlds import SOURCE, WORLDS

DOC = Path("docs/evidence/afterimage-wm-transfer-suite")


def compact(values):
    return np.asarray(values, dtype=float).round(5).tolist()


def export(root=ROOT, doc=DOC):
    examples = []
    for name in WORLDS:
        observations, goals, tasks, utility, paths = read_data(root/"probe"/name)
        menu = observations.data["actions"]
        best = choose(utility, menu)[..., 0]
        # An illustration with a large tradeoff between placement and avoidance.
        reuse = np.take_along_axis(utility[:, 3, 0], best[:, 0, 0, None], -1)[:, 0]
        index = int((utility[:, 3, 0].max(-1)-reuse).argmax())
        row = observations[index]
        bodies, scene = row["bodies"], row["scene"]
        active = int((bodies[:, 8] > 0).sum())
        dynamic = paths[index, :, :, :active][:, :, :, [0, 1, 4]]
        examples.append(dict(name=name, source=name in SOURCE, index=index,
                             bodies=compact(bodies[bodies[:, 6] > 0]), scene=compact(scene),
                             actions=compact(menu[index]), paths=compact(dynamic),
                             goals=compact(goals[index]), scores=compact(utility[index]),
                             picks=best[index].tolist()))
    doc.mkdir(parents=True, exist_ok=True)
    for file in ("manifest.json", "audit.json"):
        shutil.copyfile(root/file, doc/file)
    html = Path(__file__).with_name("suite_view.html").read_text(encoding="utf-8")
    (doc/"explore.html").write_text(html.replace("/*DATA*/", json.dumps(examples, separators=(",", ":"))),
                                     encoding="utf-8")


if __name__ == "__main__":
    export()
