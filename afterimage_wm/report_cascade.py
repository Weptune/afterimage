"""Archive the fixed three-contact comparison and re-score choices in integer hits."""
import json
import shutil
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from .build_cascade import digest
from .cascade_models import OUT, KINDS, SEEDS
from .check_cascade import check

DOC = Path("docs/evidence/afterimage-wm-cascade-geometry")


def publish(out=OUT, doc=DOC):
    summary = json.loads((out/"summary.json").read_text())
    if digest(out/"forecasts.npz") != summary["forecasts_sha256"]:
        raise ValueError("Forecast checksum changed")
    check(out/"test")
    folder = out/"test"/"transfer3"
    with np.load(folder/"truth.npz") as f:
        hits = f["success"]
        chain = (f["edges"][..., :3, :] == [[0, 1], [1, 2], [2, 3]]).all((-1, -2))
    # Each pair of consecutive nominal aims shares one boundary execution.
    counts = np.lib.stride_tricks.sliding_window_view(hits, 3, axis=-1)[..., ::2, :].sum(-1)
    order = sorted(range(33), key=lambda j: (abs(j-16), j))
    ceiling = counts.max(-1)
    strict = hits & chain[..., None, :]
    strict_counts = np.lib.stride_tricks.sliding_window_view(strict, 3, axis=-1)[..., ::2, :].sum(-1)
    sensitivity = dict(chain_hits=int(strict.sum()), all_hits=int(hits.sum()),
                       chain_ceiling=int(strict_counts.max(-1).sum()), methods={})
    print("Optimal menu sizes among solvable decisions", np.percentile(
        (counts == ceiling[..., None]).sum(-1)[ceiling > 0], [25, 50, 75]))
    with np.load(out/"forecasts.npz") as f:
        for kind in (*KINDS, "feedback_off"):
            picks = np.array(order)[f[kind][..., order].argmax(-1)]
            actual = np.stack([np.take_along_axis(counts, idx[..., None], -1)[..., 0] for idx in picks])
            np.testing.assert_array_equal(actual.sum((1, 2, 3, 4)), summary["summary"][kind]["hits"])
            ordered = np.stack([np.take_along_axis(strict_counts, idx[..., None], -1)
                                for idx in picks])
            sensitivity["methods"][kind] = ordered.sum((1, 2, 3, 4, 5)).tolist()
            print(kind, "total hits", int(actual.sum()), "lost", int((ceiling-actual).sum()))
    doc.mkdir(exist_ok=True, parents=True)
    (doc/"ordered.json").write_text(json.dumps(sensitivity, indent=2)+"\n")
    print(sensitivity)
    for name in ("locked.json", "summary.json", "holdout.json", "forecasts.npz", "test/manifest.json"):
        shutil.copyfile(out/name, doc/Path(name).name)
    with ZipFile(doc/"models.zip", "w", compression=ZIP_DEFLATED) as archive:
        for kind in KINDS:
            for seed in SEEDS:
                path = out/f"{kind}_{seed}.pt"
                archive.write(path, path.name)
    with np.load(folder/"public.npz") as menu, np.load(folder/"geometry.npz") as geo:
        np.savez_compressed(doc/"decisions.npz", xy=geo["xy"], kick=menu["kick"],
                            goal=menu["goal"], success=hits, aims=menu["aims"],
                            offsets=menu["offsets"], executions=menu["executions"])
    for kind, rows in summary["motion"].items():
        print(kind, {k:float(np.mean([r[k] for r in rows])) for k in rows[0]})


if __name__ == "__main__":
    publish()
