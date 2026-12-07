"""Export measured frames for a standalone, offline wall-memory viewer."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image


def export(run, dest):
    exact = json.loads((run / "confirm/memory.json").read_text())
    sparse = json.loads((run / "sparse/sparse.json").read_text())
    assert [p["seed"] for p in exact["pairs"]] == [p["seed"] for p in sparse["pairs"]]
    assert exact["checkpoint"] == sparse["checkpoint"]
    f = np.load(run / "confirm/memory-frames.npz")["frames"]
    s = np.load(run / "sparse/sparse-frames.npz")
    dest.mkdir(parents=True, exist_ok=True)
    # PNG stores only actual uint8 outputs. One row per trial, delay and recipient.
    def sheet(frames, path):
        rows, cols, h, w, channels = frames.shape
        Image.fromarray(frames.transpose(0, 2, 1, 3, 4).reshape(rows*h, cols*w, channels)).save(path)
    sheet(f.reshape(-1, *f.shape[3:]), dest / "recall.png")
    withheld = s["frames"].swapaxes(1, 2)
    anchor = f[:, 0, :, :1]
    frames = np.concatenate((anchor, withheld), axis=2)
    sheet(frames.reshape(-1, *frames.shape[2:]), dest / "withheld.png")
    metadata = dict(seeds=[p["seed"] for p in exact["pairs"]], delays=exact["delays"],
                    shape=exact["shape"], sparse_columns=["anchor", *s["columns"].tolist()],
                    sparse=sparse["summary"], exact=[], sparse_errors=[])
    for p, q in zip(exact["pairs"], sparse["pairs"]):
        metadata["exact"].append([[{k: e[k]["mse"] for k in ("intact", "swapped", "erased")}
                                  for e in c["errors"]] for c in p["conditions"]])
        metadata["sparse_errors"].append(q["scores"])
    (dest / "results.js").write_text("window.wallStudy = "+json.dumps(metadata)+";\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    export(args.run, args.destination)
