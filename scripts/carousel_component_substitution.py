"""Common-solver test with per-episode logits and component substitution.

For each component-supervised RGB checkpoint, every branch of the matched opposite pairs on the v1
development layouts is run once. Rows keep every head's probabilities (order, flash bay, photo bay,
photographed door, jammed door, repair bay). The jammed door is then recomposed with the cyclic rule
from the predicted components, with every subset of the four components replaced by the truth
(16 combinations; all four replaced is the privileged oracle). Per component: confusion matrix on
held-out decisive episodes and the first stage (order, flash, photo bay, photo door) that is wrong.

    python -m scripts.carousel_component_substitution --checkpoints runs/carousel/folds/fixed-f{0,1,2}-components-i1/step-006000.pt \\
        --out docs/evidence/carousel-folds-development/component_substitution
"""
import argparse
import csv
import gzip
import json
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

import numpy as np
import torch

from afterimage.carousel_doors import cyclic_rule, layout_range, libraries
from afterimage.carousel_folds import held_out
from afterimage.carousel_pairs import build, opposite_pairs
from afterimage.splits import allocate
from scripts.carousel_matched_eval import load, sha256

COMPONENTS = ("order", "flash_bay", "photo_bay", "photo_door")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoints", nargs="+", type=Path, required=True)
    p.add_argument("--layouts", type=int, default=24)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    a.out.mkdir(parents=True, exist_ok=True)
    _, dev = libraries()
    summary = {}
    for ck in a.checkpoints:
        fold = int(ck.parent.name.split("-")[1][1])
        model, heads = load(ck)
        rows = []
        for i in range(a.layouts):
            seed = allocate("carousel/dev", i)
            layout = layout_range(seed, 1, dev, "fixed")[0]
            eps = [(pr, w, build(layout, pr.a if w == "a" else pr.b, "repair_0")) for pr in opposite_pairs(seed) for w in "ab"]
            f = torch.from_numpy(np.stack([e.inputs for *_, e in eps]))
            act = torch.from_numpy(np.stack([e.actions for *_, e in eps])).long()
            with torch.inference_mode():
                out = model(f, act, [bool(x) for x in eps[0][2].visible], layout.reveal)
            prob = {k: out[k].softmax(1).double().numpy() for k in heads}
            for n, (pr, w, ep) in enumerate(eps):
                c = ep.case
                truth = dict(order=1 if c.order == 1 else 0, flash_bay=c.fault_bay, photo_bay=c.clue_bay, photo_door=c.clue[1])
                pred = {k: int(prob[k][n].argmax()) for k in COMPONENTS}
                r = dict(checkpoint=str(ck), fold=fold, branch=pr.branch_id(w), pair=pr.id, which=w, layout=seed,
                         decisive=int(c.fault_bay != c.clue_bay), held=int(held_out(fold, c.order, c.fault_bay, c.clue_bay)),
                         jammed=c.jammed, native_jammed=int(prob["jammed"][n].argmax()),
                         **{f"true_{k}": v for k, v in truth.items()}, **{f"pred_{k}": v for k, v in pred.items()},
                         **{f"p_{k}": json.dumps([round(float(x), 6) for x in prob[k][n]]) for k in heads})
                for mask in product((0, 1), repeat=4):
                    comp = {k: (truth[k] if m else pred[k]) for k, m in zip(COMPONENTS, mask)}
                    s = 1 if comp["order"] == 1 else -1
                    r["sub_" + "".join(map(str, mask))] = int(cyclic_rule(s, comp["flash_bay"], (comp["photo_bay"], comp["photo_door"])) == c.jammed)
                r["first_wrong"] = next((k for k in COMPONENTS if pred[k] != truth[k]), "none")
                rows.append(r)
        with gzip.open(a.out / f"rows-fold{fold}.csv.gz", "wt", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)
        sel = [r for r in rows if r["decisive"] and r["held"]]
        s = dict(checkpoint=str(ck), checkpoint_sha256=sha256(ck), held_decisive_episodes=len(sel),
                 native_ok=sum(r["native_jammed"] == r["jammed"] for r in sel),
                 substitution={("".join(map(str, m))): sum(r["sub_" + "".join(map(str, m))] for r in sel) for m in product((0, 1), repeat=4)},
                 first_wrong=dict(Counter(r["first_wrong"] for r in sel)),
                 confusion={k: {f"{t}->{p}": n for (t, p), n in Counter((r[f"true_{k}"], r[f"pred_{k}"]) for r in sel).items()} for k in COMPONENTS})
        summary[f"fold{fold}"] = s
        print(fold, s["native_ok"], s["substitution"]["0000"], s["first_wrong"], flush=True)
    (a.out / "summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
