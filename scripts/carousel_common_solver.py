"""Common-solver test: feed a component-supervised model's own component predictions into the exact rule.

For every branch of the matched opposite-order pairs, the model's order, flash-bay, photo-bay and
photographed-door heads are read (argmax) and composed with the cyclic rule into a jammed identity.
That is compared with the model's native jammed-identity head and with the truth, episode by
episode. The rule is programmed; the comparison shows what the model's own perception supports
under that prior, against what its native head reports.

The repair bay also needs the final arrangement, which these models have no head for, so the
comparison is made on the jammed identity.

    python -m scripts.carousel_common_solver CHECKPOINT --identity fixed --out DIR [--layout-start N]
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from afterimage.carousel_doors import cyclic_rule, layout_range, libraries
from afterimage.carousel_folds import held_out
from afterimage.carousel_pairs import build, opposite_pairs
from afterimage.splits import allocate
from scripts.carousel_matched_eval import load


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--identity", choices=("fixed", "matched"), required=True)
    p.add_argument("--layout-start", type=int, default=None, help="default: carousel/dev")
    p.add_argument("--layouts", type=int, default=24)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    model, heads = load(a.checkpoint)
    assert {"order", "flash_bay", "photo_bay", "photo_door", "jammed"} <= set(heads), heads
    _, dev = libraries()
    seeds = [a.layout_start + i if a.layout_start else allocate("carousel/dev", i) for i in range(a.layouts)]
    rows = []
    for seed in seeds:
        layout = layout_range(seed, 1, dev, a.identity)[0]
        eps = [(pr, w, build(layout, pr.a if w == "a" else pr.b, "repair_0")) for pr in opposite_pairs(seed) for w in "ab"]
        f = torch.from_numpy(np.stack([e.inputs for *_, e in eps]))
        act = torch.from_numpy(np.stack([e.actions for *_, e in eps])).long()
        with torch.inference_mode():
            out = model(f, act, [bool(x) for x in eps[0][2].visible], layout.reveal)
        pred = {k: out[k].argmax(1).numpy() for k in ("order", "flash_bay", "photo_bay", "photo_door", "jammed")}
        for i, (pr, w, ep) in enumerate(eps):
            c = ep.case
            s_hat = 1 if pred["order"][i] == 1 else -1
            composed = cyclic_rule(s_hat, int(pred["flash_bay"][i]), (int(pred["photo_bay"][i]), int(pred["photo_door"][i])))
            rows.append(dict(branch=pr.branch_id(w), pair=pr.id, layout=seed, order=c.order, fault_bay=c.fault_bay,
                             clue_bay=c.clue_bay, clue_id=c.clue[1], decisive=int(c.fault_bay != c.clue_bay),
                             **{f"held_fold{k}": int(held_out(k, c.order, c.fault_bay, c.clue_bay)) for k in range(3)},
                             held_legacy=int(held_out("legacy", c.order, c.fault_bay, c.clue_bay)), jammed=c.jammed,
                             order_ok=int(s_hat == c.order), flash_ok=int(pred["flash_bay"][i] == c.fault_bay),
                             photo_bay_ok=int(pred["photo_bay"][i] == c.clue_bay), photo_door_ok=int(pred["photo_door"][i] == c.clue[1]),
                             native_ok=int(pred["jammed"][i] == c.jammed), composed_ok=int(composed == c.jammed)))
    a.out.mkdir(parents=True, exist_ok=True)
    with open(a.out / "common_solver_rows.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summary = {}
    for name, sel in [("all_decisive", lambda r: r["decisive"])] + \
            [(f"fold{k}_held", lambda r, k=k: r[f"held_fold{k}"]) for k in range(3)] + \
            [("legacy_held", lambda r: r["held_legacy"]), ("legacy_seen_decisive", lambda r: r["decisive"] and not r["held_legacy"])]:
        rs = [r for r in rows if sel(r)]
        if rs:
            summary[name] = dict(n=len(rs), **{k: float(np.mean([r[k] for r in rs])) for k in
                                              ("order_ok", "flash_ok", "photo_bay_ok", "photo_door_ok", "native_ok", "composed_ok")},
                                 all_components_ok=float(np.mean([r["order_ok"] and r["flash_ok"] and r["photo_bay_ok"] and r["photo_door_ok"] for r in rs])))
    (a.out / "common_solver_summary.json").write_text(json.dumps(dict(checkpoint=str(a.checkpoint), summary=summary), indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
