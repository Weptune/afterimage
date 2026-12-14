"""Does a harmless change of paint change a frozen latch model's decision?

Two frozen decision-label-only models (the mixed-curriculum runs, seed 1729, with and without the
comparison prior) chose the bay on all 768 development episodes exactly as this rule says:
"choose the bay opposite the fault, and account for the doors swapping only when one of the two
door signs is blue-dominant". This script tests that description causally.

Recoloring. For every development layout (latch/dev 7,100,000-7,100,047, the layouts of the
original evaluation) the two door colours are transformed together, and everything else is held
fixed: glyph shapes, the red fault latch, the lamp, lighting, geometry, background palette,
timing, the case and the correct answer. The recorder panel and the door signs are painted from
the same colours, so they change consistently and the meaning of every clue is unchanged.

  perm_XYZ    permute the RGB channels of both colours (6 permutations; perm_012 is the identity
              and must reproduce the original choices exactly). Channel values are unchanged, so
              each recoloured door is an ordinary draw from the training colour distribution.
  nuisance_N  redraw the two non-dominant channels of each colour from the training range,
              keeping the dominant channel and its value (blue membership unchanged).

`predict` renders every recoloured episode, audits that the only pixels that change are sign and
recorder paint, and writes what each hypothesis predicts for every episode. It loads no model.
`evaluate` runs the frozen models on the same episodes and compares.

Hypotheses (choice per episode):
  identity_matcher  always the correct bay (a genuine comparison is invariant to paint)
  no_swap           the bay opposite the fault, as if the doors never move
  blue_membership   correct when there is no swap or a sign is blue-dominant, otherwise no_swap
  red_membership, green_membership   the same rule keyed on red or green (alternatives)
"""

import argparse
import csv
import dataclasses
import hashlib
import json
from itertools import permutations
from pathlib import Path

import numpy as np

from afterimage.latch_doors import CASES, build, layout_range, libraries

PERMS = ["".join(map(str, p)) for p in permutations(range(3))]


def recolor(layout, transform, rng=None):
    if transform.startswith("perm_"):
        order = [int(c) for c in transform[5:]]
        # new colour channel i takes old channel order[i]
        colors = tuple(tuple(int(c[order[i]]) for i in range(3)) for c in layout.colors)
    elif transform.startswith("nuisance_"):
        colors = []
        for c in layout.colors:
            dom = int(np.argmax(c))
            new = [int(v) for v in rng.integers(55, 156, size=3)]
            new[dom] = int(c[dom])
            colors.append(tuple(new))
        colors = tuple(colors)
    else:
        raise ValueError(transform)
    return dataclasses.replace(layout, colors=colors)


def dominant_set(layout):
    return {int(np.argmax(c)) for c in layout.colors}


def hypotheses(case, layout):
    correct = case.safe_bay
    no_swap = correct if case.swap == 0 else 1 - correct
    dom = dominant_set(layout)
    out = dict(identity_matcher=correct, no_swap=no_swap)
    for name, ch in (("red_membership", 0), ("green_membership", 1), ("blue_membership", 2)):
        out[name] = correct if (case.swap == 0 or ch in dom) else no_swap
    return out


def paint_mask(layout, case):
    """Pixels whose value depends on the sign/recorder paint, across all frames."""
    black = build(dataclasses.replace(layout, colors=((0, 0, 0), (0, 0, 0))), case, "send_left").inputs
    white = build(dataclasses.replace(layout, colors=((255, 255, 255), (255, 255, 255))), case, "send_left").inputs
    return np.any(black != white, axis=-1)


def transforms(n_nuisance=2):
    return [f"perm_{p}" for p in PERMS] + [f"nuisance_{i}" for i in range(n_nuisance)]


def episodes(layouts, n_nuisance=2):
    """Yield (transform, original layout, recoloured layout, case, episode)."""
    for layout in layouts:
        for t in transforms(n_nuisance):
            rng = np.random.default_rng([layout.seed, 777, int(t.split("_")[1]) if t.startswith("nuisance") else 0])
            new = recolor(layout, t, rng)
            for case in CASES:
                yield t, layout, new, case, build(new, case, "send_left")


def predict(args):
    _, dev = libraries()
    layouts = layout_range(7_100_000, args.layouts, dev)
    rows = []
    for t, layout, new, case, ep in episodes(layouts):
        orig = build(layout, case, "send_left")
        diff = np.any(orig.inputs != ep.inputs, axis=-1)
        if diff.any():
            mask = paint_mask(layout, case)
            outside = int((diff & ~mask).sum())
            assert outside == 0, f"{t} changed {outside} pixels outside the sign and recorder paint"
        assert np.array_equal(orig.actions, ep.actions) and np.array_equal(orig.visible, ep.visible)
        if t == "perm_012":
            assert not diff.any(), "the identity permutation must be pixel-identical"
        h = hypotheses(case, new)
        rows.append(dict(id=f"{ep.id}|{t}", base_id=ep.id, layout=layout.seed, transform=t,
                         original_dominant="".join(map(str, sorted(dominant_set(layout)))),
                         new_dominant="".join(map(str, sorted(dominant_set(new)))),
                         colors=json.dumps(new.colors), fault_bay=case.fault_bay, left_at_fault=case.left_at_fault,
                         swap=case.swap, lamp=case.lamp, safe_bay=case.safe_bay,
                         pixels_changed=int(diff.sum()), frames_changed=int(diff.any(axis=(1, 2)).sum()),
                         **{f"pred_{k}": v for k, v in h.items()}))
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "predictions.csv"
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summary = {}
    for t in transforms():
        sel = [r for r in rows if r["transform"] == t]
        summary[t] = {h: float(np.mean([r[f"pred_{h}"] == r["safe_bay"] for r in sel]))
                      for h in ("identity_matcher", "no_swap", "blue_membership", "red_membership", "green_membership")}
        summary[t]["n"] = len(sel)
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    (args.out / "predictions_summary.json").write_text(json.dumps(dict(predictions_sha256=sha, accuracy=summary), indent=1))
    print(json.dumps(summary, indent=1))


def evaluate(args):
    import torch
    from afterimage.sequence_models import SequenceClassifier
    torch.set_num_threads(1)
    pred = {r["id"]: r for r in csv.DictReader(open(args.out / "predictions.csv"))}
    _, dev = libraries()
    layouts = layout_range(7_100_000, args.layouts, dev)
    models = {}
    for ck in args.checkpoints:
        snap = torch.load(ck, map_location="cpu", weights_only=True)
        m = SequenceClassifier({"safe_bay": 2}, context=24, compare=int(snap.get("compare", 0)))
        m.load_state_dict(snap["model"])
        models[str(ck)] = m.eval()
    rows, batch = [], []

    def flush():
        f = torch.from_numpy(np.stack([e.inputs for *_, e in batch]))
        a = torch.from_numpy(np.stack([e.actions for *_, e in batch])).long()
        vis = [bool(x) for x in batch[0][-1].visible]
        stop = batch[0][1].reveal
        for name, m in models.items():
            with torch.inference_mode():
                p = m(f, a, vis, stop)["safe_bay"].softmax(1).double().numpy()
            for (t, layout, new, case, ep), q in zip(batch, p):
                r = pred[f"{ep.id}|{t}"]
                rows.append(dict(model=name, id=r["id"], base_id=r["base_id"], layout=r["layout"], transform=t,
                                 new_dominant=r["new_dominant"], swap=case.swap, safe_bay=case.safe_bay,
                                 p_right=repr(float(q[1])), choice=int(q[1] > 0.5),
                                 correct=int(int(q[1] > 0.5) == case.safe_bay),
                                 **{k: int(r[k]) for k in r if k.startswith("pred_")}))
        batch.clear()

    for item in episodes(layouts):
        batch.append(item)
        if len(batch) == 16:
            flush()
    with open(args.out / "model_rows.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summary = {}
    for name in models:
        base = {r["base_id"]: r for r in rows if r["model"] == name and r["transform"] == "perm_012"}
        for t in transforms():
            sel = [r for r in rows if r["model"] == name and r["transform"] == t]
            s = dict(n=len(sel), accuracy=float(np.mean([r["correct"] for r in sel])),
                     choice_changed_vs_original=float(np.mean([r["choice"] != base[r["base_id"]]["choice"] for r in sel])),
                     mean_abs_p_change=float(np.mean([abs(float(r["p_right"]) - float(base[r["base_id"]]["p_right"])) for r in sel])))
            for h in ("identity_matcher", "no_swap", "blue_membership", "red_membership", "green_membership"):
                s[f"agree_{h}"] = float(np.mean([r["choice"] == r[f"pred_{h}"] for r in sel]))
            summary.setdefault(name, {})[t] = s
    (args.out / "model_summary.json").write_text(json.dumps(summary, indent=1))
    import subprocess
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    manifest = dict(code_commit=commit, predictions_commit=args.predictions_commit,
                    predictions_sha256=hashlib.sha256((args.out / "predictions.csv").read_bytes()).hexdigest(),
                    checkpoints={str(c): hashlib.sha256(Path(c).read_bytes()).hexdigest() for c in args.checkpoints},
                    model_rows_sha256=hashlib.sha256((args.out / "model_rows.csv").read_bytes()).hexdigest())
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(json.dumps(summary, indent=1))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("predict", "evaluate"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--layouts", type=int, default=48)
    p.add_argument("--checkpoints", nargs="*", type=Path, default=[])
    p.add_argument("--predictions-commit", default="")
    a = p.parse_args()
    predict(a) if a.command == "predict" else evaluate(a)


if __name__ == "__main__":
    main()
