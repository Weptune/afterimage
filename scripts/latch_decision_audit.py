"""Audit the image-comparison decision rule that turns latch world-model predictions into a bay.

The native policy imagines the outcome of sending the cart left and right, compares each image
with renders of an intact and a jammed door, and picks the bay whose image looks more intact.
This script feeds that same rule:

  quantized   the archived path: predictions rounded to uint8
  float       the raw decoder output
  true        the true outcome frames (positive control: must be 100%)
  same_left   the left prediction used for both bays (negative control)
  reveal      the last seen frame used as both "predictions" (neutral picture)
  mean        the average training outcome image for each send action (an uninformed predictor)
  mirrored    predictions and candidates flipped left-right and bays exchanged
  swapped     intact and jammed candidates exchanged (the rule must invert)

It also fits a two-number calibration (bias, scale on the margin difference) on separate
layouts (7,500,000+) and tests it. Raw left and right margins are saved for every episode.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from afterimage.door_world_model import build_model
from afterimage.latch_doors import CASES, build, layout_range, libraries, outcome_candidates
from scripts.latch_forks import rollout, to_tensor


def margin(pred, cand):
    """> 0 means the prediction looks jammed (closer to the jammed render on differing pixels)."""
    diff = np.any(cand[0] != cand[1], axis=-1)
    p = pred.astype(np.float64)[diff]
    return np.abs(p - cand[0][diff]).mean() - np.abs(p - cand[1][diff]).mean()


def choose(ml, mr):
    return 0 if ml < mr else 1


@torch.inference_mode()
def predict(model, layout):
    out = {}
    for case in CASES:
        eps = [build(layout, case, q) for q in ("send_left", "send_right")]
        inputs = np.stack([e.inputs for e in eps])
        actions = np.stack([e.actions for e in eps])
        state = model.initial(to_tensor(inputs[:, 0]))
        preds = {}
        st = state
        for t in range(len(actions[0])):
            if eps[0].visible[t]:
                st = model.condition(to_tensor(inputs[:, t]), st)
            st = model.transition(st, torch.from_numpy(actions[:, t].astype(np.int64)))
            if t + 1 == layout.outcome:
                preds = model.decode(st).clamp(0, 1).permute(0, 2, 3, 1).numpy() * 255
                break
        out[case] = (eps, preds)
    return out


def score_layout(model, layout, mean_imgs):
    rows = []
    for case, (eps, pf) in predict(model, layout).items():
        cl, cr = outcome_candidates(eps[0]), outcome_candidates(eps[1])
        pq = np.round(pf).astype(np.uint8)
        true = (eps[0].targets[layout.outcome], eps[1].targets[layout.outcome])
        reveal = eps[0].targets[layout.reveal]
        variants = {
            "quantized": (pq[0], pq[1], cl, cr),
            "float": (pf[0], pf[1], cl, cr),
            "true": (true[0], true[1], cl, cr),
            "same_left": (pq[0], pq[0], cl, cr),
            "reveal": (reveal, reveal, cl, cr),
            "mean": (mean_imgs[0], mean_imgs[1], cl, cr),
            "mirrored": (pq[1][:, ::-1], pq[0][:, ::-1], cr[:, :, ::-1], cl[:, :, ::-1]),
            "swapped": (pq[0], pq[1], cl[::-1], cr[::-1]),
        }
        row = dict(id=eps[0].id, layout=layout.seed, case=case.name, safe_bay=case.safe_bay)
        for name, (a, b, ca, cb) in variants.items():
            ml, mr = margin(a, ca), margin(b, cb)
            bay = choose(ml, mr)
            if name == "mirrored":
                bay = 1 - bay                      # mirrored left is the original right bay
            if name == "swapped":
                bay = choose(-ml, -mr)             # exchanging candidate order flips the margin sign
            row[f"{name}_left"], row[f"{name}_right"], row[f"{name}_bay"] = float(ml), float(mr), bay
        rows.append(row)
    return rows


def mean_outcomes(layouts):
    acc = [np.zeros((48, 64, 3)), np.zeros((48, 64, 3))]
    n = 0
    for layout in layouts:
        for case in CASES:
            for b, q in enumerate(("send_left", "send_right")):
                acc[b] += build(layout, case, q).targets[layout.outcome]
            n += 1
    return [a / n for a in acc]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/latch/s1729-tagged-c24/step-006000.pt"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dev-layouts", type=int, default=48)
    parser.add_argument("--calib-layouts", type=int, default=24)
    args = parser.parse_args()
    torch.set_num_threads(1)
    snap = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = build_model("tagged", snap.get("context", 24))
    model.load_state_dict(snap["model"])
    model.eval()
    train_lib, dev_lib = libraries()
    calib = layout_range(7_500_000, args.calib_layouts, train_lib)
    mean_imgs = mean_outcomes(layout_range(7_600_000, 24, train_lib))
    dev_rows = [r for l in layout_range(7_100_000, args.dev_layouts, dev_lib) for r in score_layout(model, l, mean_imgs)]
    cal_rows = [r for l in calib for r in score_layout(model, l, mean_imgs)]
    # Calibration: logistic regression of (right is safe) on (left margin - right margin), fit on separate layouts.
    x = torch.tensor([[r["float_left"] - r["float_right"]] for r in cal_rows], dtype=torch.float32)
    y = torch.tensor([float(r["safe_bay"]) for r in cal_rows])
    w = torch.zeros(1, requires_grad=True); b = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=200)
    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(x[:, 0] * w + b, y)
        loss.backward()
        return loss
    opt.step(closure)
    for r in dev_rows:
        r["calibrated_bay"] = int(float((r["float_left"] - r["float_right"]) * w.item() + b.item()) > 0)
    names = ["quantized", "float", "true", "same_left", "reveal", "mean", "mirrored", "swapped", "calibrated"]
    summary = {n: dict(correct=float(np.mean([r[f"{n}_bay"] == r["safe_bay"] for r in dev_rows])),
                       chose_left=float(np.mean([r[f"{n}_bay"] == 0 for r in dev_rows]))) for n in names}
    gap = np.array([r["float_right"] - r["float_left"] for r in dev_rows])
    summary["left_advantage_float"] = dict(min=float(gap.min()), median=float(np.median(gap)), max=float(gap.max()))
    summary["calibration"] = dict(weight=w.item(), bias=b.item(), layouts=f"7500000..+{args.calib_layouts - 1}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(dict(summary=summary, rows=dev_rows), indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
