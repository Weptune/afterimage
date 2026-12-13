"""Held-out next-frame error of a latch world model, overall and on the task-relevant pixels."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from afterimage.door_world_model import build_model, door_losses
from afterimage.latch_doors import CASES, Scene, build, layout_range, libraries, outcome_candidates, render, scene_at

DEV_START = 7_100_000


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--layouts", type=int, default=16)
    args = parser.parse_args()
    torch.set_num_threads(1)
    snap = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = build_model(snap["variant"], snap.get("context", 16))
    model.load_state_dict(snap["model"])
    model.eval()
    _, library = libraries()
    full, outcome_region, sign_region = [], [], []
    for layout in layout_range(DEV_START, args.layouts, library):
        eps = [build(layout, c, q) for c in CASES for q in ("send_left", "send_right")]
        targets = torch.from_numpy(np.stack([e.targets for e in eps]))
        with torch.inference_mode():
            # Inputs are clean targets on visible steps only; door_losses never conditions on dark frames.
            rec, pred, kept = door_losses(model, targets, torch.from_numpy(np.stack([e.actions for e in eps])).long(),
                                          list(eps[0].visible), train_conf_loss=False,
                                          keep_predictions={layout.outcome, layout.reveal + 1})
        full.append(float(pred))
        po = kept[layout.outcome].permute(0, 2, 3, 1).numpy() * 255
        pr = kept[layout.reveal + 1].permute(0, 2, 3, 1).numpy() * 255
        for i, e in enumerate(eps):
            cand = outcome_candidates(e)
            m = np.any(cand[0] != cand[1], axis=-1)
            outcome_region.append(float(np.abs(po[i][m] - e.targets[layout.outcome][m]).mean() / 255))
            # Is the predicted frame after the reveal closer to signs-visible or to shutters-closed?
            t = layout.reveal + 1
            true = e.targets[t]
            sc = scene_at(layout, e.case, e.query, t)
            closed = render(layout, e.case, Scene(sc.door_order, sc.door_open, True, sc.latch, sc.spark, sc.panel, sc.cart),
                            e.poses[t])
            s = np.any(true != closed, axis=-1)
            sign_region.append(float(np.abs(pr[i][s] - true[s]).mean() < np.abs(pr[i][s] - closed[s]).mean()))
    out = dict(checkpoint=str(args.checkpoint), layouts=args.layouts, mean_prediction_l1=float(np.mean(full)),
               outcome_region_l1=float(np.mean(outcome_region)), signs_rendered_after_reveal=float(np.mean(sign_region)))
    args.out.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
