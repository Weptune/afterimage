"""Why the three-door pixel world model chose bay 2: imagined outcome frames for every repair.

For the first decisive matched pair of the first development layout (deterministic choice), the model
conditions on the seen frames up to the reveal and imagines each of the three repairs. The figure
shows the imagined outcome next to the simulator's actual outcome for the same action, plus a 4x
magnification of the latch row. The summary reads the archived evaluation rows.

    python -m scripts.carousel_wm_diagnostics --checkpoint runs/carousel/wm/f0-tagged/step-006000.pt \\
        --rows runs/carousel/wm/f0-tagged/eval/rows.csv --out docs/evidence/carousel-folds-development/world_model
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from afterimage.carousel_doors import build, layout_range, libraries
from afterimage.carousel_pairs import opposite_pairs
from afterimage.door_world_model import build_model
from afterimage.splits import allocate
from scripts.carousel_world_model import QUERIES, imagine, repaired_margin


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--rows", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    a.out.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(open(a.rows)))
    m = np.array([json.loads(r["margins"]) for r in rows])
    rb = np.array([int(r["repair_bay"]) for r in rows])
    held = np.array([int(r["held_fold0"]) for r in rows])
    summary = dict(episodes=len(rows), episodes_correct=int(sum(int(r["repair_correct"]) for r in rows)),
                   choices={str(b): int((np.array([int(r["repair_choice"]) for r in rows]) == b).sum()) for b in range(3)},
                   any_positive_margin=int((m > 0).any(1).sum()), max_margin=float(m.max()),
                   mean_margin_by_bay=[float(x) for x in m.mean(0)],
                   true_bay_margin_above_mean_of_others=int((m[np.arange(len(m)), rb] > (m.sum(1) - m[np.arange(len(m)), rb]) / 2).sum()),
                   always_bay=[int((rb == b).sum()) for b in range(3)], held_episodes=int(held.sum()))
    snap = torch.load(a.checkpoint, map_location="cpu", weights_only=True)
    model = build_model(snap["variant"], snap.get("context", 32))
    model.load_state_dict(snap["model"])
    model.eval()
    _, dev = libraries()
    layout = layout_range(allocate("carousel/dev", 0), 1, dev, "fixed")[0]
    pair = next(pr for pr in opposite_pairs(layout.seed) if pr.decisive)
    fig, axes = plt.subplots(2, 6, figsize=(7.2, 2.2), gridspec_kw=dict(wspace=0.06, hspace=0.25))
    shown = []
    for r, case in enumerate((pair.a, pair.b)):
        for q in range(3):
            ep = build(layout, case, QUERIES[q])
            with torch.inference_mode():
                pred = imagine(model, ep, QUERIES[q])
            marg = repaired_margin(pred, layout, case, q, ep.poses[layout.outcome])
            real = ep.targets[layout.outcome]
            for k, (img, lab) in enumerate(((pred.astype(np.uint8), "imagined"), (real, "simulator"))):
                ax = axes[r, 2 * q + k]
                ax.imshow(img, interpolation="nearest")
                ax.set_xticks([]), ax.set_yticks([])
                if r == 0:
                    ax.set_title(f"repair bay {q + 1}\n{lab}", fontsize=7)
                if k == 0:
                    ax.text(1, 46, f"margin {marg:.0f}", fontsize=6, color="white")
            shown.append(dict(which="ab"[r], query=QUERIES[q], margin=marg, correct_bay=case.repair_bay))
        axes[r, 0].set_ylabel(f"history {'ab'[r]}\n(answer bay {case.repair_bay + 1})", fontsize=7)
    fig.savefig(a.out / "imagined_outcomes.pdf", bbox_inches="tight", dpi=300)
    fig.savefig(a.out / "imagined_outcomes.png", bbox_inches="tight", dpi=200)
    summary["figure"] = dict(layout=layout.seed, pair=pair.id, panels=shown)
    (a.out / "diagnostics.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
