"""Figure: inside the structured carousel model on a held-out opposite-order pair.

Selection rule (deterministic): the fold-2 structured model with initialization seed 1
(runs/carousel/structured/f2-structured-i1), the first carousel/dev layout, and that layout's first
decisive opposite pair whose bays {f, j} = {1, 2} (held out for fold 2, so this model never trained
on the combination). For each branch the figure shows the camera input at the carousel view (the
only frames that differ) and the model's own beliefs, computed by its learned perception and the
exact filter: over arrangements at the carousel view, after the unseen turn (identical per-door
odds in both branches), after the photograph, and over repair bays.

    python -m scripts.figure_filter --out docs/evidence/carousel-folds-development/filter_pair.png
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.nn import functional as F

from afterimage.carousel_doors import NAMES, build, layout_range, libraries
from afterimage.carousel_pairs import opposite_pairs
from afterimage.hypothesis_model import PERMS, ROT, Structured, perm_logprob
from afterimage.splits import allocate
from scripts.carousel_structured import episode_events

RUN = Path("runs/carousel/structured/f2-structured-i1/final.pt")


def beliefs(model, ev):
    p = model.perception(ev)
    before = perm_logprob(p["view"]).exp()
    at_fault = torch.einsum("ba,atc->bc", before, ROT) / 3.0
    p_j, q_k = F.softmax(p["mark"], -1), F.softmax(p["photo"], -1)
    like = sum(p_j[:, j:j + 1] * q_k[:, PERMS[:, j]] for j in range(3))
    post = at_fault * like
    post = post / post.sum(-1, keepdim=True)
    marg = lambda d: torch.stack([sum(d[:, a] for a in range(6) if PERMS[a, b] == i) for b in range(3) for i in range(3)], -1).view(-1, 3, 3)
    rep = model(ev)["repair_bay"].exp()
    jam = model(ev)["jammed"].exp()
    return dict(before=before[0], at_fault=at_fault[0], post=post[0], marg_at_fault=marg(at_fault)[0], rep=rep[0], jam=jam[0])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    model = Structured()
    model.load_state_dict(torch.load(RUN, map_location="cpu", weights_only=True)["model"])
    model.eval()
    _, dev = libraries()
    seed = allocate("carousel/dev", 0)
    layout = layout_range(seed, 1, dev, "fixed")[0]
    pair = next(pr for pr in opposite_pairs(seed) if pr.decisive and {pr.fault_bay, pr.clue_bay} == {1, 2})
    labels = ["".join(NAMES[i] for i in perm) for perm in PERMS.tolist()]
    fig = plt.figure(figsize=(13, 5.6))
    gs = fig.add_gridspec(2, 5, width_ratios=[1.25, 1, 1, 1, 0.8], hspace=0.55, wspace=0.35)
    for row, case in enumerate((pair.a, pair.b)):
        ep = build(layout, case, "repair_0")
        with torch.no_grad():
            b = beliefs(model, episode_events(ep))
        ax = fig.add_subplot(gs[row, 0])
        ax.imshow(ep.inputs[layout.view]); ax.set_xticks([]); ax.set_yticks([])
        order = "A→B→C" if case.order > 0 else "A→C→B"
        ax.set_title(f"carousel view (camera input)\norder {order}", fontsize=9)
        for col, (key, title) in enumerate((("before", "belief: arrangement\nat the carousel view"),
                                            ("at_fault", "after the unseen turn\n(each door 1/3 at every bay)"),
                                            ("post", f"after the photograph\n(bay {pair.clue_bay} held {NAMES[pair.clue_id]})")), start=1):
            ax = fig.add_subplot(gs[row, col])
            ax.bar(range(6), b[key].numpy(), color="#4c72b0")
            ax.set_xticks(range(6)); ax.set_xticklabels(labels, fontsize=7, rotation=45)
            ax.set_ylim(0, 1.05); ax.tick_params(labelsize=7)
            ax.set_title(title, fontsize=8)
        ax = fig.add_subplot(gs[row, 4])
        bars = ax.bar(range(3), b["rep"].numpy(), color="#dd8452")
        bars[case.repair_bay].set_edgecolor("black"); bars[case.repair_bay].set_linewidth(2)
        ax.set_xticks(range(3)); ax.set_xticklabels([f"bay {i}" for i in range(3)], fontsize=7)
        ax.set_ylim(0, 1.05); ax.tick_params(labelsize=7)
        ax.set_title(f"repair choice\n(jammed {NAMES[case.jammed]}; outlined = correct)", fontsize=8)
        assert np.allclose(b["marg_at_fault"].numpy(), 1 / 3, atol=0.02)
    fig.suptitle(f"Inside the structured model on a held-out pair (fold 2 model, layout {seed}, flash at bay {pair.fault_bay}). "
                 "Beliefs are the model's own; frames are its inputs.", fontsize=9)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=150, bbox_inches="tight")
    print(pair.id)


if __name__ == "__main__":
    main()
