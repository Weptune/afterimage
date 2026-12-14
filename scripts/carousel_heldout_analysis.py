"""What does a carousel classifier answer on (order, flash bay, photo bay) triples it never saw?

For each held-out episode, the predicted jammed door is compared with three candidates: the true
door, the door the cyclic rule gives for the opposite order, and the photographed door.

    python -m scripts.carousel_heldout_analysis CHECKPOINT [--layouts 8] [--identity fixed]
"""

import argparse
import collections
import json

import torch

from afterimage.carousel_doors import NAMES, cyclic_rule, layout_range, libraries
from afterimage.sequence_models import SequenceClassifier
from scripts.carousel_supervised import AUX, DEV_START, HOLDOUTS, evaluate


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint")
    p.add_argument("--layouts", type=int, default=8)
    p.add_argument("--identity", choices=("matched", "fixed"), default="fixed")
    a = p.parse_args()
    snap = torch.load(a.checkpoint, map_location="cpu", weights_only=True)
    heads = {"repair_bay": 3, "jammed": 3}
    if any(k.startswith("heads.order") for k in snap["model"]):
        heads.update(AUX)
    model = SequenceClassifier(heads, context=32)
    model.load_state_dict(snap["model"])
    model.eval()
    _, dev = libraries()
    rows = evaluate(model, layout_range(DEV_START, a.layouts, dev, a.identity), HOLDOUTS["two_triples"])
    counts = collections.Counter()
    for r in rows:
        if not r["held_out"]:
            continue
        k = NAMES.index(r["clue_id"])
        s, f, j = r["order"], r["fault_bay"], r["clue_bay"]
        pred = NAMES.index(r["model_jammed"])
        tags = [name for name, val in (("truth", cyclic_rule(s, f, (j, k))), ("opposite_order", cyclic_rule(-s, f, (j, k))),
                                         ("photo_door", k)) if pred == val] or ["other"]
        counts[f"order {s:+d}, flash {f}, photo bay {j}: {'+'.join(tags)}"] += 1
    print(json.dumps(dict(sorted(counts.items())), indent=1))


if __name__ == "__main__":
    main()
