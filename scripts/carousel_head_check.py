"""Per-head development accuracy of a saved carousel classifier.

Reports the repair bay, the jammed door and, when present, the privileged component heads
(order, flash bay, photo bay, photographed door) on development layouts 7,300,000+.

    python -m scripts.carousel_head_check CHECKPOINT [--layouts 6] [--identity matched|fixed]
"""

import argparse
import json

import numpy as np
import torch

from afterimage.carousel_doors import layout_range, libraries
from afterimage.sequence_models import SequenceClassifier
from scripts.carousel_supervised import AUX, DEV_START, dev_episodes, tensors


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint")
    p.add_argument("--layouts", type=int, default=6)
    p.add_argument("--identity", choices=("matched", "fixed"), default="matched")
    a = p.parse_args()
    snap = torch.load(a.checkpoint, map_location="cpu", weights_only=True)
    heads = {"repair_bay": 3, "jammed": 3}
    if any(k.startswith("heads.order") for k in snap["model"]):
        heads.update(AUX)
    model = SequenceClassifier(heads, context=32)
    model.load_state_dict(snap["model"])
    model.eval()
    _, dev = libraries()
    acc = {}
    with torch.no_grad():
        for layout in layout_range(DEV_START, a.layouts, dev, a.identity):
            eps = dev_episodes(layout)
            f, act, v, y = tensors(eps)
            out = model(f, act, v, layout.reveal)
            for i, k in enumerate(["repair_bay", "jammed", *AUX]):
                if k in out:
                    acc.setdefault(k, []).append(float((out[k].argmax(1) == y[:, i]).float().mean()))
    print(json.dumps({k: round(float(np.mean(v)), 3) for k, v in acc.items()}))


if __name__ == "__main__":
    main()
