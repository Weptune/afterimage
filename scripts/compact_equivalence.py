"""Check the one-number memory against the six-arrangement filter on real perception traces.

    python -m scripts.compact_equivalence --runs RUN ... --out docs/evidence/carousel-folds-development/compact_equivalence.json
"""
import argparse
import json
from pathlib import Path

import torch

from afterimage.carousel_doors import Layout, libraries
from afterimage.carousel_pairs import audit, opposite_pairs
from afterimage.compact import solve3_scalar
from afterimage.hypothesis_model import Structured, solve
from afterimage.splits import allocate
from scripts.carousel_structured import episode_events


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", type=Path)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    _, dev = libraries()
    evs = []
    for i in range(24):
        lay = Layout.from_seed(allocate("carousel/dev", i), dev, timing=(0, 1), identity="fixed")
        for pair in opposite_pairs(lay.seed):
            _, (ea, eb) = audit(lay, pair)
            evs += [episode_events(ea), episode_events(eb)]
    ev = {k: torch.cat([e[k] for e in evs]) for k in evs[0]}
    out = []
    for run in a.runs:
        m = Structured()
        snap = torch.load(run / "final.pt", map_location="cpu", weights_only=True)
        m.load_state_dict(snap["model"] if "model" in snap else snap)
        with torch.inference_mode():
            pp = m.perception(ev)
            full, jf = solve(pp, "joint")
            comp, jc = solve3_scalar(pp)
        out.append(dict(run=str(run), episodes=int(full.shape[0]), max_abs_repair_prob_diff=float((full.exp() - comp.exp()).abs().max()),
                        max_abs_jammed_prob_diff=float((jf.exp() - jc.exp()).abs().max()),
                        argmax_disagreements=int((full.argmax(1) != comp.argmax(1)).sum()), memory_floats_full=6, memory_floats_compact=1))
        print(out[-1])
    a.out.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
