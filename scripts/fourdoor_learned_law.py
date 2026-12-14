"""Summaries of learned 24 x 24 movement laws in the four-door filters.

    python -m scripts.fourdoor_learned_law --out docs/evidence/fourdoor-development/learned_law.json
"""
import argparse
import json
from pathlib import Path

import torch

from afterimage.fourdoor_models import PARITY, Filter


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    same = (PARITY[:, None] == PARITY[None, :]).float()
    out = {}
    for d in sorted(Path("runs/fourdoor/parity").glob("f?-learned-i*")):
        if not (d / "final.pt").exists():
            continue
        m = Filter("even", learned=True)
        m.load_state_dict(torch.load(d / "final.pt", weights_only=True)["model"])
        T = m.T().detach()
        mass = (T * same).sum(1)
        ent = -(T * T.clamp_min(1e-12).log()).sum(1)
        out[d.name] = dict(same_parity_mass_mean=float(mass.mean()), same_parity_mass_min=float(mass.min()),
                           row_entropy_mean=float(ent.mean()), uniform_entropy=float(torch.log(torch.tensor(24.0))),
                           even_law_entropy=float(torch.log(torch.tensor(12.0))))
    a.out.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
