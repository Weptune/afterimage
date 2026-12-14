"""Targeted edits of the retained relation in the four-door filter (parity task), vectorized.

The causal boundary is the belief about the arrangement at the flash, just before the first
photograph. For each matched development pair (identical later frames), perception runs on both
members; the recipient's belief at the boundary is replaced and the rest of the model runs unchanged:

  identity           recipient keeps its own belief (must reproduce the unedited answer)
  same_parity_donor  q (probability of the even class) from a same-parity donor with another early view
  swap_parity        q from the opposite-parity donor of the pair
  flip_q             q -> 1 - q
  orth_noise         a random vector with the same Euclidean norm as the flip_q edit, orthogonal to the
                     parity contrast and to the all-ones vector (q unchanged), clipped and renormalized
  swap_full          the whole 24-arrangement belief from the donor (upper bound)
  pairs_only         the belief projected onto its single-door and pairwise tables

    python -m scripts.fourdoor_interventions --runs runs/fourdoor/parity/f*-filter-i1 --out docs/evidence/fourdoor-development/interventions
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from afterimage.fourdoor_models import EVENTS, PARITY, PERMS, Filter, ipf, perm_logprob


def finish(p, prior, n_photos=2):
    like = torch.ones_like(prior)
    for i in range(n_photos):
        pj = F.softmax(p["marks"][i], -1)
        qk = F.softmax(p["photos"][i], -1)
        like = like * sum(pj[:, j:j + 1] * qk[:, PERMS[:, j]] for j in range(4))
    post = prior * like
    post = post / post.sum(-1, keepdim=True).clamp_min(1e-12)
    pf = F.softmax(p["flash"], -1)
    jam = torch.stack([(post * sum(pf[:, f:f + 1] * (PERMS[:, f] == i).float() for f in range(4))).sum(-1) for i in range(4)], -1)
    now = perm_logprob(p["now"]).exp()
    rep = torch.stack([(now * sum(jam[:, i:i + 1] * (PERMS[:, b] == i).float() for i in range(4))).sum(-1) for b in range(4)], -1)
    return rep.argmax(1)


def from_q(q):
    return torch.where(PARITY == 0, q / 12, (1 - q) / 12)


def take(d, idx):
    return {k: (v[idx] if not isinstance(v, list) else [t[idx] for t in v]) for k, v in d.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", nargs="+", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    a.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for run in a.runs:
        cfg = json.loads((run / "manifest.json").read_text())["config"]
        dev = Path(cfg["dev"])
        model = Filter(cfg["law"], learned=cfg["model"] == "learned")
        model.load_state_dict(torch.load(run / "final.pt", weights_only=True)["model"])
        model.eval()
        eps = list(csv.DictReader(open(dev / "episodes.csv")))
        frames = np.load(dev / "frames.npy", mmap_mode="r")
        parts = []
        with torch.inference_mode():
            for s in range(0, len(eps), 256):
                x = torch.from_numpy(np.asarray(frames[s:s + 256]))
                parts.append(model.perception({k: x[:, i] for i, k in enumerate(EVENTS)}))
            pp = {k: (torch.cat([d[k] for d in parts]) if not isinstance(parts[0][k], list)
                      else [torch.cat([d[k][i] for d in parts]) for i in range(len(parts[0][k]))]) for k in parts[0]}
            prior = perm_logprob(pp["view"]).exp() @ model.T()
        q = (prior * (PARITY == 0).float()).sum(-1, keepdim=True)
        by_pair = defaultdict(dict)
        for e in eps:
            by_pair[e["pair"]][e["which"]] = e
        same = {}
        for m in by_pair.values():
            if m["a"]["kind"] == "same_parity":
                same[(m["a"]["layout"], m["a"]["fault"], m["a"]["photo_bays"], m["a"]["early"])] = int(m["b"]["episode"])
        rec, don, sdon, truth, dans = [], [], [], [], []
        for m in by_pair.values():
            if m["a"]["kind"] != "opposite":
                continue
            sd = same.get((m["a"]["layout"], m["a"]["fault"], m["a"]["photo_bays"], m["a"]["early"]))
            for r_, d_ in (("a", "b"), ("b", "a")):
                rec.append(int(m[r_]["episode"])); don.append(int(m[d_]["episode"]))
                sdon.append(sd if (sd is not None and r_ == "a") else -1)
                truth.append(int(m[r_]["repair"])); dans.append(int(m[d_]["repair"]))
        rec, don, sdon, truth, dans = map(torch.tensor, (rec, don, sdon, truth, dans))
        sub = take(pp, rec)
        P = prior[rec]
        rng = np.random.default_rng(int(cfg["init_seed"]))
        flip = from_q(1 - q[rec])
        delta_norm = (flip - P).norm(dim=1, keepdim=True)
        v = torch.tensor(rng.normal(size=tuple(P.shape)), dtype=P.dtype)
        for basis in (torch.ones(24), (1 - 2 * PARITY).float()):
            bb = basis / basis.norm()
            v = v - (v @ bb)[:, None] * bb
        v = v / v.norm(dim=1, keepdim=True) * delta_norm
        orth = (P + v).clamp_min(0)
        orth = orth / orth.sum(1, keepdim=True)
        edits = dict(identity=P, swap_parity=from_q(q[don]), flip_q=flip, orth_noise=orth, swap_full=prior[don], pairs_only=ipf(P, 2))
        with torch.inference_mode():
            base = finish(sub, P)
            outs = {k: finish(sub, e) for k, e in edits.items()}
            has = sdon >= 0
            out_same = finish(take(sub, has), from_q(q[sdon[has]]))
        for name, o in outs.items():
            rows.append(dict(run=str(run), fold=cfg["fold"], init=cfg["init_seed"], edit=name, recipients=len(o),
                             to_donor=int((o == dans).sum()), unchanged=int((o == base).sum()), correct=int((o == truth).sum())))
        rows.append(dict(run=str(run), fold=cfg["fold"], init=cfg["init_seed"], edit="same_parity_donor", recipients=int(has.sum()),
                         to_donor=int((out_same == dans[has]).sum()), unchanged=int((out_same == base[has]).sum()),
                         correct=int((out_same == truth[has]).sum())))
        print(run, flush=True)
    with open(a.out / "rows.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    agg = defaultdict(lambda: [0, 0, 0, 0])
    for r in rows:
        g = agg[r["edit"]]
        g[0] += r["to_donor"]; g[1] += r["unchanged"]; g[2] += r["correct"]; g[3] += r["recipients"]
    lines = ["| Edit at the boundary | Recipients | Answer = donor's (= the alternative) | Unchanged | Correct for recipient |", "|---|---|---|---|---|"]
    for k in ("identity", "same_parity_donor", "swap_parity", "flip_q", "orth_noise", "swap_full", "pairs_only"):
        g = agg[k]
        lines.append(f"| {k} | {g[3]} | {g[0]} | {g[1]} | {g[2]} |")
    (a.out / "table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
