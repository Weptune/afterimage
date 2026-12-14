"""Pools, training and matched evaluation for image models on the four-door parity task.

    # training pool (event frames only), stream 0
    python -m scripts.fourdoor_structured pool --n 12000 --stream 0 --out runs/fourdoor/pools/parity-s0
    # matched development pairs (24 layouts, all four timings), shared by every model
    python -m scripts.fourdoor_structured devset --out runs/fourdoor/dev/parity-v1
    # train and evaluate
    python -m scripts.fourdoor_structured train --pool runs/fourdoor/pools/parity-s0 --dev runs/fourdoor/dev/parity-v1 \\
        --model filter --fold 0 --init-seed 1 --out runs/fourdoor/parity/f0-filter-i1
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import time
from itertools import permutations
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from afterimage import fourdoor as fd
from afterimage.fourdoor_models import EVENTS, BaySet, Filter, Unstructured, event_steps
from afterimage.fourdoor_tasks import parity_held, parity_pair
from afterimage.splits import allocate
from scripts.carousel_matched_eval import git_commit, sha256

TIMINGS = ((0, 1), (0, 2), (1, 1), (1, 2))
ALL = fd.ALL


def events_of(ep):
    s = event_steps(ep.timeline)
    return np.stack([ep.inputs[s[k]] for k in EVENTS])


def make_pool(a):
    a.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng([a.stream, 4404])
    frames = np.lib.format.open_memmap(a.out / "frames.npy", "w+", np.uint8, (a.n, len(EVENTS), fd.H, fd.W, 3))
    meta = []
    law = fd.EVEN if a.law == "even" else fd.ALL
    began = time.perf_counter()
    for i in range(a.n):
        seed = allocate("fourdoor/train", i, stream=a.stream)
        lay = fd.Layout.from_seed(seed, timing=TIMINGS[i % 4])
        e = ALL[rng.integers(24)]
        g = law[rng.integers(len(law))]
        f = int(rng.integers(4))
        j, l = [int(x) for x in rng.permutation([b for b in range(4) if b != f])[:2]]
        now = ALL[rng.integers(24)]
        case = fd.Case(e, fd.moves_for(g, "swap", fd.HIDDEN), f, (j, l), now, True, "parity")
        ep = fd.build(lay, case, case.repair_bay)
        frames[i] = events_of(ep)
        meta.append(dict(seed=seed, timing=TIMINGS[i % 4], early=e, g=g, fault=f, photo_bays=(j, l),
                         photo_ids=[k for _, k in case.photos], now=now, jammed=case.jammed, repair=case.repair_bay))
    frames.flush()
    (a.out / "meta.json").write_text(json.dumps(dict(stream=a.stream, law=a.law, n=a.n, episodes=meta,
                                                     frames_sha256=sha256(a.out / "frames.npy"))))
    print(f"pool {a.n} episodes in {time.perf_counter() - began:.0f}s")


def dev_pairs(rng):
    """Per layout: every (fault, ordered photo pair) with three pair kinds."""
    out = []
    for f in range(4):
        for j, l in permutations([b for b in range(4) if b != f], 2):
            k, m = [int(x) for x in rng.permutation(4)[:2]]
            now = ALL[rng.integers(24)]
            photos = ((j, k), (l, m))
            ea = ALL[rng.integers(24)]
            opp = [x for x in ALL if fd.parity(x) != fd.parity(ea)]
            eb = opp[rng.integers(len(opp))]
            b1, b2 = sorted(rng.permutation(4)[:2])
            em = list(ea)
            em[b1], em[b2] = em[b2], em[b1]                     # minimal visual difference: one exchange
            same = [x for x in ALL if fd.parity(x) == fd.parity(ea) and x != ea]
            ec = same[rng.integers(len(same))]
            for kind, eb_ in (("opposite", eb), ("opposite_minimal", tuple(em)), ("same_parity", ec)):
                out.append((kind, ea, eb_, f, photos, now))
    return out


def make_devset(a):
    a.out.mkdir(parents=True, exist_ok=True)
    rows, frames = [], []
    began = time.perf_counter()
    for i in range(a.layouts):
        lay = fd.Layout.from_seed(allocate("fourdoor/dev", i), timing=TIMINGS[i % 4])
        rng = np.random.default_rng([lay.seed, 77])
        for pi, (kind, ea, eb, f, photos, now) in enumerate(dev_pairs(rng)):
            group = parity_pair(ea, eb, f, photos, now)
            eps = [fd.build(lay, c, c.repair_bay) for c in group.cases]
            tl = eps[0].timeline
            assert np.array_equal(eps[0].inputs[tl.shutter:tl.decision + 1], eps[1].inputs[tl.shutter:tl.decision + 1])
            assert (kind == "same_parity") != group.decisive
            for which, (c, ep) in enumerate(zip(group.cases, eps)):
                frames.append(events_of(ep))
                rows.append(dict(episode=len(rows), pair=f"{lay.seed}-{pi}", kind=kind, which="ab"[which], layout=lay.seed,
                                 wait=lay.wait, dark=lay.dark, early="".join(map(str, c.early)), parity=fd.parity(c.early),
                                 fault=f, photo_bays=f"{photos[0][0]}{photos[1][0]}", photo_ids=f"{photos[0][1]}{photos[1][1]}",
                                 now="".join(map(str, now)), jammed=c.jammed, repair=c.repair_bay,
                                 decisive=int(group.decisive), case=c.id))
    np.save(a.out / "frames.npy", np.stack(frames))
    with open(a.out / "episodes.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (a.out / "manifest.json").write_text(json.dumps(dict(layouts=[allocate("fourdoor/dev", i) for i in range(a.layouts)],
                                                         frames_sha256=sha256(a.out / "frames.npy"), code_commit=git_commit()), indent=1))
    print(f"devset {len(rows)} episodes in {time.perf_counter() - began:.0f}s")


class Pool:
    def __init__(self, path, fold):
        meta = json.loads((path / "meta.json").read_text())
        self.frames = np.load(path / "frames.npy", mmap_mode="r")
        self.eps = meta["episodes"]
        self.sha = meta["frames_sha256"]
        self.keep = np.array([i for i, e in enumerate(self.eps)
                              if fold is None or not parity_held(fold, e["fault"], *e["photo_bays"])])
        self.y = np.array([e["repair"] for e in self.eps])
        self.labels = dict(view=np.array([e["early"] for e in self.eps]), now=np.array([e["now"] for e in self.eps]),
                           photo_ids=np.array([e["photo_ids"] for e in self.eps]),
                           photo_bays=np.array([e["photo_bays"] for e in self.eps]), flash=np.array([e["fault"] for e in self.eps]))

    def batch(self, rng, n, labels=False):
        idx = np.sort(rng.choice(self.keep, n, replace=False))
        x = torch.from_numpy(np.asarray(self.frames[idx]))
        ev = {k: x[:, i] for i, k in enumerate(EVENTS)}
        if labels:
            return ev, torch.from_numpy(self.y[idx]).long(), {k: torch.from_numpy(v[idx]).long() for k, v in self.labels.items()}
        return ev, torch.from_numpy(self.y[idx]).long()


def build_model(kind, law):
    if kind == "filter":
        return Filter(law)
    if kind == "learned":
        return Filter(law, learned=True)
    if kind == "unstructured":
        return Unstructured()
    if kind == "bayset":
        return BaySet()
    raise ValueError(kind)


MEMORIES = {"filter": ("joint", "parity", "pairs", "marginal", "commit"),
            "learned": ("joint", "parity", "pairs", "marginal", "commit")}


def evaluate(model, kind, dev, fold):
    eps = list(csv.DictReader(open(dev / "episodes.csv")))
    frames = np.load(dev / "frames.npy", mmap_mode="r")
    rows = []
    for mem in MEMORIES.get(kind, ("none",)):
        for s in range(0, len(eps), 256):
            x = torch.from_numpy(np.array(frames[s:s + 256], copy=True))
            ev = {k: x[:, i] for i, k in enumerate(EVENTS)}
            with torch.inference_mode():
                out = model(ev, None if mem == "none" else mem)
            pr = out["repair_bay"].exp().double()
            pr = (pr / pr.sum(1, keepdim=True)).numpy()
            for i, e in enumerate(eps[s:s + 256]):
                r = dict(e)
                r.update(readout=f"{kind}:{mem}", held=int(parity_held(fold, int(e["fault"]), int(e["photo_bays"][0]), int(e["photo_bays"][1]))),
                         p_repair=json.dumps([float(v) for v in pr[i]]), choice=int(pr[i].argmax()))
                r["correct"] = int(r["choice"] == int(e["repair"]))
                rows.append(r)
    return rows


def score(rows):
    from collections import defaultdict
    by = defaultdict(dict)
    for r in rows:
        by[(r["readout"], r["pair"], r["kind"], r["held"])][r["which"]] = int(r["correct"])
    agg = defaultdict(lambda: [0, 0, 0, 0])
    for (ro, pair, kind, held), m in by.items():
        k = f"{ro} {kind} {'held' if int(held) else 'seen'}"
        agg[k][0] += m["a"] and m["b"]
        agg[k][1] += 1
        agg[k][2] += m["a"] + m["b"]
        agg[k][3] += 2
    return {k: dict(pairs_ok=v[0], pairs=v[1], episodes_ok=v[2], episodes=v[3]) for k, v in sorted(agg.items())}


def train(a):
    a.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    pool = Pool(a.pool, a.fold)
    torch.manual_seed(a.init_seed)
    model = build_model(a.model, a.law)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    rng = np.random.default_rng([a.order_seed, 2027])
    hist, began = [], time.perf_counter()
    for step in range(1, a.updates + 1):
        if a.perception_labels:
            ev, y, lab = pool.batch(rng, a.batch, labels=True)
        else:
            ev, y = pool.batch(rng, a.batch)
        out = model(ev)
        loss = F.nll_loss(out["repair_bay"], y)
        if a.perception_labels:
            pp = model.perception(ev)
            loss = loss + F.cross_entropy(pp["view"].flatten(0, 1), lab["view"].flatten()) \
                + F.cross_entropy(pp["now"].flatten(0, 1), lab["now"].flatten()) + F.cross_entropy(pp["flash"], lab["flash"]) \
                + sum(F.cross_entropy(pp["photos"][i], lab["photo_ids"][:, i]) + F.cross_entropy(pp["marks"][i], lab["photo_bays"][:, i])
                      for i in range(2))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        hist.append(dict(step=step, loss=float(loss), acc=float((out["repair_bay"].argmax(1) == y).float().mean())))
        if step % 250 == 0:
            r = hist[-250:]
            print(step, f"loss={np.mean([x['loss'] for x in r]):.3f} acc={np.mean([x['acc'] for x in r]):.3f}", flush=True)
    wall = time.perf_counter() - began
    torch.save(dict(model=model.state_dict(), config=vars(a) | dict(out=str(a.out), pool=str(a.pool), dev=str(a.dev))), a.out / "final.pt")
    model.eval()
    rows = evaluate(model, a.model, a.dev, a.fold)
    with gzip.open(a.out / "rows.csv.gz", "wt", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    s = score(rows)
    (a.out / "summary.json").write_text(json.dumps(s, indent=1))
    (a.out / "history.json").write_text(json.dumps(hist))
    man = dict(code_commit=git_commit(), predictions_commit=a.predictions_commit,
               config=vars(a) | dict(out=str(a.out), pool=str(a.pool), dev=str(a.dev)),
               pool_frames_sha256=pool.sha, dev_manifest=json.loads((a.dev / "manifest.json").read_text()),
               parameters=sum(p.numel() for p in model.parameters()), wall_seconds=wall,
               checkpoint_sha256=sha256(a.out / "final.pt"), rows_sha256=sha256(a.out / "rows.csv.gz"),
               supplied="event frame times; crop boxes from renderer geometry" + ("; perception labels (privileged)" if a.perception_labels else ""),
               hard_coded="24 arrangements, movement law (unless learned), Bayesian combination" if a.model in ("filter", "learned") else "none beyond perception")
    (a.out / "manifest.json").write_text(json.dumps(man, indent=1, default=str))
    for k, v in s.items():
        if "opposite " in k or k.endswith("opposite held") or "opposite seen" in k:
            print(k, f"{v['pairs_ok']}/{v['pairs']}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("pool")
    q.add_argument("--n", type=int, default=12000)
    q.add_argument("--stream", type=int, default=0)
    q.add_argument("--law", default="even")
    q.add_argument("--out", type=Path, required=True)
    q = sub.add_parser("devset")
    q.add_argument("--layouts", type=int, default=24)
    q.add_argument("--out", type=Path, required=True)
    q = sub.add_parser("train")
    q.add_argument("--pool", type=Path, required=True)
    q.add_argument("--dev", type=Path, required=True)
    q.add_argument("--model", choices=("filter", "learned", "unstructured", "bayset"), required=True)
    q.add_argument("--law", default="even")
    q.add_argument("--fold", type=int, required=True)
    q.add_argument("--init-seed", type=int, required=True)
    q.add_argument("--order-seed", type=int, default=0)
    q.add_argument("--updates", type=int, default=3000)
    q.add_argument("--batch", type=int, default=16)
    q.add_argument("--lr", type=float, default=1e-3)
    q.add_argument("--perception-labels", action="store_true",
                   help="also supervise perception with identities per bay, photo identities and bays, flash bay (privileged)")
    q.add_argument("--predictions-commit", default="")
    q.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    {"pool": make_pool, "devset": make_devset, "train": train}[a.cmd](a)


if __name__ == "__main__":
    main()
