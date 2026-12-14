"""Assistance ladder, first rung: the four-door filter without supplied event times.

The supplied-time filter is told which frame is the board, early view, flash, each photograph and
the reveal. Here a small scorer per event type looks at every frame the camera saw up to the reveal
(frames with the sensor off are excluded using the sensor flag, which every learner receives) and
forms a softmax-weighted frame for that event. Crop boxes, the hypothesis space and the combination
are unchanged. Trained from the repair decision only, same optimizer and batch as the filter. The
comparison model is the supplied-time filter trained on the same reduced pool.

    python -m scripts.fourdoor_learned_time pool --n 4000 --stream 1 --out runs/fourdoor/pools/parity-full-s1
    python -m scripts.fourdoor_learned_time devset --layouts 8 --out runs/fourdoor/dev/parity-full-v1
    python -m scripts.fourdoor_learned_time train --time learned --fold 0 --init-seed 1 --out runs/fourdoor/time/f0-learned-time-i1
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from afterimage import fourdoor as fd
from afterimage.fourdoor_models import EVENTS, Filter, event_steps, solve
from afterimage.fourdoor_tasks import parity_held, parity_pair
from afterimage.splits import allocate
from scripts.carousel_matched_eval import git_commit, sha256
from scripts.fourdoor_structured import TIMINGS, dev_pairs, score

T_MAX = 34


def pad(ep):
    x = np.zeros((T_MAX, fd.H, fd.W, 3), np.uint8)
    v = np.zeros(T_MAX, bool)
    n = ep.inputs.shape[0]
    x[:n] = ep.inputs
    v[:n] = ep.visible
    v[ep.timeline.reveal + 1:] = False          # selection may use frames up to the reveal only
    return x, v


def make_pool(a):
    a.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng([a.stream, 4405])
    frames = np.lib.format.open_memmap(a.out / "frames.npy", "w+", np.uint8, (a.n, T_MAX, fd.H, fd.W, 3))
    vis = np.zeros((a.n, T_MAX), bool)
    meta = []
    for i in range(a.n):
        seed = allocate("fourdoor/train", i, stream=a.stream)
        lay = fd.Layout.from_seed(seed, timing=TIMINGS[i % 4])
        e = fd.ALL[rng.integers(24)]
        g = fd.EVEN[rng.integers(12)]
        f = int(rng.integers(4))
        j, l = [int(x) for x in rng.permutation([b for b in range(4) if b != f])[:2]]
        now = fd.ALL[rng.integers(24)]
        case = fd.Case(e, fd.moves_for(g, "swap", fd.HIDDEN), f, (j, l), now, True, "parity")
        ep = fd.build(lay, case, case.repair_bay)
        frames[i], vis[i] = pad(ep)
        meta.append(dict(seed=seed, timing=TIMINGS[i % 4], fault=f, photo_bays=(j, l), repair=case.repair_bay,
                         steps=event_steps(ep.timeline)))
    frames.flush()
    np.save(a.out / "visible.npy", vis)
    (a.out / "meta.json").write_text(json.dumps(dict(stream=a.stream, n=a.n, episodes=meta, frames_sha256=sha256(a.out / "frames.npy"))))


def make_devset(a):
    a.out.mkdir(parents=True, exist_ok=True)
    rows, frames, vis = [], [], []
    for i in range(a.layouts):
        lay = fd.Layout.from_seed(allocate("fourdoor/dev", i), timing=TIMINGS[i % 4])
        rng = np.random.default_rng([lay.seed, 77])
        for pi, (kind, ea, eb, f, photos, now) in enumerate(dev_pairs(rng)):
            if kind == "same_parity":
                continue
            group = parity_pair(ea, eb, f, photos, now)
            for which, c in enumerate(group.cases):
                ep = fd.build(lay, c, c.repair_bay)
                x, v = pad(ep)
                frames.append(x)
                vis.append(v)
                rows.append(dict(episode=len(rows), pair=f"{lay.seed}-{pi}", kind=kind, which="ab"[which], layout=lay.seed,
                                 fault=f, photo_bays=f"{photos[0][0]}{photos[1][0]}", repair=c.repair_bay,
                                 steps=json.dumps(event_steps(ep.timeline))))
    np.save(a.out / "frames.npy", np.stack(frames))
    np.save(a.out / "visible.npy", np.stack(vis))
    with open(a.out / "episodes.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (a.out / "manifest.json").write_text(json.dumps(dict(layouts=[allocate("fourdoor/dev", i) for i in range(a.layouts)],
                                                         frames_sha256=sha256(a.out / "frames.npy")), indent=1))


class TimeSelector(nn.Module):
    """Causal event slots: a frame encoder feeds a GRU that runs forward over the frames (sensor-off
    frames are zero images, as the camera delivers them); a linear layer scores every frame for each
    event type; softmax over visible frames gives a weighted frame (float, 0..255). The GRU lets the
    scorer tell a first photograph from a second one without being told any frame index."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(3, 8, 3, stride=2, padding=1), nn.SiLU(), nn.Conv2d(8, 16, 3, stride=2, padding=1),
                                 nn.SiLU(), nn.AdaptiveAvgPool2d((3, 4)), nn.Flatten(), nn.Linear(192, 64), nn.SiLU())
        self.gru = nn.GRU(65, 64, batch_first=True)
        self.head = nn.Linear(64, len(EVENTS))

    def forward(self, frames, visible):
        B, T = frames.shape[:2]
        x = frames.flatten(0, 1).permute(0, 3, 1, 2).float() / 255.0
        h = torch.cat([self.net(x).view(B, T, 64), visible[..., None].float()], -1)
        s = self.head(self.gru(h)[0])
        s = s.masked_fill(~visible[..., None], -1e9)
        w = F.softmax(s, 1)                                                 # (B, T, E)
        out = torch.einsum("bte,bthwc->ebhwc", w, frames.float())
        return {k: out[i] for i, k in enumerate(EVENTS)}, w


class TimeFilter(nn.Module):
    def __init__(self):
        super().__init__()
        self.inner = Filter("even")
        self.select = TimeSelector()

    def forward(self, frames, visible, memory=None):
        ev, w = self.select(frames, visible)
        return self.inner(ev, memory), w


class Pool:
    def __init__(self, path, fold):
        meta = json.loads((path / "meta.json").read_text())
        self.frames = np.load(path / "frames.npy", mmap_mode="r")
        self.vis = np.load(path / "visible.npy")
        self.eps = meta["episodes"]
        self.sha = meta["frames_sha256"]
        self.keep = np.array([i for i, e in enumerate(self.eps) if not parity_held(fold, e["fault"], *e["photo_bays"])])
        self.y = np.array([e["repair"] for e in self.eps])

    def batch(self, rng, n):
        idx = np.sort(rng.choice(self.keep, n, replace=False))
        return (torch.from_numpy(np.asarray(self.frames[idx])), torch.from_numpy(self.vis[idx]),
                torch.from_numpy(self.y[idx]), [self.eps[i]["steps"] for i in idx])


def supplied_events(frames, steps):
    return {k: torch.stack([frames[b, s[k]] for b, s in enumerate(steps)]) for k in EVENTS}


def train(a):
    a.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    pool = Pool(a.pool, a.fold)
    torch.manual_seed(a.init_seed)
    model = TimeFilter() if a.time == "learned" else Filter("even")
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    rng = np.random.default_rng([0, 2028])
    hist, began = [], time.perf_counter()
    for step in range(1, a.updates + 1):
        fr, vis, y, steps = pool.batch(rng, a.batch)
        out = model(fr, vis)[0] if a.time == "learned" else model(supplied_events(fr, steps))
        loss = F.nll_loss(out["repair_bay"], y)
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
    eps = list(csv.DictReader(open(a.dev / "episodes.csv")))
    frames = np.load(a.dev / "frames.npy", mmap_mode="r")
    vis = np.load(a.dev / "visible.npy")
    rows, weights = [], []
    for mem in ("joint", "pairs"):
        for s in range(0, len(eps), 64):
            fr = torch.from_numpy(np.asarray(frames[s:s + 64]))
            vv = torch.from_numpy(vis[s:s + 64])
            steps = [json.loads(e["steps"]) for e in eps[s:s + 64]]
            with torch.inference_mode():
                if a.time == "learned":
                    out, w = model(fr, vv, mem)
                    if mem == "joint":
                        # Weight on frames pixel-identical to the true event frame (events span 2+ frames).
                        for i, st in enumerate(steps):
                            same = {k: (fr[i] == fr[i, st[k]]).flatten(1).all(1) & vv[i] for k in EVENTS}
                            weights.append({k: float(w[i, same[k], j].sum()) for j, k in enumerate(EVENTS)})
                else:
                    out = model(supplied_events(fr, steps), mem)
            pr = out["repair_bay"].exp().double()
            pr = (pr / pr.sum(1, keepdim=True)).numpy()
            for i, e in enumerate(eps[s:s + 64]):
                r = dict(e)
                r.update(readout=f"{a.time}:{mem}", which=e["which"], held=int(parity_held(a.fold, int(e["fault"]), int(e["photo_bays"][0]), int(e["photo_bays"][1]))),
                         p_repair=json.dumps([float(v) for v in pr[i]]), choice=int(pr[i].argmax()))
                r["correct"] = int(r["choice"] == int(e["repair"]))
                rows.append(r)
    with gzip.open(a.out / "rows.csv.gz", "wt", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    s = score(rows)
    if weights:
        s["weight_on_true_event_frame"] = {k: float(np.mean([w[k] for w in weights])) for k in EVENTS}
    (a.out / "summary.json").write_text(json.dumps(s, indent=1))
    (a.out / "history.json").write_text(json.dumps(hist))
    (a.out / "manifest.json").write_text(json.dumps(dict(code_commit=git_commit(), predictions_commit=a.predictions_commit,
                                                         config=vars(a) | dict(out=str(a.out), pool=str(a.pool), dev=str(a.dev)),
                                                         pool_frames_sha256=pool.sha, wall_seconds=wall,
                                                         parameters=sum(p.numel() for p in model.parameters()),
                                                         checkpoint_sha256=sha256(a.out / "final.pt")), indent=1, default=str))
    print(json.dumps(s, indent=1))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("pool"); q.add_argument("--n", type=int, default=4000); q.add_argument("--stream", type=int, default=1)
    q.add_argument("--out", type=Path, required=True)
    q = sub.add_parser("devset"); q.add_argument("--layouts", type=int, default=8); q.add_argument("--out", type=Path, required=True)
    q = sub.add_parser("train")
    q.add_argument("--pool", type=Path, default=Path("runs/fourdoor/pools/parity-full-s1"))
    q.add_argument("--dev", type=Path, default=Path("runs/fourdoor/dev/parity-full-v1"))
    q.add_argument("--time", choices=("learned", "supplied"), required=True)
    q.add_argument("--fold", type=int, required=True); q.add_argument("--init-seed", type=int, required=True)
    q.add_argument("--updates", type=int, default=3000); q.add_argument("--batch", type=int, default=16)
    q.add_argument("--predictions-commit", default=""); q.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    {"pool": make_pool, "devset": make_devset, "train": train}[a.cmd](a)


if __name__ == "__main__":
    main()
