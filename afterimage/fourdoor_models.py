"""Image models for the four-door tasks: a 24-arrangement filter with learned visual matching, and
comparators that share its perception.

Supplied (disclosed in every manifest): which frame is the reference board, early view, flash,
each photograph and the reveal; pixel boxes of the four reference slots, four door signs, four
latches, the photograph's four bay marks and its sign, computed once from the renderer geometry
(the same for every layout). Learned: a shared crop encoder whose cosine similarities to the four
reference slots are identity logits, a latch scorer and a bay-mark scorer. Hard-coded in the
filter: the 24 arrangements, the movement law (unless learned), Bayesian combination.

Memory variants, applied to the belief about the arrangement at the flash, *before* the first
photograph (the compression point of theorem T2/T3):
  joint     the full distribution over 24 arrangements
  parity    one number q = P(even class); each arrangement gets q/12 or (1 - q)/12
  pairs     the max-entropy distribution with the same singleton and pairwise tables (IPF)
  marginal  the max-entropy distribution with the same singleton tables (IPF)
  commit    the single most likely early arrangement, propagated through the law
"""
from __future__ import annotations

import math
from itertools import combinations, permutations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import fourdoor as fd
from ._vendor import world_gen

PERMS = torch.tensor(list(permutations(range(4))))                  # (24, 4): perm[a, bay] = identity
PARITY = torch.tensor([fd.parity(p) for p in PERMS.tolist()])
_index = {tuple(p): i for i, p in enumerate(PERMS.tolist())}


def law_matrix(law, dtype=torch.float32):
    """T[e, a] = P(at-fault arrangement a | early arrangement e) under a uniform law."""
    T = torch.zeros(24, 24, dtype=torch.float64)
    for e, pe in enumerate(PERMS.tolist()):
        for g in fd_tasks_law(law):
            T[e, _index[fd.compose(tuple(pe), g)]] += 1
    return (T / T.sum(1, keepdim=True)).to(dtype)


def fd_tasks_law(law):
    from .fourdoor_tasks import LAWS
    return LAWS[law]


def _box(mask):
    ys, xs = np.where(mask)
    return int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1


def boxes():
    """Pixel boxes from the renderer geometry (board pose and bays pose)."""
    pb = (*fd.CAMERA, fd.FACING_BOARD % math.tau)
    pose = pb
    for _ in range(4):
        pose = world_gen.apply_action(fd.GRID, *pose, 3)
    mb, mv = fd.projection(fd._key(pb)), fd.projection(fd._key(pose))
    bm = mb["board"]
    T = fd.TEX
    out = dict(signs=[_box(mv[f"door{b}"] >= 0) for b in range(4)],
               latches=[_box(mv[f"latch{b}"] >= 0) for b in range(4)],
               refs=[_box((bm >= (s / 4 + 0.025) * T) & (bm < ((s + 1) / 4 - 0.025) * T)) for s in range(4)],
               marks=[_box((bm >= (0.02 + b * 0.085) * T) & (bm < (0.02 + b * 0.085 + 0.065) * T)) for b in range(4)],
               photo_sign=_box((bm >= 0.40 * T) & (bm < 0.98 * T)))
    return out


BOXES = boxes()
CROP = (8, 16)


def crop(frames, box, size=CROP):
    y0, y1, x0, x1 = box
    x = frames[:, y0:y1, x0:x1].permute(0, 3, 1, 2).float() / 255.0
    return F.interpolate(x, size=size, mode="bilinear", align_corners=False)


EVENTS = ("board", "view", "flash", "photo0", "photo1", "reveal")


def event_steps(tl):
    return dict(board=0, view=tl.view, flash=tl.flash, photo0=tl.photo, photo1=tl.photo + 2, reveal=tl.reveal)


class Perception(nn.Module):
    def __init__(self, dim=32):
        super().__init__()
        self.g = nn.Sequential(nn.Conv2d(3, 16, 3, padding=1), nn.SiLU(), nn.Conv2d(16, 32, 3, padding=1), nn.SiLU(),
                               nn.AdaptiveAvgPool2d((2, 4)), nn.Flatten(), nn.Linear(256, dim))
        self.latch = nn.Sequential(nn.Flatten(), nn.Linear(3 * 4 * 4, 16), nn.SiLU(), nn.Linear(16, 1))
        self.mark = nn.Sequential(nn.Flatten(), nn.Linear(3 * 8 * 2, 16), nn.SiLU(), nn.Linear(16, 1))
        self.scale = nn.Parameter(torch.tensor(5.0))

    def embed(self, x):
        return F.normalize(self.g(x), dim=-1)

    def forward(self, ev, n_photos=2):
        refs = torch.stack([self.embed(crop(ev["board"], b)) for b in BOXES["refs"]], 1)               # (B,4,d)

        def ident(frames, bxs):
            e = torch.stack([self.embed(crop(frames, b)) for b in bxs], 1)
            return self.scale * torch.einsum("bnd,bid->bni", e, refs), e
        view, view_e = ident(ev["view"], BOXES["signs"])
        now, now_e = ident(ev["reveal"], BOXES["signs"])
        photos, marks, ph_e = [], [], []
        for i in range(n_photos):
            ph, e = ident(ev[f"photo{i}"], [BOXES["photo_sign"]])
            photos.append(ph[:, 0])
            ph_e.append(e[:, 0])
            marks.append(torch.cat([self.mark(crop(ev[f"photo{i}"], b, (8, 2))) for b in BOXES["marks"]], 1))
        flash = torch.cat([self.latch(crop(ev["flash"], b, (4, 4))) for b in BOXES["latches"]], 1)
        feats = torch.cat([view_e.flatten(1), now_e.flatten(1), refs.flatten(1), flash]
                          + [x for x in ph_e] + marks, 1)
        return dict(view=view, now=now, photos=photos, marks=marks, flash=flash, feats=feats)


def perm_logprob(table):
    """(B, 4, 4) identity logits per bay -> log P over the 24 arrangements (row softmax product)."""
    logq = F.log_softmax(table, -1)
    lp = sum(logq[:, b, PERMS[:, b]] for b in range(4))
    return lp - torch.logsumexp(lp, -1, keepdim=True)


_PAIRS = list(combinations(range(4), 2))
_ONEHOT = F.one_hot(PERMS, 4).float()                     # (24, 4 bays, 4 ids)


def ipf(prior, order, iters=40):
    """Max-entropy distribution over the 24 arrangements with the prior's tables of this order."""
    q = torch.full_like(prior, 1 / 24)
    if order == 1:
        cons = [(_ONEHOT[:, b], ) for b in range(4)]
        for _ in range(iters):
            for b in range(4):
                t = prior @ _ONEHOT[:, b]                  # (B,4)
                c = q @ _ONEHOT[:, b]
                q = q * ((t / c.clamp_min(1e-12)) @ _ONEHOT[:, b].T)
        return q / q.sum(-1, keepdim=True)
    for _ in range(iters):
        for b1, b2 in _PAIRS:
            ind = (PERMS[:, b1] * 4 + PERMS[:, b2])        # (24,) cell index of each arrangement
            M = F.one_hot(ind, 16).float()                 # (24,16)
            t, c = prior @ M, q @ M
            q = q * ((t / c.clamp_min(1e-12)) @ M.T)
    return q / q.sum(-1, keepdim=True)


def solve(p, memory="joint", T=None, n_photos=2):
    """Exact combination: log P(repair bay) (B,4) and P(jammed identity) (B,4)."""
    lp_early = perm_logprob(p["view"])
    early = lp_early.exp()
    if memory == "commit":
        early = F.one_hot(lp_early.argmax(-1), 24).float()
    prior = early @ T
    if memory == "parity":
        q = (prior * (PARITY == 0).float()).sum(-1, keepdim=True)
        prior = torch.where(PARITY == 0, q / 12, (1 - q) / 12)
    elif memory == "pairs":
        prior = ipf(prior, 2)
    elif memory == "marginal":
        prior = ipf(prior, 1)
    elif memory.startswith("top"):
        # Keep the k most probable arrangements after the unseen motion (ties: lowest index), renormalized.
        k = int(memory[3:])
        idx = torch.argsort(-prior, dim=-1, stable=True)[:, :k]
        keep = torch.zeros_like(prior).scatter(1, idx, 1.0)
        prior = prior * keep
        prior = prior / prior.sum(-1, keepdim=True).clamp_min(1e-12)
    like = torch.ones_like(prior)
    for i in range(n_photos):
        pj = F.softmax(p["marks"][i], -1)
        qk = F.softmax(p["photos"][i], -1)
        like = like * sum(pj[:, j:j + 1] * qk[:, PERMS[:, j]] for j in range(4))
    post = prior * like
    post = post / post.sum(-1, keepdim=True).clamp_min(1e-12)
    pf = F.softmax(p["flash"], -1)
    jam = torch.stack([(post * sum(pf[:, f:f + 1] * (PERMS[:, f] == i).float() for f in range(4))).sum(-1)
                       for i in range(4)], -1)
    now = perm_logprob(p["now"]).exp()
    rep = torch.stack([(now * sum(jam[:, i:i + 1] * (PERMS[:, b] == i).float() for i in range(4))).sum(-1)
                       for b in range(4)], -1)
    return torch.log(rep.clamp_min(1e-9)), jam


class Filter(nn.Module):
    def __init__(self, law="even", learned=False, memory="joint", n_photos=2):
        super().__init__()
        self.perception = Perception()
        self.memory, self.n_photos = memory, n_photos
        self.register_buffer("T_fixed", law_matrix(law))
        self.T_logits = nn.Parameter(torch.zeros(24, 24)) if learned else None

    def T(self):
        return self.T_fixed if self.T_logits is None else F.softmax(self.T_logits, -1)

    def forward(self, ev, memory=None):
        rep, jam = solve(self.perception(ev, self.n_photos), memory or self.memory, self.T(), self.n_photos)
        return dict(repair_bay=rep, jammed=torch.log(jam.clamp_min(1e-9)))


class Unstructured(nn.Module):
    def __init__(self, n_photos=2, width=256):
        super().__init__()
        self.perception = Perception()
        self.n_photos = n_photos
        n = 32 * (4 + 4 + 4 + n_photos) + 4 + 4 * n_photos
        self.head = nn.Sequential(nn.Linear(n, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 4))

    def forward(self, ev, memory=None):
        return dict(repair_bay=F.log_softmax(self.head(self.perception(ev, self.n_photos)["feats"]), -1))


class BaySet(nn.Module):
    """Same perception; one token per bay built from that bay's soft identities (early, reveal),
    latch score, photo-mark scores and the photographed identities; Transformer with no bay position
    code (equivariant to relabelling bays). Logit per bay."""

    def __init__(self, n_photos=2, width=128):
        super().__init__()
        self.perception = Perception()
        self.n_photos = n_photos
        self.inp = nn.Linear(4 + 4 + 1 + n_photos * 5, width)
        layer = nn.TransformerEncoderLayer(width, 4, 2 * width, 0.0, batch_first=True)
        self.core = nn.TransformerEncoder(layer, 3)
        self.out = nn.Linear(width, 1)

    def forward(self, ev, memory=None):
        p = self.perception(ev, self.n_photos)
        feats = [F.softmax(p["view"], -1), F.softmax(p["now"], -1), p["flash"][..., None]]
        for i in range(self.n_photos):
            m = F.softmax(p["marks"][i], -1)[..., None]
            feats += [m, m * F.softmax(p["photos"][i], -1)[:, None, :]]
        return dict(repair_bay=F.log_softmax(self.out(self.core(self.inp(torch.cat(feats, -1))))[..., 0], -1))
