"""A carousel model that keeps every compatible arrangement, with learned visual matching.

What is supplied, learned and hard-coded (disclosed in every result that uses this module):

  supplied   event timing (which frame is the carousel view, flash, photograph, reveal and
             reference board) and fixed pixel boxes for the three bay signs, three latches,
             three reference slots, the photograph's bay marks and its sign. Boxes come from the
             renderer geometry and are the same for every layout.
  learned    a shared crop encoder g used for every sign, reference and photograph comparison
             (identity likelihoods are softmax similarities to the three reference slots), a
             shared latch scorer and a shared bay-mark scorer. Trained from the repair decision.
  hard-coded the hypothesis space (arrangements of three doors), the unseen carousel turn as a
             uniform cyclic rotation, the photograph as evidence about the arrangement at the
             fault, and exact Bayesian combination.

Variants of the memory carried from the carousel view to the photograph:
  joint      the full distribution over the 6 arrangements (exact)
  marginal   only per-bay identity marginals (all 1/3 after an unseen rotation)
  commit     a single arrangement chosen at the carousel view (argmax), carried as certain

`Unstructured` is the generic comparator: the same crop encoder and scorers feed an MLP that
predicts the repair bay, with no hypothesis structure.
"""

from itertools import permutations

import torch
from torch import nn
from torch.nn import functional as F

PERMS = torch.tensor(list(permutations(range(3))))           # (6, 3): perm[p, bay] = identity
# rotation: at_fault[i] = before[(i + t) % 3]
ROT = torch.zeros(6, 3, 6)                                      # ROT[before, t, at_fault] = 1
for a, pa in enumerate(PERMS.tolist()):
    for t in range(3):
        rotated = [pa[(i + t) % 3] for i in range(3)]
        ROT[a, t, PERMS.tolist().index(rotated)] = 1.0

BOXES = dict(
    signs=[(17, 22, 6, 25), (17, 22, 25, 40), (17, 22, 40, 59)],
    latches=[(27, 32, 10, 16), (27, 32, 29, 36), (27, 32, 49, 55)],
    refs=[(20, 28, 20, 27), (20, 28, 28, 34), (20, 28, 34, 41)],
    marks=[(20, 28, 19, 21), (20, 28, 22, 24), (20, 28, 24, 26)],
    photo_sign=(20, 28, 28, 42),
)
CROP = (8, 16)


def crop(frames, box, size=CROP):
    """frames (B, H, W, 3) uint8 -> (B, 3, *size) float in [0, 1]."""
    y0, y1, x0, x1 = box
    x = frames[:, y0:y1, x0:x1].permute(0, 3, 1, 2).float() / 255.0
    return F.interpolate(x, size=size, mode="bilinear", align_corners=False)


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

    def forward(self, ev):
        """ev: dict of uint8 frames (B, H, W, 3) at keys board, view, flash, photo, reveal.
        Returns log-likelihood tables used by the solver and raw features for comparators."""
        refs = torch.stack([self.embed(crop(ev["board"], b)) for b in BOXES["refs"]], 1)          # (B, 3, d)
        def ident(frames, boxes):
            e = torch.stack([self.embed(crop(frames, b)) for b in boxes], 1)                         # (B, n, d)
            return self.scale * torch.einsum("bnd,bid->bni", e, refs), e
        view, view_e = ident(ev["view"], BOXES["signs"])
        now, now_e = ident(ev["reveal"], BOXES["signs"])
        photo, photo_e = ident(ev["photo"], [BOXES["photo_sign"]])
        flash = torch.cat([self.latch(crop(ev["flash"], b, (4, 4))) for b in BOXES["latches"]], 1)   # (B, 3)
        mark = torch.cat([self.mark(crop(ev["photo"], b, (8, 2))) for b in BOXES["marks"]], 1)       # (B, 3)
        return dict(view=view, now=now, photo=photo[:, 0], flash=flash, mark=mark,
                    feats=torch.cat([view_e.flatten(1), now_e.flatten(1), photo_e.flatten(1), refs.flatten(1),
                                     flash, mark], 1))


def perm_logprob(table):
    """table (B, 3 bays, 3 identities) of logits -> log P over the 6 arrangements (row softmax, product)."""
    logq = F.log_softmax(table, -1)
    lp = sum(logq[:, b, PERMS[:, b]] for b in range(3))                                              # (B, 6)
    return lp - torch.logsumexp(lp, -1, keepdim=True)


def solve(p, memory="joint", transition=None):
    """Exact combination. Returns log P(repair bay) (B, 3) and log P(jammed identity) (B, 3).

    transition: optional (6, 6) row-stochastic matrix for the unseen turn (learned variant);
    default is the hard-coded uniform cyclic rotation."""
    lp_before = perm_logprob(p["view"])                                                              # (B, 6)
    if transition is None:
        prior = torch.einsum("ba,atc->bc", lp_before.exp(), ROT) / 3.0                               # P(at_fault arr.)
    else:
        prior = lp_before.exp() @ transition
    if memory == "marginal":
        marg = torch.einsum("bc,cn->bn", prior, F.one_hot(PERMS, 3).float().flatten(1)).view(-1, 3, 3)
        prior = perm_logprob(torch.log(marg + 1e-9)).exp()
    elif memory == "commit":
        hard = F.one_hot(lp_before.argmax(-1), 6).float()
        prior = torch.einsum("ba,atc->bc", hard, ROT) / 3.0 if transition is None else hard @ transition
    p_j = F.softmax(p["mark"], -1)                                                                   # photo bay
    q_k = F.softmax(p["photo"], -1)                                                                  # photo identity
    like = sum(p_j[:, j:j + 1] * q_k[:, PERMS[:, j]] for j in range(3))                              # (B, 6)
    post = prior * like
    post = post / post.sum(-1, keepdim=True).clamp_min(1e-12)
    p_f = F.softmax(p["flash"], -1)
    jam = torch.stack([(post * sum(p_f[:, f:f + 1] * (PERMS[:, f] == i).float() for f in range(3))).sum(-1)
                       for i in range(3)], -1)                                                       # (B, 3)
    lp_now = perm_logprob(p["now"]).exp()                                                            # (B, 6)
    rep = torch.stack([(lp_now * sum(jam[:, i:i + 1] * (PERMS[:, b] == i).float() for i in range(3))).sum(-1)
                       for b in range(3)], -1)
    return torch.log(rep.clamp_min(1e-9)), torch.log(jam.clamp_min(1e-9))


class Structured(nn.Module):
    """transition="rotation": hard-coded unseen turn. transition="learned": a free 6 x 6
    row-stochastic matrix over arrangements, initialized uniform and learned from the decision."""

    def __init__(self, memory="joint", transition="rotation"):
        super().__init__()
        self.memory = memory
        self.perception = Perception()
        self.transition_logits = nn.Parameter(torch.zeros(6, 6)) if transition == "learned" else None

    def transition(self):
        return None if self.transition_logits is None else F.softmax(self.transition_logits, -1)

    def forward(self, ev, memory=None):
        rep, jam = solve(self.perception(ev), memory or self.memory, self.transition())
        return dict(repair_bay=rep, jammed=jam)


class Unstructured(nn.Module):
    """Same perception, generic MLP on top (no hypothesis structure)."""

    def __init__(self, width=256):
        super().__init__()
        self.perception = Perception()
        n = 32 * (3 + 3 + 1 + 3) + 6
        self.head = nn.Sequential(nn.Linear(n, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 3))

    def forward(self, ev, memory=None):
        return dict(repair_bay=F.log_softmax(self.head(self.perception(ev)["feats"]), -1))


class Equivariant(nn.Module):
    """Same perception; per-bay features processed by circular convolutions over the bay axis
    (weights shared across bays), one repair logit per bay. No hypothesis space, no filter: the
    only built-in structure is that relabeling the bays cyclically relabels the answer.

    Per-bay channels: identity similarities of the bay's sign in the carousel view (3) and after
    the reveal (3), the bay's latch score (1), the bay's photo-mark score (1), and the photographed
    sign's identity similarities (3, broadcast to every bay)."""

    def __init__(self, width=64):
        super().__init__()
        self.perception = Perception()
        self.c1 = nn.Conv1d(11, width, 3, padding=1, padding_mode="circular")
        self.c2 = nn.Conv1d(2 * width, width, 3, padding=1, padding_mode="circular")
        self.c3 = nn.Conv1d(2 * width, width, 3, padding=1, padding_mode="circular")
        self.out = nn.Conv1d(width, 1, 1)

    def forward(self, ev, memory=None):
        p = self.perception(ev)
        b = p["view"].shape[0]
        x = torch.cat((F.softmax(p["view"], -1), F.softmax(p["now"], -1), p["flash"].unsqueeze(-1), p["mark"].unsqueeze(-1),
                       F.softmax(p["photo"], -1).unsqueeze(1).expand(b, 3, 3)), -1).transpose(1, 2)        # (B, 11, 3)
        h = x
        for conv in (self.c1, self.c2, self.c3):
            h = F.relu(conv(h if conv is self.c1 else torch.cat((h, h.mean(-1, keepdim=True).expand_as(h)), 1)))
        return dict(repair_bay=F.log_softmax(self.out(h)[:, 0], -1))
