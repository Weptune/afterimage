"""Compact sufficient memories.

Three doors: after a uniform unseen cyclic rotation, any distribution over the six arrangements
becomes q/3 on each rotation of the positive order and (1 - q)/3 on each rotation of the negative
order, where q is the probability of the positive order before the turn. So one number carries all
the information the later evidence can use. ``solve3_scalar`` is the three-door solver with its
post-turn memory replaced by that number; it must agree with the six-state solver exactly.
"""
import torch
from torch.nn import functional as F

from .hypothesis_model import PERMS, ROT, perm_logprob

ORDER = torch.tensor([1 if (p[1] - p[0]) % 3 == 1 else 0 for p in PERMS.tolist()])   # 1: A->B->C order


def solve3_scalar(p):
    lp = perm_logprob(p["view"]).exp()
    q = (lp * ORDER).sum(-1, keepdim=True)                       # the only number kept
    prior = torch.where(ORDER == 1, q / 3, (1 - q) / 3)
    p_j = F.softmax(p["mark"], -1)
    q_k = F.softmax(p["photo"], -1)
    like = sum(p_j[:, j:j + 1] * q_k[:, PERMS[:, j]] for j in range(3))
    post = prior * like
    post = post / post.sum(-1, keepdim=True).clamp_min(1e-12)
    p_f = F.softmax(p["flash"], -1)
    jam = torch.stack([(post * sum(p_f[:, f:f + 1] * (PERMS[:, f] == i).float() for f in range(3))).sum(-1)
                       for i in range(3)], -1)
    now = perm_logprob(p["now"]).exp()
    rep = torch.stack([(now * sum(jam[:, i:i + 1] * (PERMS[:, b] == i).float() for i in range(3))).sum(-1)
                       for b in range(3)], -1)
    return torch.log(rep.clamp_min(1e-9)), torch.log(jam.clamp_min(1e-9))
