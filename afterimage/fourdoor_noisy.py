"""Noisy parity: when should the agent change its mind, and when is a photograph worth buying?

Generative process (sampled forward, never by choosing posterior scores):

  H        hidden parity class of the arrangement at the flash, uniform on {0, 1}.
  cue 1    an inspection image showing an arrangement drawn uniformly from class H with
           probability r1, otherwise from the other class. A visible lamp shows its reliability
           class: r1 = 0.60 (amber lamp) or 0.90 (green lamp), equally often.
  cue 2    a second recorder image, drawn the same way with r2 = 0.75 (white lamp),
           conditionally independent of cue 1 given H. Absent in the purchase variant.
  world    the arrangement at the flash, uniform within class H. The actual early order is never
           shown; nothing reveals which cue was wrong.
  then     flash at bay f, two photographs of non-fault bays, reveal, repair.

With both photographs the two remaining identities are placed by parity, so the probability of a
correct repair equals the posterior probability of the chosen parity class.
"""
from __future__ import annotations

from fractions import Fraction as Fr
from itertools import product

RELIABILITY = {"amber": Fr(3, 5), "green": Fr(9, 10), "white": Fr(3, 4)}


def posterior_h1(cues):
    """P(H = 1 | cues); cues is a list of (says, reliability)."""
    p1, p0 = Fr(1, 2), Fr(1, 2)
    for says, r in cues:
        p1 *= r if says == 1 else 1 - r
        p0 *= r if says == 0 else 1 - r
    return p1 / (p1 + p0)


def joint_table(r1_values=(Fr(3, 5), Fr(9, 10)), r2=Fr(3, 4)):
    """Every (r1, H, cue1, cue2) with its probability."""
    rows = []
    for r1, h, c1, c2 in product(r1_values, (0, 1), (0, 1), (0, 1)):
        p = Fr(1, len(r1_values)) * Fr(1, 2) * (r1 if c1 == h else 1 - r1) * (r2 if c2 == h else 1 - r2)
        rows.append(dict(r1=r1, h=h, c1=c1, c2=c2, p=p))
    return rows


def policy_accuracy(choose, rows=None, subset=lambda r: True):
    """Accuracy of a parity choice rule choose(r1, c1, c2) restricted to a subset; exact."""
    rows = rows or joint_table()
    num = sum(r["p"] for r in rows if subset(r) and choose(r["r1"], r["c1"], r["c2"]) == r["h"])
    den = sum(r["p"] for r in rows if subset(r))
    return num / den


def conflict(r):
    return r["c1"] != r["c2"]


POLICIES = {
    # Keeps the log odds (equivalently r1 and the sign of cue 1).
    "full_posterior": lambda r1, c1, c2: int(posterior_h1([(c1, r1), (c2, Fr(3, 4))]) > Fr(1, 2)),
    # Keeps only which class cue 1 favoured; best rule given that sign and cue 2. Ties break to cue 1.
    "sign_only_follow_cue1": lambda r1, c1, c2: c1,
    "sign_only_follow_cue2": lambda r1, c1, c2: c2,
    "last_cue": lambda r1, c1, c2: c2,
    "first_cue": lambda r1, c1, c2: c1,
}


def purchase_values(cost=Fr(2, 5)):
    """Sealed two-photograph offer before cue 2 (absent). Without photographs the repair succeeds with
    probability 1/4; with both it succeeds with probability max(q, 1 - q) for parity confidence q."""
    out = {}
    for name, r1 in (("amber", Fr(3, 5)), ("green", Fr(9, 10))):
        out[name] = dict(skip=Fr(1, 4), buy=max(r1, 1 - r1) - cost)
    calibrated = sum(max(v["skip"], v["buy"]) for v in out.values()) / 2
    always = sum(v["buy"] for v in out.values()) / 2
    never = Fr(1, 4)
    return out, dict(calibrated=calibrated, always_buy=always, never_buy=never)
