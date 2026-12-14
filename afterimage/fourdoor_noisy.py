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


# ----------------------------------------------------------------------------- rendering

GAUGE = {"amber": 0.60, "green": 0.90, "white": 0.75}       # names kept from the token learners


def build_noisy(layout, cue1, lamp1, cue2, world, fault, photo_bays, now, repair, wait=0, dark=1):
    """Render one noisy-parity episode. cue1/cue2: arrangements shown on the inspection board (cue2 may
    be None for the purchase variant); world: the arrangement at the flash (never shown directly)."""
    import math
    import numpy as np
    from . import fourdoor as fd
    from ._vendor import world_gen
    S = fd.Scene
    scenes, acts, seen = [], [], []

    def add(scene, action, visible):
        scenes.append(scene); acts.append(action); seen.append(visible)
    for _ in range(2):
        add(S("board", None, True, board="reference"), fd.WAIT, True)
    for arr, lamp in ((cue1, lamp1), (cue2, "white")):
        if arr is None:
            continue
        for _ in range(2):
            add(S("board", None, True, board="cue", photo=arr, lamp=GAUGE[lamp]), fd.WAIT, True)
    for _ in range(4):
        add(S("bays", world, True, board="off"), fd.RIGHT, False)
    for _ in range(fd.HIDDEN + wait):
        add(S("bays", world, True, board="off"), fd.WAIT, False)
    latch = [fd.LATCH_OFF] * 4
    latch[fault] = fd.LATCH_RED
    for _ in range(2):
        add(S("bays", world, True, tuple(latch), fault, board="off"), fd.WAIT, True)
    for _ in range(dark):
        add(S("bays", world, True, board="off"), fd.WAIT, False)
    for _ in range(4):
        add(S("board", world, True, board="off"), fd.LEFT, False)
    for b in photo_bays:
        for _ in range(2):
            add(S("board", now, True, board="photo", photo=(b, world[b])), fd.WAIT, True)
    for _ in range(4):
        add(S("bays", now, True, board="off"), fd.RIGHT, False)
    add(S("bays", now, False, board="off"), fd.REPAIR[repair], True)
    lat = [fd.LATCH_OFF] * 4
    if now[repair] == world[fault]:
        lat[repair] = fd.REPAIRED
    for _ in range(2):
        add(S("bays", now, False, tuple(lat), board="off", cart=repair), fd.WAIT, True)
    pose = (*fd.CAMERA, fd.FACING_BOARD % math.tau)
    frames = []
    for sc, a in zip(scenes, acts):
        frames.append(fd.render(layout, sc, pose))
        if a in fd._RAYCAST_ACTION:
            pose = world_gen.apply_action(fd.GRID, *pose, fd._RAYCAST_ACTION[int(a)])
    frames = np.stack(frames)
    seen = np.array(seen)
    return dict(targets=frames, inputs=np.where(seen[:, None, None, None], frames, 0).astype(np.uint8), visible=seen,
                actions=np.array(acts, np.uint8), success=now[repair] == world[fault])


def best_one_bit_memory(rows=None):
    """Best accuracy of any memory that keeps one bit about cue 1 (any function of its vote and
    reliability), with the overall-optimal decision from that bit and cue 2. Returns (overall, conflict, code).
    Conflict accuracy here is conditional at that optimum, not an upper bound on conflict-only
    accuracy. See scripts.future_memory.frontier for the full one-bit tradeoff.
    A memory of the vote alone is one such bit; the best bit records "cue 1 voted confidently for one
    particular class", which is asymmetric."""
    from itertools import product as _p
    rows = rows or joint_table()
    best = None
    for code in _p((0, 1), repeat=4):
        f = lambda r: code[2 * r["c1"] + (r["r1"] == Fr(9, 10))]
        groups = {}
        for r in rows:
            groups.setdefault((f(r), r["c2"]), {0: 0, 1: 0})[r["h"]] += r["p"]
        rule = {k: max(v, key=v.get) for k, v in groups.items()}
        acc = sum(max(v.values()) for v in groups.values())
        num = sum(r["p"] for r in rows if r["c1"] != r["c2"] and rule[(f(r), r["c2"])] == r["h"])
        den = sum(r["p"] for r in rows if r["c1"] != r["c2"])
        cand = (acc, num / den, code)
        if best is None or cand[:2] > best[:2]:
            best = cand
    return best
