"""Exact problems on the four-door simulator: passive carousel, two-photograph parity, and the
matched groups used to test learners. Everything here is enumeration over actual arrangements;
no closed-form shortcut is used to produce an answer that is later checked against itself.

Conventions. An arrangement is a tuple ``doors`` with ``doors[bay] = identity``. A hidden
permutation g acts by ``compose(doors, g)[i] = doors[g[i]]``. Even permutations of the bays act
on arrangements without changing their parity class; the parity of an arrangement is the parity
of the tuple as a permutation of identities.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction
from itertools import permutations, product

import numpy as np

from .fourdoor import ALL, EVEN, HIDDEN, N, NAMES, ROTATIONS, Case, Layout, build, compose, moves_for, parity

# ----------------------------------------------------------------------------- movement laws

LAWS = {
    "rotation": ROTATIONS,        # uniform carousel offset (passive bridge)
    "even": EVEN,                 # uniform even permutation of the four bays (parity mystery)
    "all": ALL,                   # uniform over all 24 (control: early parity is useless)
}
LAW_KIND = {"rotation": "rot", "even": "swap", "all": "swap"}


def posterior(early_set, law, fault, photos):
    """Exact distribution of the jammed identity. ``early_set`` lists equally likely early
    arrangements (one element when the early view is remembered exactly), ``law`` names a
    uniform movement law, ``photos`` lists (bay, identity) observations of the at-fault state."""
    counts = Counter()
    for e in early_set:
        for g in LAWS[law]:
            a = compose(e, g)
            if all(a[b] == k for b, k in photos):
                counts[a[fault]] += 1
    total = sum(counts.values())
    return {k: Fraction(v, total) for k, v in counts.items()} if total else {}


def optimal_success(histories, memory, law, fault, photo_bays):
    """Best success probability of any decision rule that sees ``memory(e)`` and the photographs,
    with the histories in ``histories`` equally likely and the law uniform. Computed by grouping
    worlds that the rule cannot tell apart and taking the most frequent answer in each group."""
    groups = defaultdict(Counter)
    total = 0
    for e in histories:
        for g in LAWS[law]:
            a = compose(e, g)
            obs = (memory(e), tuple(a[b] for b in photo_bays))
            groups[obs][a[fault]] += 1
            total += 1
    return Fraction(sum(max(c.values()) for c in groups.values()), total)


def tables(dist_rows, order):
    """Singleton (order 1) or ordered-pair (order 2) location tables of a uniform set of
    arrangements: {(bays, identities): probability}."""
    out = Counter()
    for a in dist_rows:
        for bays in permutations(range(N), order):
            out[(bays, tuple(a[b] for b in bays))] += 1
    return {k: Fraction(v, len(dist_rows)) for k, v in out.items()}


# ----------------------------------------------------------------------------- passive carousel

ORDERS = tuple((0,) + p for p in permutations((1, 2, 3)))     # six cyclic orders, A first


def cyclic_arrangement(order, anchor):
    """Doors in bays when the carousel shows ``order`` starting at position ``anchor`` in bay 0."""
    return tuple(order[(anchor + i) % N] for i in range(N))


def passive_target(order, f, j, k):
    """Jammed identity from the order and one photograph, by enumeration over the 4 offsets."""
    hits = {cyclic_arrangement(order, r)[f] for r in range(N) if cyclic_arrangement(order, r)[j] == k}
    assert len(hits) == 1
    return hits.pop()


@dataclass(frozen=True)
class Group:
    """A matched group of cases that share every learner input after the early view."""
    id: str
    family: str
    cases: tuple
    decisive: bool


def passive_sextet(f, j, k, anchor, now):
    """Six histories (one per cyclic order) sharing anchor, f, j, k and the final reveal ``now``.
    Each history uses the unique carousel offset that puts k at bay j at the flash."""
    cases = []
    for order in ORDERS:
        early = cyclic_arrangement(order, anchor)
        offsets = [r for r in range(N) if compose(early, ROTATIONS[r])[j] == k]
        assert len(offsets) == 1
        g = ROTATIONS[offsets[0]]
        cases.append(Case(early, moves_for(g, "rot", HIDDEN), f, (j,), now, True, "passive"))
    return Group(f"passive-f{f}j{j}k{k}a{anchor}-n{''.join(map(str, now))}", "passive", tuple(cases), f != j)


def passive_universe():
    """The 384 elementary cases: six orders x four f x four j x four k (anchor and reveal fixed)."""
    return [(o, f, j, k) for o in ORDERS for f, j, k in product(range(N), repeat=3)]


PASSIVE_FOLD_PAIRS = tuple((a, b) for a in range(N) for b in range(a + 1, N))   # 6 unordered bay pairs


def passive_held(fold, f, j):
    """Fold ``fold`` holds out both directions of one unordered (fault, photo) bay pair."""
    return f != j and tuple(sorted((f, j))) == PASSIVE_FOLD_PAIRS[fold]


# ----------------------------------------------------------------------------- parity mystery

def completions(f, photos):
    """At-fault arrangements consistent with the photographs (any parity)."""
    return [a for a in ALL if all(a[b] == k for b, k in photos)]


def parity_pair(early_a, early_b, f, photos, now, law="even"):
    """Two histories with the given early arrangements, the same flash, photographs and reveal.
    Each history uses the hidden even permutation that leads to the completion of its parity."""
    cases = []
    for e in (early_a, early_b):
        comp = [a for a in completions(f, photos) if parity(a) == parity(e)]
        if law == "even":
            assert len(comp) == 1, comp
        a = comp[0]
        g = tuple(e.index(a[i]) for i in range(N))
        assert compose(e, g) == a and parity(g) == 0
        cases.append(Case(e, moves_for(g, "swap", HIDDEN), f, tuple(b for b, _ in photos), now, True, "parity"))
    decisive = cases[0].jammed != cases[1].jammed
    return Group(f"parity-{''.join(NAMES[i] for i in early_a)}-{''.join(NAMES[i] for i in early_b)}-f{f}-"
                 + "".join(f"{b}{NAMES[k]}" for b, k in photos) + f"-n{''.join(NAMES[i] for i in now)}", "parity",
                 tuple(cases), decisive)


def flagship_example():
    """The worked example: early ABCD and ABDC, flash at bay 0, photos bay 1 = B, bay 2 = C."""
    A, B, C, D = range(4)
    return parity_pair((A, B, C, D), (A, B, D, C), 0, ((1, B), (2, C)), (B, A, D, C))


def parity_held(fold, f, j, l):
    """Parity folds hold out a (fault bay, unordered photo-bay pair) combination with both photo
    orders. There are 4 x 3 = 12 combinations; fold k (0..5) holds combinations 2k and 2k + 1
    in a fixed listing chosen so every fault bay and every photographed bay stays seen."""
    return (f, frozenset((j, l))) in PARITY_FOLDS[fold]


def _parity_folds():
    combos = [(f, frozenset(p)) for f in range(N) for p in
              [(a, b) for a in range(N) for b in range(a + 1, N) if f not in (a, b)]]
    # Pair the 12 combinations so that each fold removes two different fault bays and two
    # different photo pairs (first perfect matching in a fixed search order).
    def match(rest):
        if not rest:
            return []
        c = rest[0]
        for d in rest[1:]:
            if d[0] != c[0] and d[1] != c[1]:
                tail = match([x for x in rest[1:] if x != d])
                if tail is not None:
                    return [frozenset((c, d))] + tail
        return None
    folds = match(combos)
    used = set().union(*folds)
    assert len(folds) == 6 and len(used) == 12
    return tuple(folds)


PARITY_FOLDS = _parity_folds()


# ----------------------------------------------------------------------------- pixel audit

def audit_group(layout, group):
    """Render every case with its correct repair and with repair 0, and check the intended
    equalities: identical actions and sensor flags; inputs identical from the shutter onward up to
    the decision; early inputs differ between histories whose early arrangements differ."""
    eps = [build(layout, c, 0) for c in group.cases]
    tl = eps[0].timeline
    for e in eps[1:]:
        assert np.array_equal(e.actions, eps[0].actions) and np.array_equal(e.visible, eps[0].visible)
        assert np.array_equal(e.inputs[tl.shutter:tl.decision + 1], eps[0].inputs[tl.shutter:tl.decision + 1]), \
            "learner inputs differ after the early view"
    early_differs = [int(np.any(e.inputs[:tl.shutter] != eps[0].inputs[:tl.shutter])) for e in eps]
    for c, e, d in zip(group.cases, eps, early_differs):
        assert d == (c.early != group.cases[0].early)
    stop = tl.decision + 1                      # executed consequences differ by design
    mask = np.zeros(eps[0].inputs[:stop].shape[:3], bool)
    for e in eps[1:]:
        mask |= np.any(e.inputs[:stop] != eps[0].inputs[:stop], axis=-1)
    frames = sorted(set(np.where(mask.any(axis=(1, 2)))[0].tolist()))
    return dict(group=group.id, frames_differ=frames, pixels_differ=int(mask.sum()),
                answers=[c.jammed for c in group.cases], repair_bays=[c.repair_bay for c in group.cases])
