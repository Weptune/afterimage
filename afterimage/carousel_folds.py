"""Three-fold structural generalization for the carousel.

Fold i holds out every elementary case (s, f, j, k) whose unordered bay set {f, j} equals
FOLD_PAIRS[i]: both directions, both orientations and all three photographed identities. Easy
cases (f == j) always stay in training. Each fold holds out 12 of the 54 elementary cases; every
decisive case is held out in exactly one fold; both members of an opposite-order pair (same f, j,
k, opposite s) are held out together. The original two-triple holdout is kept for history as
LEGACY_TWO_TRIPLES.

The jammed identity is (k + s (f - j)) mod 3, so a held-out case is predictable from training
cases that share its orientation s and displacement d = (f - j) mod 3: both displacements occur
in every fold's training set, with both orientations.
"""

from itertools import product

from .carousel_doors import ORDERS

FOLD_PAIRS = (frozenset({0, 1}), frozenset({0, 2}), frozenset({1, 2}))
LEGACY_TWO_TRIPLES = frozenset({(-1, 2, 1), (+1, 0, 2)})     # (order, flash bay, photo bay)
ELEMENTARY = tuple(product(ORDERS, range(3), range(3), range(3)))   # (s, f, j, k)


def held_out(fold, order, fault_bay, clue_bay):
    """True if (order, fault_bay, clue_bay) is held out in `fold` (0-2, or "legacy", or None)."""
    if fold is None:
        return False
    if fold == "legacy":
        return (order, fault_bay, clue_bay) in LEGACY_TWO_TRIPLES
    return fault_bay != clue_bay and frozenset({fault_bay, clue_bay}) == FOLD_PAIRS[fold]


def split(fold):
    """(training, held-out) elementary cases for a fold."""
    test = [c for c in ELEMENTARY if held_out(fold, c[0], c[1], c[2])]
    train = [c for c in ELEMENTARY if not held_out(fold, c[0], c[1], c[2])]
    return train, test


def displacement(fault_bay, clue_bay):
    return (fault_bay - clue_bay) % 3
