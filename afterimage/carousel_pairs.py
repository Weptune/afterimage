"""Matched carousel episodes shared by every learned and reference scorer.

Earlier learned evaluations (scripts/carousel_supervised.py, `dev_episodes`) drew a separate
final arrangement for every elementary case, so "opposite-order pairs" there did not share
their late evidence. Every new scorer builds episodes here instead.

Families, per development layout:

* ``opposite``  Opposite cyclic histories with identical late evidence. Both branches share
  the layout, timing, the carousel's starting anchor (identity at bay 0 on the carousel view),
  the flash bay f, the photograph (bay j, identity k) and the final arrangement. They differ
  only in the earlier cyclic order, so only the frames of the carousel view differ. On decisive
  cases (f != j) the jammed identity and the repair bay both change; on easy cases (f == j)
  neither does.
* ``photos``    One history, two different photographs. Same order, start, flash and final
  arrangement; the unseen turn differs, so the photograph is the first frame that differs.
* ``nuisance``  Answer-preserving change: same case, the starting anchor and turn both shifted so
  the arrangement at the fault is unchanged; only the carousel view differs and the answer is
  the same.

Every branch has a stable ID: ``<layout>-<family>-f<f>j<j>k<k>-st<start>-now<abc>-<branch>``.
Per layout, the 18 decisive and 9 easy opposite pairs cover all 36 decisive and all 18 easy
elementary cases (s, f, j, k) exactly once; the final arrangement and start are balanced across
the decisive pairs (each of the 6 arrangements 3 times, each start 6 times).
"""

from dataclasses import dataclass
from itertools import permutations, product

import numpy as np

from .carousel_doors import ORDERS, Case, arrangement, build

PERMUTATIONS = tuple(permutations(range(3)))


def case_with(order, start, fault_bay, clue_bay, clue_id, now):
    """The unique Case with this order, starting anchor, flash, photograph and final arrangement."""
    r = (clue_id - order * clue_bay) % 3                      # offset at fault time putting k at bay j
    before = arrangement(start, order)
    turn = [d for d in range(3) if before[d] == arrangement(r, order)[0]][0]
    at_fault = tuple(before[(i + turn) % 3] for i in range(3))
    final = tuple(at_fault.index(now[i]) for i in range(3))
    case = Case(order, start, turn, fault_bay, clue_bay, final)
    assert case.clue == (clue_bay, clue_id) and case.now == tuple(now) and case.at_fault == at_fault
    return case


@dataclass(frozen=True)
class Pair:
    family: str
    layout: int
    fault_bay: int
    clue_bay: int
    clue_id: int
    start: int
    now: tuple
    a: Case
    b: Case

    @property
    def decisive(self):
        return self.fault_bay != self.clue_bay

    @property
    def id(self):
        same_order = f"-o{'+' if self.a.order > 0 else '-'}" if self.a.order == self.b.order else ""
        return (f"{self.layout}-{self.family}-f{self.fault_bay}j{self.clue_bay}k{self.clue_id}"
                f"-st{self.start}-now{''.join(map(str, self.now))}{same_order}")

    def branch_id(self, which):
        case = self.a if which == "a" else self.b
        return f"{self.id}-o{'+' if case.order > 0 else '-'}t{case.turn}"


def opposite_pairs(layout_seed):
    """18 decisive and 9 easy opposite-order pairs for one layout (balanced, deterministic)."""
    rng = np.random.default_rng([layout_seed, 4242])
    decisive = [(f, j, k) for f, j, k in product(range(3), range(3), range(3)) if f != j]
    easy = [(f, f, k) for f, k in product(range(3), range(3))]
    nows = [PERMUTATIONS[i] for i in rng.permutation(np.repeat(np.arange(6), 3))]
    starts = list(rng.permutation(np.repeat(np.arange(3), 6)))
    out = []
    for (f, j, k), now, st in zip(decisive, nows, starts):
        out.append(Pair("opposite", layout_seed, f, j, k, int(st), now,
                        case_with(+1, int(st), f, j, k, now), case_with(-1, int(st), f, j, k, now)))
    for f, j, k in easy:
        now, st = PERMUTATIONS[int(rng.integers(6))], int(rng.integers(3))
        out.append(Pair("opposite", layout_seed, f, j, k, st, now,
                        case_with(+1, st, f, j, k, now), case_with(-1, st, f, j, k, now)))
    return out


def photo_pairs(layout_seed):
    """Same history, two different photographs (decisive (s, f, j) only): 12 pairs per layout."""
    rng = np.random.default_rng([layout_seed, 4343])
    out = []
    for s, f, j in product(ORDERS, range(3), range(3)):
        if f == j:
            continue
        st, now = int(rng.integers(3)), PERMUTATIONS[int(rng.integers(6))]
        k_a, k_b = (int(x) for x in rng.choice(3, 2, replace=False))
        a, b = case_with(s, st, f, j, k_a, now), case_with(s, st, f, j, k_b, now)
        assert a.before == b.before and a.turn != b.turn
        out.append(Pair("photos", layout_seed, f, j, k_a * 10 + k_b, st, now, a, b))
    return out


def nuisance_pairs(layout_seed):
    """Answer-preserving pairs: the same arrangement at the fault reached from a shifted start."""
    rng = np.random.default_rng([layout_seed, 4444])
    out = []
    for s, f, j in product(ORDERS, range(3), range(3)):
        k, now, st = int(rng.integers(3)), PERMUTATIONS[int(rng.integers(6))], int(rng.integers(3))
        a = case_with(s, st, f, j, k, now)
        b = case_with(s, (st + 1) % 3, f, j, k, now)
        assert a.at_fault == b.at_fault and a.jammed == b.jammed and a.repair_bay == b.repair_bay
        out.append(Pair("nuisance", layout_seed, f, j, k, st, now, a, b))
    return out


def audit(layout, pair, query="repair_0"):
    """Render both branches and check the intended equalities. Returns a dict of audit facts."""
    ea, eb = build(layout, pair.a, query), build(layout, pair.b, query)
    assert np.array_equal(ea.actions, eb.actions) and np.array_equal(ea.visible, eb.visible)
    differ = np.where(np.any(ea.inputs != eb.inputs, axis=(1, 2, 3)))[0]
    if pair.family == "opposite":
        assert differ.size > 0 and differ.max() < layout.shutter, "inputs differ after the carousel view"
        assert pair.a.now == pair.b.now and pair.a.clue == pair.b.clue
        if pair.decisive:
            assert pair.a.jammed != pair.b.jammed and pair.a.repair_bay != pair.b.repair_bay
        else:
            assert pair.a.jammed == pair.b.jammed and pair.a.repair_bay == pair.b.repair_bay
    elif pair.family == "photos":
        assert differ.size > 0 and differ.min() == layout.photo
        assert np.array_equal(ea.inputs[layout.reveal], eb.inputs[layout.reveal])
        assert pair.a.jammed != pair.b.jammed and pair.a.repair_bay != pair.b.repair_bay
    elif pair.family == "nuisance":
        assert differ.size > 0 and differ.max() < layout.shutter
        assert pair.a.repair_bay == pair.b.repair_bay
    mask = np.any(ea.inputs != eb.inputs, axis=-1)
    return dict(pair=pair.id, family=pair.family, decisive=int(pair.decisive),
                frames_differ=" ".join(map(str, differ.tolist())), pixels_differ=int(mask.sum()),
                late_identical=int(not np.any(ea.inputs[layout.shutter:] != eb.inputs[layout.shutter:])),
                mask_sha=_sha(np.packbits(mask)), a=pair.branch_id("a"), b=pair.branch_id("b"),
                repair_a=pair.a.repair_bay, repair_b=pair.b.repair_bay, jammed_a=pair.a.jammed, jammed_b=pair.b.jammed), (ea, eb)


def _sha(arr):
    import hashlib
    return hashlib.sha256(arr.tobytes()).hexdigest()[:16]
