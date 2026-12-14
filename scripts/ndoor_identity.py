"""Enumerate the n-door parity identity: even and odd arrangements share every table of order <= n-2,
differ at order n-1, and n-2 photographs of other bays leave the jammed door at 1/(n-m) without
parity; the (n-2)-th photograph makes parity decisive.

    python -m scripts.ndoor_identity --max-n 7 --out docs/evidence/fourdoor-development/ndoor_identity.json
"""
import argparse
import json
from collections import Counter
from fractions import Fraction
from itertools import combinations, permutations
from pathlib import Path


def parity(p):
    return sum(p[i] > p[j] for i, j in combinations(range(len(p)), 2)) % 2


def tables_equal(n, order):
    perms = list(permutations(range(n)))
    ce, co = Counter(), Counter()
    pos_list = list(permutations(range(n), order))
    for p in perms:
        c = ce if parity(p) == 0 else co
        for pos in pos_list:
            c[(pos, tuple(p[i] for i in pos))] += 1
    return ce == co


def success(n, m, keep_parity):
    """Best success with m photographs of bays other than the fault (bay 0), balanced parity."""
    perms = list(permutations(range(n)))
    groups = {}
    photo_bays = list(range(1, m + 1))
    for p in perms:
        key = (parity(p) if keep_parity else None, tuple(p[b] for b in photo_bays))
        groups.setdefault(key, Counter())[p[0]] += 1
    return Fraction(sum(max(c.values()) for c in groups.values()), len(perms))


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--max-n", type=int, default=7)
    a.add_argument("--out", type=Path, required=True)
    args = a.parse_args()
    out = {}
    for n in range(3, args.max_n + 1):
        eq = {k: tables_equal(n, k) for k in range(1, n)}
        succ = {m: (str(success(n, m, True)), str(success(n, m, False))) for m in range(0, n - 1)}
        out[n] = dict(tables_equal_by_order=eq, success_with_without_parity_by_photos=succ)
        print(n, eq, succ, flush=True)
    args.out.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
