"""Classify carousel choices on held-out cases by the explanations registered in FOLD_PREDICTIONS.md.

For each held-out decisive episode, the chosen repair bay is compared with the bay each
explanation predicts (all matches are listed; a tie inside an explanation counts as no match):
  cyclic        the true rule (k + s (f - j)) mod 3
  opposite      the cyclic rule with the order reversed
  copy_photo    the photographed door
  frequency     the repair bay most often correct among the fold's training elementary cases with
                the same order and photographed door, mapped through this episode's final arrangement
  nearest_seen  the answer of the training case(s) with the same photographed door at the smallest
                Hamming distance over (order, flash bay, photo bay)

Accepts rows from scripts/carousel_train.py (column repair_choice) or scripts/carousel_symbolic.py
(column choice, with a fold column).

    python -m scripts.carousel_error_analysis ROWS.csv --fold 0 [--model NAME]
"""

import argparse
import collections
import csv
import json

from afterimage.carousel_doors import cyclic_rule
from afterimage.carousel_folds import ELEMENTARY, held_out


def explanations(fold, s, f, j, k, now):
    train = [c for c in ELEMENTARY if not held_out(fold, c[0], c[1], c[2])]
    bay = lambda jam: now.index(jam)
    out = dict(cyclic=bay(cyclic_rule(s, f, (j, k))), opposite=bay(cyclic_rule(-s, f, (j, k))), copy_photo=bay(k))
    counts = collections.Counter(bay(cyclic_rule(ss, ff, (jj, kk))) for ss, ff, jj, kk in train if ss == s and kk == k)
    top = counts.most_common()
    out["frequency"] = top[0][0] if len(top) == 1 or top[0][1] > top[1][1] else None
    same_k = [(ss, ff, jj) for ss, ff, jj, kk in train if kk == k]
    dist = lambda c: (c[0] != s) + (c[1] != f) + (c[2] != j)
    best = min(dist(c) for c in same_k)
    answers = {bay(cyclic_rule(ss, ff, (jj, k))) for ss, ff, jj in same_k if dist((ss, ff, jj)) == best}
    out["nearest_seen"] = answers.pop() if len(answers) == 1 else None
    return out


def analyse(rows, fold):
    tally, n = collections.Counter(), 0
    for r in rows:
        s, f, j, k = int(r["order"]), int(r["fault_bay"]), int(r["clue_bay"]), int(r["clue_id"])
        if f == j or not held_out(fold, s, f, j):
            continue
        now = [int(x) for x in r["now"]]
        choice = int(r.get("repair_choice", r.get("choice")))
        matches = [name for name, v in explanations(fold, s, f, j, k, now).items() if v == choice]
        n += 1
        for m in matches or ["none"]:
            tally[m] += 1
    return dict(episodes=n, matches=dict(tally))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("rows")
    p.add_argument("--fold", type=int, required=True)
    p.add_argument("--model")
    a = p.parse_args()
    rows = list(csv.DictReader(open(a.rows)))
    if "fold" in rows[0]:
        rows = [r for r in rows if int(r["fold"]) == a.fold]
    if a.model:
        rows = [r for r in rows if r.get("model") == a.model]
    print(json.dumps(analyse(rows, a.fold), indent=1))


if __name__ == "__main__":
    main()
