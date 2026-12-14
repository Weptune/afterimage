"""Independent scorer for matched carousel rows. Needs only the rows file (no model weights).

It refuses rows that are inconsistent before computing anything:
  * duplicate (checkpoint, branch) IDs, or a pair missing one of its two branches
  * labels that disagree with the task rule recomputed from the elementary factors
    (jammed = (k + s (f - j)) mod 3 from the order, flash bay, photo bay and photographed door;
    repair bay = position of the jammed door in the final arrangement)
  * held-out flags that disagree with the fold definitions
  * probabilities outside [0, 1] or not summing to 1, or choices that are not the argmax
  * opposite pairs whose late evidence differs (final arrangement or photograph) or whose answer
    change disagrees with decisiveness

Endpoints per checkpoint, overall and by held-out subset (legacy split and each fold):
  opposite_decisive_both_repair (primary), opposite_decisive_both_identity, per-episode repair
  and identity accuracy, photo pairs both right, nuisance pairs consistent. Intervals are 95%
  percentile bootstraps over layouts (all branches of a layout resampled together).

    python -m scripts.carousel_score ROWS.csv [--json OUT]
"""

import argparse
import csv
import json
from collections import defaultdict

import numpy as np

FOLDS = ({0, 1}, {0, 2}, {1, 2})
LEGACY = {(-1, 2, 1), (1, 0, 2)}


class RowError(ValueError):
    pass


def validate(rows):
    seen, pairs = set(), defaultdict(dict)
    for r in rows:
        key = (r["checkpoint"], r["branch"])
        if key in seen:
            raise RowError(f"duplicate branch {key}")
        seen.add(key)
        s, f, j, k = int(r["order"]), int(r["fault_bay"]), int(r["clue_bay"]), int(r["clue_id"])
        now = [int(x) for x in r["now"]]
        jam = (k + s * (f - j)) % 3
        if int(r["jammed"]) != jam or int(r["repair_bay"]) != now.index(jam):
            raise RowError(f"label mismatch in {key}")
        if int(r["decisive"]) != int(f != j):
            raise RowError(f"decisive flag mismatch in {key}")
        if int(r["held_legacy"]) != int((s, f, j) in LEGACY):
            raise RowError(f"legacy flag mismatch in {key}")
        for i, fold in enumerate(FOLDS):
            if int(r[f"held_fold{i}"]) != int(f != j and {f, j} == fold):
                raise RowError(f"fold {i} flag mismatch in {key}")
        for name, choice, correct, truth in (("p_repair", "repair_choice", "repair_correct", "repair_bay"),
                                             ("p_jammed", "jammed_choice", "identity_correct", "jammed")):
            if name == "p_jammed" and r[name] == "":
                if r[choice] != "" or r[correct] != "":
                    raise RowError(f"identity answer without probabilities in {key}")
                continue                                       # model has no identity head
            p = np.asarray(json.loads(r[name]), dtype=float)
            if p.shape != (3,) or np.any(p < 0) or np.any(p > 1) or abs(p.sum() - 1) > 1e-6:
                raise RowError(f"invalid probabilities {name} in {key}")
            if int(r[choice]) != int(p.argmax()):
                raise RowError(f"{choice} is not the argmax in {key}")
            if int(r[correct]) != int(int(r[choice]) == int(r[truth])):
                raise RowError(f"{correct} inconsistent in {key}")
        if r["which"] in pairs[(r["checkpoint"], r["pair"])]:
            raise RowError(f"pair {r['pair']} has two '{r['which']}' branches")
        pairs[(r["checkpoint"], r["pair"])][r["which"]] = r
    for key, members in pairs.items():
        if set(members) != {"a", "b"}:
            raise RowError(f"incomplete pair {key}")
        a, b = members["a"], members["b"]
        if a["family"] == "opposite":
            if (a["now"], a["clue_bay"], a["clue_id"], a["fault_bay"], a["start"]) != \
               (b["now"], b["clue_bay"], b["clue_id"], b["fault_bay"], b["start"]) or a["order"] == b["order"]:
                raise RowError(f"opposite pair {key} does not share its late evidence")
            if (a["repair_bay"] != b["repair_bay"]) != bool(int(a["decisive"])):
                raise RowError(f"opposite pair {key}: answer change disagrees with decisiveness")
    return pairs


def bootstrap(values_by_layout, reps=2000, seed=0):
    layouts = sorted(values_by_layout)
    if not layouts:
        return None
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(reps):
        pick = rng.choice(len(layouts), len(layouts))
        vals = [v for i in pick for v in values_by_layout[layouts[i]]]
        means.append(np.mean(vals))
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def endpoint(items):
    """items: list of (layout, value); value None marks a missing answer. Returns mean, n, layouts, interval."""
    if not items or any(v is None for _, v in items):
        return None
    by = defaultdict(list)
    for lay, v in items:
        by[lay].append(v)
    return dict(mean=float(np.mean([v for _, v in items])), n=len(items), layouts=len(by), ci95=bootstrap(by))


def score(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    pairs = validate(rows)
    subsets = {"all": lambda r: True, "legacy_held": lambda r: r["held_legacy"] == "1",
               "legacy_seen": lambda r: r["held_legacy"] == "0",
               **{f"fold{i}_held": (lambda r, i=i: r[f"held_fold{i}"] == "1") for i in range(3)}}
    out = {}
    for ck in sorted({r["checkpoint"] for r in rows}):
        res = {}
        for name, sel in subsets.items():
            opp = [m for (c, _), m in pairs.items() if c == ck and m["a"]["family"] == "opposite"
                   and m["a"]["decisive"] == "1" and sel(m["a"]) and sel(m["b"])]
            eps = [r for r in rows if r["checkpoint"] == ck and sel(r)]
            res[name] = dict(
                opposite_decisive_both_repair=endpoint([(m["a"]["layout"], int(m["a"]["repair_correct"] == "1" and m["b"]["repair_correct"] == "1")) for m in opp]),
                opposite_decisive_both_identity=endpoint([(m["a"]["layout"], None if m["a"]["identity_correct"] == "" else int(m["a"]["identity_correct"] == "1" and m["b"]["identity_correct"] == "1")) for m in opp]),
                repair_opposite_decisive=endpoint([(r["layout"], int(r["repair_correct"])) for r in eps if r["family"] == "opposite" and r["decisive"] == "1"]),
                repair_opposite_easy=endpoint([(r["layout"], int(r["repair_correct"])) for r in eps if r["family"] == "opposite" and r["decisive"] == "0"]),
                identity_opposite_decisive=endpoint([(r["layout"], None if r["identity_correct"] == "" else int(r["identity_correct"])) for r in eps if r["family"] == "opposite" and r["decisive"] == "1"]),
                photos_both_repair=endpoint([(m["a"]["layout"], int(m["a"]["repair_correct"] == "1" and m["b"]["repair_correct"] == "1"))
                                             for (c, _), m in pairs.items() if c == ck and m["a"]["family"] == "photos" and sel(m["a"]) and sel(m["b"])]),
                nuisance_consistent=endpoint([(m["a"]["layout"], int(m["a"]["repair_choice"] == m["b"]["repair_choice"]))
                                              for (c, _), m in pairs.items() if c == ck and m["a"]["family"] == "nuisance" and sel(m["a"]) and sel(m["b"])]),
            )
        out[ck] = res
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("rows")
    p.add_argument("--json")
    a = p.parse_args()
    s = score(a.rows)
    text = json.dumps(s, indent=1)
    if a.json:
        open(a.json, "w").write(text)
    print(text)


if __name__ == "__main__":
    main()
