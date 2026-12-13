"""Count hidden-door decisions that change when only the return sign changes."""

import argparse
import csv
import gzip
from collections import Counter
from pathlib import Path


def read_rows(path):
    with gzip.open(path, "rt", newline="", encoding="utf-8") as source:
        return list(csv.DictReader(source))


def score(directory, profile):
    pairs = [r for r in read_rows(directory / "pair_rows.csv.gz")
             if r["family"] == "sign_swap" and r["divergent"] == "True"]
    controls = read_rows(directory / "control_rows.csv.gz")
    methods = {"stripe_alignment": [(r["id"], r["answer_hidden"], r["stripe_alignment_hidden"])
                                    for r in controls]}
    prefix = "eval_rows-large-" if profile == "large" else "eval_rows-"
    for path in sorted(directory.glob(prefix + "*.csv.gz")):
        name = path.name[len(prefix):-len(".csv.gz")]
        methods[name] = [(r["id"], r["answer"], r["status_pred"]) for r in read_rows(path)
                         if r["query"] == "hidden"]
    for method, rows in methods.items():
        indexed = {key: (int(answer), float(pred) if pred else None) for key, answer, pred in rows}
        if len(indexed) != len(rows):
            raise ValueError(f"Duplicate episode IDs for {method}")
        counts = {}
        for pair in pairs:
            truth_a, pred_a = indexed[pair["a"]]
            truth_b, pred_b = indexed[pair["b"]]
            if truth_a == truth_b:
                raise ValueError(f"Equal targets in divergent pair {pair['a']}, {pair['b']}")
            c = counts.setdefault(pair["arm"], Counter())
            c["pairs"] += 1
            decided = pred_a in (0, 1) and pred_b in (0, 1)
            c["unresolved"] += not decided
            c["changed"] += decided and pred_a != pred_b
            c["both_correct"] += pred_a == truth_a and pred_b == truth_b
        for arm, c in sorted(counts.items()):
            yield dict(profile=profile, method=method, arm=arm, **c)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=Path("docs/evidence/door-sequence-development"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with args.out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, ["profile", "method", "arm", "pairs", "unresolved", "changed", "both_correct"])
        writer.writeheader()
        for profile, path in [("standard", args.evidence), ("large", args.evidence / "large-sign")]:
            writer.writerows(score(path, profile))


if __name__ == "__main__":
    main()
