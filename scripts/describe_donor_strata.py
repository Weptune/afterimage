"""Describe direct-recontact transfers on development worlds with recorded donor diagnostics."""
import argparse
import json
from pathlib import Path
from statistics import mean


def describe(rows):
    groups = {}
    for row in rows:
        if row["recontact"] != "direct":
            continue
        if not row["same_real_inputs"]:
            raise ValueError("Recipient input mismatch")
        truth = row["truth"]
        opposite = row["donor_truth"] != truth
        wrong_read = int(row["donor_dream_read"] > 0.5) != truth
        key = f"opposite_donor_fact={opposite}, wrong_precontact_read={wrong_read}"
        delta = (row["pa_swap"] - truth) ** 2 - (row["pa_neutral"] - truth) ** 2
        groups.setdefault(key, []).append(delta)
    return {k: {"worlds": len(values), "mean_brier_difference": mean(values)}
            for k, values in sorted(groups.items())}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    run = parser.parse_args().run
    if json.loads((run / "summary.json").read_text())["manifest"]["split"] != "development":
        parser.error("This exploratory analysis takes development runs only")
    print(json.dumps(describe(json.loads((run / "rows.json").read_text())), indent=2))
