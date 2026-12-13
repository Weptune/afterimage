"""Read-only checks of f4c5db2 development rows and A/B label identifiability."""
import csv
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from afterimage.latch_doors import CASES, build, layout_range, libraries


def read_csv(name):
    with (data / (name + ".csv")).open(newline="") as file:
        return list(csv.DictReader(file))


data = Path("docs/evidence/latch-development")
rows = read_csv("forks_tagged_c24_rows")
controls = read_csv("latch_control_rows")
for table, count in [(rows, 48), (controls, 96)]:
    assert len({r["layout"] for r in table}) == count
    assert len(table) == len({r["id"] for r in table}) == count * 16
    for r in table:
        safe = 1 ^ int(r["fault_bay"]) ^ int(r["swap"])
        assert safe == int(r["safe_bay"])
        if "tracker_bay" in r:
            assert safe == int(r["tracker_bay"]) == int(r["route_right_completed"]) == 1-int(r["route_left_completed"])
        else:
            assert int(r["correct"]) == int(r["route_completed"]) == int(int(r["chosen_bay"]) == safe)
            assert int(r["chosen_bay"]) == 0 and int(r["lamp_pred"]) == 0

margins = {r["id"]: np.array([float(r["jam_margin_left"]), float(r["jam_margin_right"])]) for r in rows}
matrix = np.stack(list(margins.values()))
assert (matrix < 0).all()
print("Left advantage, min/median/max", np.percentile(matrix[:, 1]-matrix[:, 0], [0, 50, 100]))
for family in ["fixed_early", "fixed_late"]:
    pairs = [r for r in read_csv("forks_tagged_c24_pairs") if r["family"] == family]
    assert len(pairs) == 384
    assert all(r["safe_bay_a"] != r["safe_bay_b"] for r in pairs)
    delta = np.array([margins[r["a"]]-margins[r["b"]] for r in pairs])
    advantage_change = np.abs(delta[:, 1]-delta[:, 0])
    print(family, "any margin changed", np.any(delta != 0, axis=1).sum(),
          "relative advantage changed", (advantage_change > 1e-8).sum(), "max", advantage_change.max())

summary = json.loads((data/"rescue_summary.json").read_text())
for name, entry in summary.items():
    for mode in ("native", "correct", "wrong", "ranked_correct", "ranked_wrong"):
        group = entry["summary"][f"all/{mode}/any"]
        counts = [group[key] for key in ("divergent_swap", "divergent_noswap", "convergent")]
        assert [n for score, n in counts] == [704, 704, 1408]
        print(name, mode, "approximate overall", sum(score*n for score, n in counts)/2816)

layout = layout_range(7100000, 1, libraries()[1])[0]
twin = replace(layout, colors=layout.colors[::-1], shapes=layout.shapes[::-1])
for case in CASES:
    renamed = replace(case, left_at_fault=1-case.left_at_fault)
    a = build(layout, case, "send_left")
    b = build(twin, renamed, "send_left")
    assert np.array_equal(a.inputs, b.inputs) and np.array_equal(a.targets, b.targets)
    assert case.jammed != renamed.jammed and case.safe_bay == renamed.safe_bay
print("16/16 renamed cases have identical camera data and safe bay, opposite jammed A/B label.")
