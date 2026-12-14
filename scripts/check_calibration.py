"""Independent NumPy reconstruction using direct permutation and Hamming matches."""
from pathlib import Path
from itertools import combinations, permutations, product
from collections import Counter
import json
import numpy as np

ROOT = Path("docs/evidence/active-calibration")


def load(name):
    return json.loads((ROOT/(name+".json")).read_text())


def check_family(plan):
    boards = list(permutations(range(4)))
    # Enumerate via preservation of opposite bays, without the photo signatures.
    def key(p):
        return tuple((r[p[0]]-r[p[1]]) % 4 == 2 for r in boards) + tuple(
            (r[p[0]]-r[p[2]]) % 4 == 2 for r in boards)
    keys = {p: key(p) for p in boards}
    with np.load(ROOT/"family.npz") as data:
        banks = data["banks"]
        answers = data["answers"]
    physical = []
    for a, b in combinations(range(4), 2):
        p = list(range(4))
        p[a], p[b] = p[b], p[a]
        physical.append(tuple(p))
    groups = [[p for p in boards if keys[p] == keys[q]] for q in physical]
    assert all(len(g) == 4 for g in groups)
    assert np.array_equal(banks, list(product(*groups)))
    for seed in range(1, 6):
        with np.load(ROOT.parent/"memory-action"/"active"/f"learned-{seed}.npz") as data:
            assert all(tuple(p) in g for p, g in zip(data["matrices"].argmax(2), groups, strict=True))
    tests = list(permutations(range(6), 2))
    commands = [tests[i] for i in plan["indices"]]
    assert np.array_equal(commands, plan["commands"])
    manual = np.array([[bank[i][bank[j]][0] for i, j in tests] for bank in banks])
    assert np.array_equal(manual, answers)
    assert np.array_equal(banks[plan["actual"]], physical)
    y = manual[:, plan["indices"]]
    assert y[plan["actual"]].tolist() == plan["actual_answers"]
    # Every deletion of two positions must still separate every pair of tables.
    for n, m in [(6, 6), (7, 6), (9, 7)]:
        for cols in combinations(range(n), m):
            assert len(set(map(bytes, y[:, cols]))) == 4096
    return y


def direct_tables(y):
    # Rebuild each prefix index using tuples rather than the experiment's encoding.
    tables = {}
    for k in (6, 7, 8, 9):
        lookup = np.full([4]*k, -1, np.int32)
        for idx, row in enumerate(y[:, :k].tolist()):
            for j in range(1 if k == 6 else k):
                old = row[j]
                for s in ([old] if k == 6 else range(4)):
                    row[j] = s
                    a = tuple(row)
                    if lookup[a] == -1:
                        lookup[a] = idx
                    elif lookup[a] != idx:
                        lookup[a] = -2
                row[j] = old
        tables[k] = lookup
    return tables


def check_rows(lookup, reports, rec):
    result = {k: table[tuple(reports[:, :k].T)] for k, table in lookup.items()}
    n = len(reports)
    early = np.where(result[7] >= 0, 7, np.where(result[8] != -2, 8, 9))
    out = np.choose(early-7, [result[7], result[8], result[9]])
    for name, pred, cost in [("six", result[6], np.full(n, 6)), ("stop", out, early),
                             ("fixed", result[9], np.full(n, 9))]:
        correct = int(np.sum(pred == np.arange(n)))
        refused = int(np.sum(pred < 0))
        assert rec[name] == dict(correct=correct, wrong=n-correct-refused, rejected=refused,
                                 readings=int(cost.sum()))


def run():
    plan = load("design")
    y = check_family(plan)
    tables = direct_tables(y)
    faults = load("stress")
    assert len(set(tuple(r["mask"]) for r in faults)) == len(faults) == 352
    for r in faults:
        mask = np.array(r["mask"])
        assert mask.shape == (9,) and np.all((0 <= mask) & (mask < 4))
        assert np.count_nonzero(mask) == r["errors"] <= 2
        check_rows(tables, y ^ mask, r)
        if r["errors"] < 2:
            assert r["stop"]["correct"] == r["fixed"]["correct"] == len(y)
    for count, block in plan["summary"].items():
        for mode, expected in block.items():
            assert dict(sum((Counter(r[mode]) for r in faults if r["errors"] == int(count)),
                            Counter())) == expected
    with np.load(ROOT/"visual_rows.npz") as raw:
        for r in load("visual"):
            i = (load("sensor")["angles"]+["varying"]).index(r["yaw"])
            check_rows(tables, raw[f"{r['reader']}_{i}_reports"], r)
    with np.load(ROOT/"frames.npz") as first, np.load(ROOT/"new_frames.npz") as second, \
            np.load(ROOT/"fresh.npz") as last:
        frames = np.concatenate([first["dev"], second["dev"], last["dev"]])
    data = load("patches")
    bits = np.pad((frames[:, 24] > 220).all(-1), ((0, 0), (2, 2))).astype(int)
    triplets = 4*bits[:, :-2] + 2*bits[:, 1:-1] + bits[:, 2:]
    results = {}
    for row in data["rows"]:
        results.setdefault(row["reader"], []).extend(row["labels"])
        # All calibrated tables face the same mapping at a fixed angle.
        for labels in set(map(tuple, row["labels"])):
            if labels not in results:
                reports = np.array(labels)[y]
                temp = {}
                for name, cost in [("six", 6), ("fixed", 9), ("stop", 7)]:
                    pred = tables[cost][tuple(reports[:, :cost].T)]
                    readings = len(y)*cost
                    if name == "stop":
                        for k in (8, 9):
                            active = pred == -2
                            readings += int(active.sum())
                            pred[active] = tables[k][tuple(reports[active, :k].T)]
                    good = int((pred == np.arange(len(y))).sum())
                    reject = int((pred < 0).sum())
                    temp[name] = dict(correct=good, rejected=reject, wrong=len(y)-good-reject,
                                      readings=readings)
                check_rows(tables, reports, temp)
                results[labels] = temp
        for mode in ("six", "stop", "fixed"):
            for field, value in row[mode].items():
                assert sum(results[tuple(x)][mode][field] for x in row["labels"]) == value
    for seed, w in data["weights"].items():
        counts = np.array([0]+w)[triplets].sum(1).round().clip(1, 4)-1
        assert np.array_equal(counts.reshape(-1, 4), results["patch-"+seed])
        assert np.array_equal(counts[-512:], np.arange(512)%4)
    print("Verified 4096 tables, 352 fault patterns, 84 initial visual rows, "
          "all patch weights and 128 fresh angle results.")


if __name__ == "__main__":
    run()
