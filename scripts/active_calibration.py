"""Exact query design for six opaque four-slot commands. No simulated truth in search."""
from collections import Counter
from functools import reduce
from itertools import combinations, permutations, product
from operator import and_
import json
import numpy as np
from scripts.second_question import classes, SOURCE, TRUE
from pathlib import Path

OUT = Path("docs/evidence/active-calibration")
ACTIONS = tuple(permutations(range(6), 2))


def hypotheses():
    groups = classes()
    runs = []
    for seed in range(1, 6):
        with np.load(SOURCE/f"learned-{seed}.npz") as f:
            rounded = f["matrices"].argmax(2)
        runs.append([groups[tuple(p)] for p in rounded])
    if any(g != runs[0] for g in runs):
        raise ValueError("the learned groups differ across seeds")
    return np.array(list(product(*runs[0])), dtype=np.uint8)


def responses(banks):
    # Running i then j from the identity sends bay 0 to p_i[p_j[0]].
    return np.stack([banks[np.arange(len(banks)), i, banks[:, j, 0]]
                     for i, j in ACTIONS], axis=1)


def zero_masks(y):
    # Number slots by their two binary bits. Each command differs within its
    # group by XOR translation. Verify linearity on every edge of the bit cube.
    index = np.arange(len(y))
    for bit in range(12):
        if not np.array_equal(y[index ^ (1 << bit)] ^ y,
                              np.broadcast_to(y[1 << bit] ^ y[0], y.shape)):
            raise ValueError("the response family is not affine")
    return [int.from_bytes(np.packbits(col == col[0], bitorder="little"), "little") - 1
            for col in y.T]


def separates(masks, probes, erasures):
    return all(not reduce(and_, (masks[i] for i in kept))
               for kept in combinations(probes, len(probes)-erasures))


def cubic_schedules():
    # A command used twice or less permits two worlds at distance <= 2.
    # Thus every command must appear exactly three times in a length-nine design.
    remaining = [3]*6

    def generate(prefix, vertex):
        while vertex < 6 and remaining[vertex] == 0:
            vertex += 1
        if vertex == 6:
            yield prefix
            return
        edges = [k for k, pair in enumerate(ACTIONS)
                 if min(pair) == vertex and remaining[max(pair)]]
        for added in combinations(edges, remaining[vertex]):
            ends = [max(ACTIONS[k]) for k in added]
            for end in ends:
                remaining[end] -= 1
            if min(remaining) >= 0:
                yield from generate(prefix+added, vertex+1)
            for end in ends:
                remaining[end] += 1
    yield from generate((), 0)


def followups(y, prefix):
    # Every six of these seven are invertible. Subtract (XOR) the unique
    # codeword matching the first six. Only three nonzero alarm types remain.
    residual = y ^ y[0]
    rows = []
    for alarm in (1, 2, 3):
        target = np.array([0]*6+[alarm])
        group = residual[(residual[:, prefix] != target).sum(1) == 1]
        assert len(group) == 7
        choices = []
        available = sorted(set(range(30)) - set(prefix))
        for k in available:
            parts = [group[group[:, k] == s] for s in range(4)]
            finish = [[l for l in available if l != k and len(set(part[:, l])) == len(part)]
                      for part in parts if len(part) > 1]
            if all(finish):
                choices.append(dict(probe=k, sizes=list(map(len, parts)),
                                    singles=sum(len(p) == 1 for p in parts),
                                    common_last=sorted(set.intersection(*map(set, finish)))))
        rows.append(dict(alarm=alarm, choices=choices))
    return rows


def design(y):
    masks = zero_masks(y)
    hist = Counter(1 + reduce(and_, sub).bit_count() for sub in combinations(masks, 6))
    for checked, nine in enumerate(cubic_schedules(), 1):
        if not separates(masks, nine, 2):
            continue
        for first in combinations(nine, 7):
            if not separates(masks, first, 1):
                continue
            audit = followups(y, first)
            # Does one ordering match the best branching policy for every alarm?
            for k, l in permutations(sorted(set(nine)-set(first))):
                if all(any(c["probe"] == k and l in c["common_last"] and
                           c["singles"] == max(a["singles"] for a in row["choices"])
                           for c in row["choices"]) for row in audit):
                    return first + (k, l), dict(random_six=dict(sorted(hist.items())),
                                               candidates_tested=checked, followups=audit)
    raise RuntimeError("no nested schedule with a common optimal finish")


def encode(y):
    if y.ndim != 2 or y.dtype.kind not in "ui" or np.any((y < 0) | (y > 3)):
        raise ValueError("expect a matrix of source symbols")
    return y @ (4 ** np.arange(y.shape[1]))


def decoder(y, errors=1):
    # Lookup for every transcript. Mark no compatible model as -1 and ties as -2.
    codes = encode(y)
    blocks = [codes]
    if errors:
        for i in range(y.shape[1]):
            blocks.extend(codes ^ (a << (2*i)) for a in (1, 2, 3))
    ids = np.concatenate(blocks)
    counts = np.bincount(ids, minlength=4**y.shape[1])
    table = np.full(len(counts), -1, dtype=np.int32)
    table[ids] = np.tile(np.arange(len(y)), len(blocks))
    table[counts > 1] = -2
    return table


class Policy:
    """Each lookup sees just the purchased prefix. Never inspect later results to stop."""
    def __init__(self, y):
        self.tables = {k: decoder(y[:, :k], k != 6) for k in range(6, 10)}

    def read(self, reports, mode):
        n = len(reports)
        remaining = np.arange(n)
        predicted = np.full(n, -1, np.int32)
        cost = np.zeros(n, np.uint8)
        steps = {"six": (6,), "fixed": (9,), "stop": (7, 8, 9)}[mode]
        for i in steps:
            if not len(remaining):
                break
            prefix = reports[remaining, :i]
            if prefix.shape[1] != i:
                raise ValueError("missing a required reading")
            decision = self.tables[i][encode(prefix)]
            predicted[remaining] = decision
            cost[remaining] = i
            remaining = remaining[decision == -2]
        return predicted, cost


def score(pred, cost):
    return dict(correct=int((pred == np.arange(len(pred))).sum()),
                rejected=int((pred < 0).sum()),
                wrong=int(((pred >= 0) & (pred != np.arange(len(pred)))).sum()),
                readings=int(cost.sum()))


def stress(y, policy):
    rows = []
    for count in (0, 1, 2):
        for slots in combinations(range(9), count):
            for values in product((1, 2, 3), repeat=count):
                mask = np.zeros(9, np.uint8)
                mask[list(slots)] = values
                reports = y ^ mask
                rows.append(dict(mask=mask.tolist(), errors=count,
                                 **{mode: score(*policy.read(reports, mode))
                                    for mode in ("six", "stop", "fixed")}))
    return rows


def image_stress(y, policy):
    meta = json.loads((OUT/"sensor.json").read_text())
    rng = np.random.default_rng(12014)
    variable = rng.integers(1, len(meta["angles"]), size=y.shape)
    rows, traces = [], {}
    for key, labels in meta["predictions"].items():
        read = np.array(labels)
        for t, yaw in enumerate([*meta["angles"], "varying"]):
            reports = read[variable if yaw == "varying" else t, y]
            results = {}
            for mode in ("six", "stop", "fixed"):
                pred, cost = policy.read(reports, mode)
                results[mode] = score(pred, cost)
                traces[f"{key}_{t}_{mode}"] = np.stack([pred, cost], 1).astype(np.int16)
            traces[f"{key}_{t}_reports"] = reports.astype(np.uint8)
            rows.append(dict(reader=key, yaw=yaw, **results))
    np.savez_compressed(OUT/"visual_rows.npz", **traces)
    return rows


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    banks = hypotheses()
    all_y = responses(banks)
    probes, report = design(all_y)
    y = all_y[:, probes]
    policy = Policy(y)
    # Use the actual simulator only after the schedule is frozen.
    actual, = np.where((banks == TRUE).all((1, 2)))[0]
    report.update(indices=probes, commands=[ACTIONS[k] for k in probes],
                  actual=int(actual), actual_answers=y[actual].tolist(),
                  distances=dict(sorted(Counter(map(int, (y != y[0]).sum(1))).items())))
    rows = stress(y, policy)
    summary = {}
    for n in range(3):
        block = [r for r in rows if r["errors"] == n]
        summary[n] = {mode: dict(sum((Counter(r[mode]) for r in block), Counter()))
                      for mode in ("six", "stop", "fixed")}
    report["summary"] = summary
    visual = image_stress(y, policy)
    for name, data in [("design", report), ("stress", rows), ("visual", visual)]:
        (OUT/f"{name}.json").write_text(json.dumps(data, indent=1)+"\n")
    np.savez_compressed(OUT/"family.npz", banks=banks, answers=all_y)
    print(probes, report["distances"], report["actual_answers"], summary)
    for key in ("nearest", "neural"):
        block = [r for r in visual if (r["reader"] == "nearest") == (key == "nearest")]
        for fixed in (True, False):
            b = [r for r in block if r["yaw"] != 0 and (r["yaw"] == "varying") != fixed]
            print(key, "fixed angle" if fixed else "varying", len(b)*4096,
                  {m: dict(sum((Counter(r[m]) for r in b), Counter()))
                   for m in ("six", "stop", "fixed")})


if __name__ == "__main__":
    run()
