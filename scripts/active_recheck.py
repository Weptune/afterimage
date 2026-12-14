"""One paid intervention after six individually plausible wiring observations."""
import json
from pathlib import Path

import numpy as np

OUT = Path("docs/evidence/active-recheck")
CAL = OUT.parent/"active-calibration"
N = 4096
POW = 4**np.arange(6)
BITS = 1 << np.arange(4)
SIZE = np.array([i.bit_count() for i in range(16)], dtype=np.uint8)
SLOTS = np.array([[j for j in range(4) if code & 1 << j]+[0]*(4-code.bit_count())
                  for code in range(16)], dtype=np.uint8)
PRICE = .10


def library():
    basis = json.loads((CAL/"design.json").read_text())["indices"]
    order = basis + sorted(set(range(30))-set(basis))
    with np.load(CAL/"family.npz") as data:
        return data["answers"][:, order], order


def observations(answers, harness, clipped, masks, raw):
    """Scorer-side bank of rendered responses. Only observations enter choose()."""
    source = harness[np.arange(6), answers[:, :6]]
    possible = masks[clipped, source]
    # A known harness applies to the source names, not to the buttons.
    allowed = ((possible[:, :, None] & BITS[harness]) != 0) @ BITS
    naive = harness.argsort(1)[np.arange(6), raw[clipped, source]]
    return allowed.astype(np.uint8), naive, source


def lookup(answers):
    keys = answers[:, :6] @ POW
    if len(set(keys)) != N:
        raise ValueError("six coordinates do not identify the wiring")
    return keys.argsort()


def groups(allowed, inverse):
    if allowed.ndim != 2 or allowed.shape[1] != 6 or np.any((allowed <= 0) | (allowed > 15)):
        raise ValueError("six nonempty source sets required")
    # Each row is an independent observation. Generate its own compatible table
    # indices without comparing to other episodes in the batch.
    sizes = SIZE[allowed]
    if np.any(sizes > 2):
        raise ValueError("the calibrated channel must have at most two candidates")
    for d in np.unique((sizes == 2).sum(1)):
        ids = np.flatnonzero((sizes == 2).sum(1) == d)
        codes = allowed[ids]
        pos = SLOTS[codes, 0]
        keys = (pos @ POW)[:, None]
        if d:
            delta = ((SLOTS[codes, 1].astype(int)-pos) * POW)[sizes[ids] == 2]
            subsets = (np.arange(1 << d)[:, None] >> np.arange(d)) & 1
            keys = keys + delta.reshape(len(ids), d) @ subsets.T
        yield ids, np.sort(inverse[keys], axis=1)


def choose(answers, allowed, price=PRICE):
    """Return the complete pre-purchase record, independent of the true table.

    With uniform posterior, each distinct answer to a reliable test buys one
    correct guess per candidate set. No exact table labels enter the objective.
    """
    n = len(allowed)
    prior = np.empty(n, np.int16)
    count = np.empty(n, np.uint8)
    splits = np.empty((n, 30), np.uint8)
    cycles = np.empty(n, np.uint8)
    for ids, possible in groups(allowed, lookup(answers)):
        prior[ids] = possible[:, 0]
        count[ids] = possible.shape[1]
        menu = answers[possible]
        splits[ids] = SIZE[np.bitwise_or.reduce(np.left_shift(np.uint8(1), menu), axis=1)]
        codes = (menu[:, :, 6:9] @ POW[:3]).astype(np.uint8)
        cycles[ids] = 1 + np.sum(np.diff(np.sort(codes, axis=1), axis=1) != 0, axis=1)
    action = splits.argmax(1).astype(np.int8)
    gain = (splits.max(1).astype(float)-1)/count
    return dict(prior=prior, count=count, splits=splits, triple=cycles, choice=action,
                buy=gain > price)


def revise(answers, allowed, query, report):
    """Only the purchased report can split the set. A contradiction causes refusal."""
    if np.any((query < -1) | (query >= 30)) or np.any((query >= 0) & ((report < 0) | (report >= 4))):
        raise ValueError("invalid question or missing report")
    pred = np.full(len(allowed), -1, np.int16)
    for ids, possible in groups(allowed, lookup(answers)):
        test = query[ids, None]
        fits = (test < 0) | (answers[possible, test.clip(0)] == report[ids, None])
        selected = np.where(fits, possible, N).min(1)
        pred[ids] = np.where(selected == N, -1, selected)
    return pred


def play(answers, harness, clipped, masks, raw):
    allowed, naive, source = observations(answers, harness, clipped, masks, raw)
    plan = choose(answers, allowed)
    query = np.where(plan["buy"], plan["choice"], -1)
    # No alternative response is passed into the agent, even for declined tests.
    report = np.full(N, -1, np.int8)
    ids = np.flatnonzero(plan["buy"])
    report[ids] = raw[0, answers[ids, query[ids]]]
    pred = revise(answers, allowed, query, report)
    return dict(allowed=allowed, naive=lookup(answers)[naive @ POW].astype(np.int16),
                source=source, report=report, pred=pred, **plan)


def metrics(t, subset=None):
    if subset is None:
        subset = np.ones_like(t["buy"])
    truth = np.broadcast_to(np.arange(N), subset.shape)[subset]
    pre = t["prior"][subset] == truth
    after = t["pred"][subset] == truth
    raw = t["naive"][subset] == truth
    buy = t["buy"][subset]
    n = t["count"][subset].astype(float)
    k = t["splits"][subset].astype(float)
    base = 1/n
    gain = (k-1)/n[:, None]
    frequency = buy.mean()
    best_fixed = (base.mean()+(gain*buy[:, None]).mean(0))
    assert np.isclose(base.mean(), pre.mean())
    assert np.isclose((base + gain.max(1)*buy).mean(), after.mean())
    rows = {}

    def add(key, acc, extra):
        rows[key] = dict(accuracy=float(acc), extra=float(extra), net=float(acc-PRICE*extra))
    add("raw", raw.mean(), 0)
    add("no_check", pre.mean(), 0)
    add("same_camera", pre.mean(), frequency)
    add("random_episode_random_test", pre.mean()+frequency*gain.mean(), frequency)
    add("random_test_same_episodes", pre.mean()+(gain.mean(1)*buy).mean(), frequency)
    add("best_fixed_same_episodes", best_fixed.max(), frequency)
    add("original_seventh", pre.mean()+(gain[:, 6]*buy).mean(), frequency)
    add("direct_same_episodes", pre.mean()+(gain[:, :6].max(1)*buy).mean(), frequency)
    add("always_best", pre.mean()+gain.max(1).mean(), 1)
    add("three_extra", (t["triple"][subset]/n).mean(), 3)
    add("active", after.mean(), frequency)
    return dict(n=int(subset.sum()), rows=rows, best_fixed_index=int(best_fixed.argmax()),
                corrections=int((after & ~pre).sum()), spoiled=int((pre & ~after).sum()),
                raw_errors=int((~raw).sum()), pre_errors=int((~pre).sum()),
                pre_errors_flagged=int((~pre & buy).sum()), purchases=int(buy.sum()),
                new_queries=int((buy & (t["choice"][subset] >= 6)).sum()))


def compare(t):
    a = t["count"]
    primary = metrics(t)
    by_size = {str(size): metrics(t, a == size) for size in np.unique(a)}
    rng = np.random.default_rng(4902)
    draws = rng.integers(0, len(a), size=(5000, len(a)))
    gain = (t["splits"].astype(float)-1) / a[:, :, None]
    value = gain*t["buy"][:, :, None]
    active = value.max(2).mean(1)
    comp = value.mean(1)
    paired = active[draws].mean(1) - comp[draws].mean(1).max(1)
    return dict(total=primary, by_size=by_size,
                active_minus_fixed_ci=np.quantile(paired, [.025, .975]).tolist())


def run():
    answers, order = library()
    with np.load(OUT/"frames.npz") as data:
        masks, raw = data["masks"], data["raw"]
        assert np.all(data["dev"][:, 1, 0] == data["dev"][:, 1, 1])
    if not (np.all(masks == masks[0]) and np.all(raw == raw[0])):
        raise ValueError("evaluate distinct sensors separately")
    assert np.all(raw[:, :, 0] == np.arange(4))
    rng = np.random.default_rng(4901)
    poses = rng.integers(0, 2, size=(64, 6))
    orders = rng.random((64, 6, 4)).argsort(2)
    report = dict(order=order, price=PRICE)
    for name, p, h in [("mixed", poses, orders),
                       ("identity", poses, np.broadcast_to(np.arange(4), orders.shape)),
                       ("clean", np.zeros_like(poses), orders)]:
        runs = [play(answers, board, view, m, r)
                for board, view, m, r in zip(h, p, masks[0], raw[0], strict=True)]
        t = {k: np.stack([r[k] for r in runs]) for k in runs[0]}
        np.savez_compressed(OUT/f"{name}.npz", harness=h, clipped=p, **t)
        report[name] = compare(t)
        print(name, {k: round(v["accuracy"], 5) for k, v in report[name]["total"]["rows"].items()})
        print("buy", t["buy"].mean(), "interval", report[name]["active_minus_fixed_ci"])
    (OUT/"scores.json").write_text(json.dumps(report, indent=1)+"\n")


if __name__ == "__main__":
    run()
