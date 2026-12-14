"""Sequential alarm and targeted visual self-checks. No world IDs enter the controller."""
import json
from functools import lru_cache
from itertools import permutations
import numpy as np
from scripts.active_recheck import OUT, PRICE, POW, library, lookup
from scripts.recheck_drift import strategy, read_frames

DIRECTIONS = np.array(list(permutations(range(4), 2)))
HORIZON = 128


def alarms(readings):
    """Equal prior over directed one-way substitutions and change times.

    At a fixed time t, likelihoods of all onsets through t are summed in a
    recurrence, and each onset still in the future contributes exactly one.
    """
    n, steps, _ = readings.shape
    if steps > HORIZON:
        raise ValueError("monitor horizon exceeded")
    odds = np.zeros((n, len(DIRECTIONS)))
    raised = np.full(n, -1, np.int16)
    target = np.full(n, -1, np.int8)
    history = np.empty((n, steps))
    rate = np.ones((4, len(DIRECTIONS)))
    rate[DIRECTIONS[:, 0], np.arange(12)] = .5
    rate[DIRECTIONS[:, 1], np.arange(12)] = 1.5
    for t in range(steps):
        odds = (odds + 1)*rate[readings[:, t]].prod(1)
        value = (odds.mean(1) + HORIZON-t-1)/HORIZON
        history[:, t] = value
        new = (raised == -1) & (value >= 100)
        target[new] = DIRECTIONS[odds[new].argmax(1), 1]
        raised[new] = t
    return raised, target, history


def controller(readings, take, y):
    """take(stream, episode, question) returns a single paid readout."""
    raised, target, odds = alarms(readings)
    code = readings @ POW
    passive = lookup(y)[code]
    pred = passive.copy()
    query = np.full(code.shape, -1, np.int8)
    receipt = query.copy()
    audit = np.zeros_like(query, bool)

    @lru_cache(maxsize=4)
    def calibrated(label, other, errors):
        hist = np.eye(4, dtype=int)
        hist[label, label] = 8-errors
        hist[label, other] = errors
        pre, posterior, score, current = strategy(y, np.tile(np.arange(4), (6, 1)), hist)
        action = np.where(score.max(1)-current > PRICE, score.argmax(1), -1)
        return pre, action, posterior[np.arange(len(pre)), action]

    # Compress identical post-audit policies without pooling any observations.
    ready = {}
    for i in np.flatnonzero(raised >= 0):
        labels = []
        for t in range(raised[i], readings.shape[1]):
            candidates = np.flatnonzero(readings[i, t] == target[i])
            if len(candidates) == 0:
                continue
            j = candidates[0]
            report = take(i, t, j)
            audit[i, t] = True
            query[i, t] = j
            receipt[i, t] = report
            corrected = readings[i, t].copy()
            corrected[j] = report
            pred[i, t] = lookup(y)[corrected @ POW]
            labels.append(report)
            if len(labels) == 8:
                changed = [v for v in labels if v != target[i]]
                if changed and len(set(changed)) == 1:
                    ready.setdefault((target[i], changed[0], len(changed)), []).append((i, t+1))
                break
    for key, episodes in ready.items():
        pre, act, post = calibrated(*key)
        for i, start in episodes:
            for t in range(start, readings.shape[1]):
                idx = code[i, t]
                j = act[idx]
                pred[i, t] = pre[idx]
                if j >= 0:
                    query[i, t] = j
                    receipt[i, t] = take(i, t, j)
                    pred[i, t] = post[idx, receipt[i, t]]
    return dict(raised=raised, target=target, odds=odds, passive=passive, pred=pred,
                query=query, receipt=receipt, audit=audit)


def generate():
    y, _ = library()
    with np.load(OUT/"drift.npz") as data:
        photos = data["frames"]
    signals = read_frames(photos.reshape(-1, 48, 64, 3)).reshape(-1, 4)
    assert np.all(signals == np.arange(4))
    rng = np.random.default_rng(4915)
    n = 64*len(DIRECTIONS)
    worlds = rng.integers(len(y), size=(n, HORIZON))
    true = y[worlds, :6]
    potential = rng.integers(2, size=true.shape).astype(bool)
    a, b = np.repeat(DIRECTIONS, 64, axis=0).T[:, :, None, None]
    enabled = np.arange(HORIZON)[None, :, None] >= 32
    display = dict(clean=true,
                   shift=np.where(enabled & potential & (true == a), b, true),
                   swap=np.where(enabled & (true == a), b, np.where(enabled & (true == b), a, true)))
    rows = np.arange(n)[:, None]
    times = np.arange(HORIZON)
    random_j = rng.integers(6, size=worlds.shape)
    archive = dict(worlds=worlds, random_j=random_j)
    summary = {}
    for mode, visible in display.items():
        reading = signals[rows[:, :, None]%64, visible]

        def take(i, t, j):
            return signals[i%64, y[worlds[i, t], j]]

        r = controller(reading, take, y)
        q = r["query"]
        audit = r["audit"]
        found = audit & (r["receipt"] != reading[rows, times, q.clip(0, 5)])
        # Same episodes and count, but a random coordinate to audit.
        rand = reading[rows, times, random_j] != true[rows, times, random_j]
        periodic = rand[:, 15::16].any(1)
        raised = r["raised"]
        post = slice(32, None)
        paid = q[:, post] >= 0
        exact = r["pred"][:, post] == worlds[:, post]
        before = r["passive"][:, post] == worlds[:, post]
        paired = exact.mean(1)-before.mean(1)
        draws = np.random.default_rng(4916).integers(n, size=(5000, n))
        hits = found.any(1)
        first = found.argmax(1)[hits] - 31
        alerts = raised >= 32
        stats = dict(n=n, alarms=int((raised >= 0).sum()), premature=int(((raised >= 0) & ~alerts).sum()),
                     median_alarm=float(np.median(raised[alerts]-31)) if alerts.any() else None,
                     contradictions=int(hits.sum()), uniform_audit=int((rand & audit).any(1).sum()),
                     periodic=int(periodic.sum()), audit_count=int(audit.sum()),
                     median_first=float(np.median(first)) if len(first) else None,
                     passive=float(before.mean()), active=float(exact.mean()), paid=float(paid.mean()),
                     net=float((exact-PRICE*paid).mean()), corrected=int((exact & ~before).sum()),
                     spoiled=int((~exact & before).sum()),
                     early=float(before[:, -32:].mean()), late=float(exact[:, -32:].mean()),
                     ci=np.quantile(paired[draws].mean(1), [.025, .975]).tolist())
        print(mode, stats)
        summary[mode] = stats
        archive[mode+"_readings"] = reading.astype(np.uint8)
        archive.update({mode+"_"+k: v for k, v in r.items()})
    np.savez_compressed(OUT/"streams.npz", **archive)
    (OUT/"streams.json").write_text(json.dumps(summary, indent=1)+"\n")


if __name__ == "__main__":
    generate()
