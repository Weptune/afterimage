"""Use occasional reference observations to expose frequency-preserving errors."""
from functools import lru_cache
import json
import numpy as np
from scripts.active_recheck import library, lookup, POW, PRICE, OUT, N
from scripts.recheck_monitor import alarms, DIRECTIONS, HORIZON
from scripts.recheck_drift import strategy, read_frames


@lru_cache(maxsize=128)
def one_way(a, b, mistakes):
    y, _ = library()
    counts = np.eye(4, dtype=int)
    counts[b, b], counts[b, a] = 8-mistakes, mistakes
    prior, post, value, status = strategy(y, np.tile(np.arange(4), (6, 1)), counts)
    act = np.where(value.max(1)-status > PRICE, value.argmax(1), -1)
    return prior, act, post[np.arange(N), act]


def run_policy(observations, random_j, take, trigger, y, guard="frozen"):
    """The caller hides the fault, the time of change and the current true wiring."""
    raised, target, _ = alarms(observations)
    codes = observations @ POW
    inverse = lookup(y)
    pred = inverse[codes].astype(np.int16)
    query = np.full(codes.shape, -1, np.int8)
    observed = query.copy()
    phase = np.zeros_like(pred, dtype=np.uint8)
    for i, stream in enumerate(observations):
        state = 0
        audits = errors = 0
        for t, x in enumerate(stream):
            phase[i, t] = state
            if state == 5:
                continue
            j = -1
            if state == 0:
                # Spend at most eight targeted checks before a contradiction.
                if trigger != "periodic" and 0 <= raised[i] <= t and audits < 8:
                    hits = np.flatnonzero(x == target[i])
                    if len(hits):
                        j = hits[0]
                        audits += 1
                if j < 0 and trigger != "monitor" and t % 16 == 15:
                    j = random_j[i, t]
            elif state in (1, 2):
                hits = np.flatnonzero(x == (a if state == 1 else b))
                if len(hits):
                    j = hits[0]
            elif state == 3:
                pred[i, t] = inverse[reverse[x] @ POW]
                if guard != "frozen" and (guard == "always" or (t-diagnosed) % 4 == 0):
                    affected = np.flatnonzero(reverse[x] != x)
                    if len(affected):
                        j = random_j[i, t] if guard == "uniform" else affected[0]
            else:
                key = codes[i, t]
                pred[i, t] = prior[key]
                j = action[key]
            if j < 0:
                continue
            response = take(i, t, j)
            query[i, t], observed[i, t] = j, response
            if state == 3:
                # Ask where the current correction and the original camera disagree.
                if response == x[j] and reverse[x[j]] != x[j]:
                    state = 5
                    pred[i, t] = inverse[codes[i, t]]
                continue
            if state == 4:
                pred[i, t] = posterior[key, response]
                continue
            x2 = x.copy()
            x2[j] = response
            pred[i, t] = inverse[x2 @ POW]
            if state == 0 and response != x[j]:
                a, b = int(response), int(x[j])
                state = 1
            elif state == 1:
                if response == b:
                    reverse = np.arange(4)
                    reverse[[a, b]] = [b, a]
                    state = 3
                    diagnosed = t
                else:
                    state, audits, errors = 2, 0, 0
            elif state == 2:
                audits += 1
                errors += int(response != b)
                if audits == 8:
                    prior, action, posterior = one_way(a, b, errors)
                    state = 4
    return dict(pred=pred, query=query, observed=observed, phase=phase)


def run():
    y, _ = library()
    with np.load(OUT/"drift.npz") as data:
        frames = data["frames"]
    labels = read_frames(frames.reshape(-1, 48, 64, 3)).reshape(-1, 4)
    rng = np.random.default_rng(4917)
    n = len(DIRECTIONS)*64
    worlds = rng.integers(N, size=(n, HORIZON))
    j = rng.integers(6, size=worlds.shape)
    actual = y[worlds, :6]
    fault = rng.integers(2, size=actual.shape).astype(bool)
    a, b = np.repeat(DIRECTIONS, 64, axis=0).T[:, :, None, None]
    changed = np.arange(HORIZON)[None, :, None] >= 32
    swap = np.where(changed & (actual == a), b, np.where(changed & (actual == b), a, actual))
    modes = dict(clean=actual, shift=np.where(changed & fault & (actual == a), b, actual),
                 swap=swap, restored=np.where(np.arange(HORIZON)[None, :, None] >= 96, actual, swap))
    summary = {}
    rows = dict(worlds=worlds, random_j=j)

    def take(i, t, k):
        return labels[i%64, y[worlds[i, t], k]]

    for name, display in modes.items():
        readings = labels[np.arange(n)[:, None, None]%64, display]
        rows[name+"_readings"] = readings
        block = {}
        prior = lookup(y)[readings @ POW]
        baseline = prior == worlds
        for trigger in ("monitor", "periodic", "hybrid"):
            r = run_policy(readings, j, take, trigger, y)
            good = r["pred"] == worlds
            paid = r["query"] >= 0
            sub = np.s_[:, 32:]
            delta = good[sub].mean(1) - baseline[sub].mean(1)
            idx = np.random.default_rng(4918).integers(len(good), size=(5000, len(good)))
            block[trigger] = dict(passive=float(baseline[sub].mean()), active=float(good[sub].mean()),
                                  passive_last=float(baseline[:, -32:].mean()),
                                  last=float(good[:, -32:].mean()), extra=float(paid[sub].mean()),
                                  net=float((good[sub]-PRICE*paid[sub]).mean()),
                                  corrections=int((good[sub] & ~baseline[sub]).sum()),
                                  spoiled=int((baseline[sub] & ~good[sub]).sum()),
                                  paid_all=int(paid.sum()), diagnosed=int((r["phase"][:, -1] >= 3).sum()),
                                  ci=np.quantile(delta[idx].mean(1), [.025, .975]).tolist())
            rows.update({f"{name}_{trigger}_{key}": v for key, v in r.items()})
            print(name, trigger, *(round(block[trigger][k], 4)
                  for k in ("passive", "active", "last", "extra", "net", "diagnosed")), flush=True)
        summary[name] = block
    (OUT/"hybrid.json").write_text(json.dumps(summary, indent=1)+"\n")
    np.savez_compressed(OUT/"hybrid.npz", **rows)


if __name__ == "__main__":
    run()
