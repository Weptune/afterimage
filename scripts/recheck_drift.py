"""A display that looks normal can nevertheless report the wrong source."""
import json
import numpy as np
from afterimage import fourdoor as fd
from afterimage.splits import allocate
from scripts.active_recheck import library, lookup, OUT, CAL, PRICE, POW, N, BITS, groups
from scripts.wiring_sensor import sensor
from scripts.wiring_patches import patches, read


def displays(layout):
    return np.stack([sensor(layout, 0., j) for j in range(4)])


def read_frames(frames):
    weights = json.loads((CAL/"patches.json").read_text())["weights"]
    z = patches(frames)
    votes = np.stack([read(z, np.array(w)) for w in weights.values()])
    assert np.all(votes == votes[0])
    return votes[0]


def audit():
    rng = np.random.default_rng(4912)
    train = [fd.Layout.from_seed(allocate("active/train", i, stream=6)) for i in range(128)]
    shown = np.stack([displays(l) for l in train])
    actual = rng.integers(4, size=128)
    failure = rng.integers(2, size=128).astype(bool)
    report = np.where(failure & (actual == 2), 1, actual)
    index = np.arange(128)
    before, after = shown[index, report], shown[index, actual]
    x, z = read_frames(before), read_frames(after)
    hist = np.zeros((4, 4), np.int32)
    np.add.at(hist, (x, z), 1)
    np.savez_compressed(OUT/"audit.npz", before=before, after=after, x=x, z=z)
    return hist, int(np.where(x != z)[0][0])+1


def strategy(y, harness, counts):
    # Index rows by the visible six-symbol string. Neither camera faults
    # nor the current simulator world are inputs to strategy design.
    seen = (np.arange(N)[:, None] // POW) % 4
    weights = counts[seen[:, :, None], harness]
    allowed = ((weights > 0) @ BITS).astype(np.uint8)
    prior = np.empty(N, np.int16)
    response = np.full((N, 30, 4), -1, np.int16)
    expected = np.empty((N, 30))
    confidence = np.empty(N)
    for ids, cands in groups(allowed, lookup(y)):
        predicted = y[cands]
        w = weights[ids]
        prob = (w/w.sum(2, keepdims=True))[np.arange(len(ids))[:, None, None],
                                          np.arange(6), predicted[:, :, :6]].prod(2)
        confidence[ids] = prob.max(1)
        prior[ids] = cands[np.arange(len(ids)), prob.argmax(1)]
        best = np.zeros((len(ids), 30, 4))
        # For each follow-up and each answer retain the most probable wire
        # table with that answer. Impossible answers keep the refusal value.
        for j in range(cands.shape[1]):
            index = (np.arange(len(ids))[:, None], np.arange(30), predicted[:, j])
            better = prob[:, j, None] > best[index]
            best[index] = np.maximum(prob[:, j, None], best[index])
            response[ids[:, None], np.arange(30), predicted[:, j]] = np.where(
                better, cands[:, j, None], response[ids[:, None], np.arange(30), predicted[:, j]])
        expected[ids] = best.sum(2)
    return prior, response, expected, confidence


def evaluate(y, harness, fault, readout, policy):
    prior, response, expected, confidence = policy
    sources = harness[np.arange(6), y[:, :6]]
    visible = readout[np.where((sources == 2) & fault, 1, sources)]
    code = visible @ POW
    old = prior[code]
    best = expected[code].argmax(1)
    purchase = expected[code].max(1) - confidence[code] > PRICE
    direct = expected[code, :6].argmax(1)
    # Scorer executes each action separately for matched controls.
    end = response[code[:, None], np.arange(30), readout[y]]
    truth = np.arange(N)
    active = np.where(purchase, end[truth, best], old)
    fixed = np.where(purchase[:, None], end, old[:, None])
    return dict(code=code, prior=old, query=np.where(purchase, best, -1).astype(np.int8),
                pred=active, direct=fixed[truth, direct], always=end[truth, best],
                fixed_counts=(fixed == truth[:, None]).sum(0), confidence=confidence[code])


def summarize(t):
    old = t["prior"] == np.arange(N)
    final = t["pred"] == np.arange(N)
    paid = t["query"] >= 0
    return dict(passive=float(old.mean()), active=float(final.mean()),
                paid=float(paid.mean()), net=float(final.mean()-PRICE*paid.mean()),
                direct=float((t["direct"] == np.arange(N)).mean()),
                fixed=float(t["fixed_counts"].sum(0).max()/old.size),
                always=float((t["always"] == np.arange(N)).mean()),
                corrections=int((~old & final).sum()), spoiled=int((old & ~final).sum()),
                pre_errors=int((~old).sum()), flagged=int((paid & ~old).sum()))


def run():
    hist, first = audit()
    y, _ = library()
    rng = np.random.default_rng(4913)
    harness = rng.random((64, 6, 4)).argsort(2)
    fault = rng.integers(2, size=(64, 6)).astype(bool)
    frames = np.stack([displays(fd.Layout.from_seed(allocate("active/dev", 23100+i))) for i in range(64)])
    decoded = read_frames(frames.reshape(-1, 48, 64, 3)).reshape(64, 4)
    assert (decoded == np.arange(4)).all() and (frames[:, :, 24] > 220).all(-1).any(-1).all()
    result = dict(first=first, observations=hist.tolist())
    records = dict(harness=harness, fault=fault, frames=frames)
    runs = {"shift": [], "clean": []}
    no_audit = []
    for h, f, r in zip(harness, fault, decoded, strict=True):
        policy = strategy(y, h, hist)
        for mode, failure in (("shift", f), ("clean", False)):
            runs[mode].append(evaluate(y, h, failure, r, policy))
        # Frozen clean calibration has singleton supports on every observed
        # image. All answers are valid. Its value for every query is zero.
        seen = runs["shift"][-1]["code"][:, None] // POW % 4
        naive = h.argsort(1)[np.arange(6), seen]
        no_audit.append(lookup(y)[naive @ POW])
    records["before"] = np.stack(no_audit)
    result["before"] = float((records["before"] == np.arange(N)).mean())
    for mode, data in runs.items():
        t = {key: np.stack([r[key] for r in data]) for key in data[0]}
        result[mode] = summarize(t)
        records.update({mode+"_"+k: v for k, v in t.items()})
    print(result)
    (OUT/"drift.json").write_text(json.dumps(result, indent=1)+"\n")
    np.savez_compressed(OUT/"drift.npz", **records)


if __name__ == "__main__":
    run()
