"""Reconstruct active checks without PyTorch, learned weights or simulator access."""
from pathlib import Path
import json
import numpy as np

ROOT = Path("docs/evidence/active-recheck")


def info(name):
    return json.loads((ROOT/(name+".json")).read_text())


def check_sets(y):
    score = info("scores")
    with np.load(ROOT/"frames.npz") as f:
        before = f["before"]
        after = f["centre"]
        # Derive teaching labels from true centred reference pictures.
        displays = f["dev"]
        bits = lambda img: np.packbits((img[..., 24, :, :] > 220).all(-1), axis=-1)
        key = bits(displays[0, 0])
        labels = (bits(after)[:, None] == key).all(-1)
        assert (labels.sum(1) == 1).all()
        mask = {}
        for x, c in zip(bits(before), labels.argmax(1)):
            mask[bytes(x)] = mask.get(bytes(x), 0) | 1 << int(c)
        assert all(mask[bytes(x)] == k for x, k in zip(bits(displays).reshape(-1, 8),
                                                      f["masks"][0].ravel()))
        assert np.all(f["masks"] == f["masks"][0])
        assert np.all(f["raw"] == f["raw"][0])
        assert np.array_equal(displays[:, 1, 0], displays[:, 1, 1])
    for mode in ("mixed", "identity", "clean"):
        with np.load(ROOT/f"{mode}.npz") as f:
            clips, h = f["clipped"], f["harness"]
            buy, choices, estimates = f["buy"], f["choice"], f["pred"]
            prior, counts = f["prior"], f["count"]
            report = f["report"]
            pattern = f["allowed"]
            splits = f["splits"]
        # Direct groupings by actual observed pixels. Each group contains
        # exactly the tables indistinguishable to an initial observer.
        expected = np.zeros_like(splits)
        for i in range(len(h)):
            actual = h[i, np.arange(6), y[:, :6]]
            raw = displays[i, clips[i], np.arange(4)[:, None]]
            ids = np.stack([np.unique(x.reshape(4, -1), axis=0, return_inverse=True)[1].reshape(4)
                            for x in raw.transpose(1, 0, 2, 3, 4)])
            key = ids[np.arange(6), actual] @ 4**np.arange(6)
            first = np.full(len(y), len(y))
            np.minimum.at(first, key, np.arange(len(y)))
            assert np.array_equal(prior[i], first[key])
            assert np.array_equal(counts[i], np.bincount(key)[key])
            for j in range(30):
                pair = 4*key + y[:, j]
                different = np.bincount(pair, minlength=len(y)*4).reshape(-1, 4) > 0
                expected[i, :, j] = different.sum(1)[key]
            assert np.array_equal(choices[i], expected[i].argmax(1))
            assert np.array_equal(buy[i], (expected[i].max(1)-1)*10 > counts[i])
            label = y[np.arange(len(y)), choices[i]]
            assert np.array_equal(report[i], np.where(buy[i], label, -1))
            second = 4*key + np.where(buy[i], label, 0)
            best = np.full(len(y)*4, len(y))
            np.minimum.at(best, second, np.arange(len(y)))
            assert np.array_equal(estimates[i], best[second])
        assert np.array_equal(expected, splits)
        report = score[mode]["total"]
        assert report["corrections"] == int(((estimates == np.arange(len(y))) &
                                              (prior != np.arange(len(y)))).sum())
        assert report["purchases"] == int(buy.sum())
        correct = estimates == np.arange(len(y))
        assert report["rows"]["active"]["accuracy"] == correct.mean()
        assert np.all(~(prior == np.arange(len(y))) | correct)
        if mode == "mixed":
            assert np.all(correct[counts == 4])
            assert np.array_equal(counts, 2**((pattern & (pattern-1)) > 0).sum(2))
            for prefix in ("", "balanced-"):
                with np.load(ROOT/(prefix+"learned.npz")) as results:
                    for name, row in info(prefix+"learned").items():
                        q = results[name+"_actions"].reshape(counts.shape)
                        final = results[name+"_pred"].reshape(counts.shape)
                        for group, which in (("overall", counts > 0), ("two", counts == 4)):
                            assert row[group]["correct"] == int(((final == np.arange(len(y))) & which).sum())
                            assert row[group]["paid"] == int(((q >= 0) & which).sum())
                        if prefix:
                            assert (q[counts == 1] < 0).all()


def check_streams(y):
    with np.load(ROOT/"drift.npz") as data:
        for block in ("shift", "clean"):
            stats = info("drift")[block]
            assert (data[block+"_pred"] == np.arange(len(y))).mean() == stats["active"]
            assert (data[block+"_query"] >= 0).mean() == stats["paid"]
    for file in ("streams", "hybrid", "return"):
        with np.load(ROOT/(file+".npz")) as data:
            ids = data["worlds"]
            for block, results in info(file).items():
                for key, record in ({"": results} if file == "streams" else results).items():
                    if key == "target_minus_uniform":
                        continue
                    prefix = block+"_"+(key+"_" if key else "")
                    q = data[prefix+"query"]
                    paid = q >= 0
                    assert (q >= -1).all() and (q < 30).all()
                    stored = data[prefix+("receipt" if file == "streams" else "observed")]
                    assert np.array_equal(stored, np.where(paid, y[ids, q], -1))
                    exact = data[prefix+"pred"] == ids
                    if file == "return":
                        rows = np.arange(len(ids))[:, None]
                        times = data["end"][:, None]+np.arange(32)
                        assert np.isclose(exact[rows, times].mean(), record["window"])
                        assert np.isclose(paid.mean(), record["extra"])
                        assert np.isclose((exact-.1*paid).mean(), record["net"])
                    else:
                        assert np.isclose(exact[:, 32:].mean(), record["active"])
                        assert np.isclose(exact[:, -32:].mean(), record["late" if file=="streams" else "last"])
                        assert np.isclose((exact-.1*paid)[:, 32:].mean(), record["net"])


def check_sparse(y):
    power = 4**np.arange(6)
    inverse = (y[:, :6] @ power).argsort()
    with np.load(ROOT/"sparse.npz") as bank:
        ids = bank["ids"]
        rows = np.arange(len(ids))
        shown = y[bank["twins"], :6]
        correct = y[ids, :6]
        change = shown != correct
        assert np.all(shown[change] == (correct[change]+1)%4)
        assert np.array_equal(inverse[shown @ power], bank["twins"])
        for seed, record in info("sparse").items():
            assert np.array_equal(bank[seed+"_fault_score"], bank[seed+"_twin_score"])
            for name in ("fault", "healthy", "twin"):
                key = seed+"_"+name+"_"
                history = correct if name == "healthy" else shown
                last = history[:, -1]
                truth = shown[:, -1] if name == "twin" else correct[:, -1]
                score = bank[key+"score"]
                q = np.where(score.max(1) > .1, score.argmax(1), -1)
                paid = q >= 0
                assert np.array_equal(q, bank[key+"learned_query"])
                assert np.array_equal(bank[key+"receipt"], np.where(paid, truth[rows, q], -1))
                counts = (history.reshape(len(ids), -1, 1) == last[:, None, :]).sum(1)
                popular = counts.argmax(1)
                assert np.isclose(record[name]["calibration"]["brier"],
                                  np.mean((score-(last != truth))**2))
                for policy, action in dict(passive=np.full(len(q), -1), learned=q,
                        random=np.where(paid, bank["field"], -1),
                        mode=np.where(paid, popular, -1), always_mode=popular,
                        shuffled=bank[key+"shuffled_query"]).items():
                    m = record[name][policy]
                    changed = last.copy()
                    take = action >= 0
                    idx = rows[take], action[take]
                    changed[idx] = truth[idx]
                    if policy == "learned":
                        assert np.array_equal(inverse[changed @ power], bank[key+"prediction"])
                    assert m["found"] == (changed != last).any(1).mean()
                    assert m["buy"] == take.mean()
                    assert m["exact"] == (changed == truth).all(1).mean()
                    assert np.isclose(m["net"], m["exact"]-.1*m["buy"])


def run():
    with np.load(ROOT.parent/"active-calibration"/"family.npz") as data:
        y = data["answers"][:, info("scores")["order"]]
    check_sets(y)
    check_streams(y)
    check_sparse(y)
    print("Verified RGB equivalence classes, all 30 test partitions, selected reports, "
          "25 learned policy scores, stream receipts, recovery windows and matched healthy twins.")


if __name__ == "__main__":
    run()
