"""Does a correction stay valid? Paired test of changing and persistent swaps."""
import json
import numpy as np
from scripts.recheck_hybrid import run_policy, library, OUT, PRICE, DIRECTIONS, read_frames


def run():
    y, _ = library()
    with np.load(OUT/"drift.npz") as data:
        label = read_frames(data["frames"].reshape(-1, 48, 64, 3)).reshape(-1, 4)
    rng = np.random.default_rng(4919)
    n = 768
    worlds = rng.integers(len(y), size=(n, 128))
    random_j = rng.integers(6, size=worlds.shape)
    start, end = rng.integers(16, 40, n), rng.integers(80, 97, n)
    a, b = np.repeat(DIRECTIONS, 64, axis=0).T[:, :, None, None]
    x = y[worlds, :6]
    elapsed = np.arange(128)[None, :]
    period = elapsed >= start[:, None]
    window = (elapsed >= end[:, None]) & (elapsed < end[:, None]+32)
    swapped = np.where(x == a, b, np.where(x == b, a, x))
    archive = dict(worlds=worlds, start=start, end=end, random_j=random_j)
    summary = {}

    def take(i, t, j):
        return label[i%64, y[worlds[i, t], j]]

    for mode in ("restored", "persistent"):
        condition = period if mode == "persistent" else period & (elapsed < end[:, None])
        display = np.where(condition[:, :, None], swapped, x)
        obs = label[np.arange(n)[:, None, None]%64, display]
        archive[mode+"_readings"] = obs
        results, accuracy = {}, {}
        for guard in ("frozen", "uniform", "target", "always"):
            r = run_policy(obs, random_j, take, "hybrid", y, guard)
            archive.update({f"{mode}_{guard}_{key}": v for key, v in r.items()})
            exact = worlds == r["pred"]
            paid = r["query"] >= 0
            known = r["phase"][np.arange(n), end] == 3
            accuracy[guard] = exact[window].reshape(n, 32).mean(1)
            stats = dict(window=float(exact[window].mean()), all=float(exact.mean()),
                         known=int(known.sum()), known_accuracy=float(accuracy[guard][known].mean()),
                         retired=int((r["phase"] == 5).any(1).sum()),
                         extra=float(paid.mean()), net=float((exact-PRICE*paid).mean()))
            results[guard] = stats
            print(mode, guard, stats)
        paired = accuracy["target"]-accuracy["uniform"]
        draws = np.random.default_rng(4920).integers(n, size=(5000, n))
        results["target_minus_uniform"] = dict(mean=float(paired.mean()),
                                              ci=np.quantile(paired[draws].mean(1), [.025, .975]).tolist())
        summary[mode] = results
    np.savez_compressed(OUT/"return.npz", **archive)
    (OUT/"return.json").write_text(json.dumps(summary, indent=1)+"\n")


if __name__ == "__main__":
    run()
