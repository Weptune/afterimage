"""Score a committed prediction archive without opening checkpoints."""
import argparse
import json
from pathlib import Path

import numpy as np

from .build_cascade import digest
from .build_demo import OUT, archive
from .demo_memory import weights
from .score_suite import choose, realized
from .suite_tasks import TASKS, utilities
from .suite_worlds import HELD


def value(path, goals, actions):
    """Vectorized suite rewards for centered markers. [seed,layout,task,query,action]."""
    xy = path[:, :, None]
    way = goals[None, :, :, None, :2]
    end = goals[None, :, :, None, 2:4]
    norm = lambda v: np.linalg.norm(v, axis=-1)
    bell = lambda x: np.exp(-.5*x**2)
    place = bell(norm(xy[..., -1, :]-end)/.105)
    meet = bell(norm(xy[..., 11, :]-way)/.080)
    visit = bell(norm(xy[..., 6:14, :]-way[..., None, :]).min(-1)/.105)
    speed = norm(np.diff(xy[..., -4:, :], axis=-2)).mean(-1)/.05
    handoff = .48*visit+.52*bell((speed-goals[None, :, :, None, 4])/.21)
    closest = norm(xy[..., 11:, :]-end[..., None, :]).min(-1)
    clear = .8*(1-bell(closest/.22))+.2*bell(norm(actions)[None,:,None]/1.2)
    depart = .45*visit+.55*bell((norm(xy[..., -1, :]-way)-.27)/.115)
    return np.stack([place, meet, handoff, clear, depart], axis=2)


def contrast(rows, left, right, draws=10000):
    rng = np.random.default_rng(18122686)
    boot, seeds, worlds = [], [], {}
    for world, table in rows.items():
        d = table[left]-table[right]
        means = d.mean(0)
        idx = rng.integers(len(means), size=(draws, len(means)))
        samples = means[idx].mean(1)
        worlds[world] = dict(gain=float(d.mean()), ci=np.quantile(samples, [.025,.975]).tolist())
        boot.append(samples)
        seeds.append(d.mean(1))
    return dict(gain=float(np.mean(seeds)), ci=np.quantile(np.mean(boot,0), [.025,.975]).tolist(),
                per_seed=np.mean(seeds,0).tolist(), worlds=worlds)


def score(root):
    info = json.loads((root/"forecasts.json").read_text())
    if digest(root/"manifest.json") != info["manifest"]:
        raise ValueError("Draw changed")
    rows, result, chosen, errors = {}, {}, {}, {}
    for w in HELD:
        path = root/w/"predictions.npz"
        if digest(path) != info["files"][w]:
            raise ValueError("Forecasts changed")
        d = archive(root, w, "inputs")
        t = archive(root, w, "truth")
        xy, g, a = t["target"], t["goals"], d["actions"]
        u = value(xy[None], g, a)[0]
        reference = np.zeros((*xy.shape[:-1], 1, 6), np.float32)
        reference[..., 0, :2] = xy
        np.testing.assert_allclose(u, utilities(reference, d["scene"], a, g, TASKS), atol=1e-6)
        chosen[w+"_truth"] = u
        inside = (weights(a, d["demo_actions"]) >= 0).all(-1)
        tab, motion = {}, {}
        detail = {}
        with np.load(path) as f:
            for method in f.files:
                p = f[method]
                scores = value(p, g, a)
                hits = realized(u, scores, a)
                ids = choose(scores, a)[..., 0]
                chosen[w+"_"+method] = ids.astype(np.uint8)
                error = np.linalg.norm(p-xy,axis=-1)
                motion[method] = error.mean((2, 3), dtype=float)
                tab[method] = hits.mean((2, 3))
                detail[method] = dict(utility=float(hits.mean()), mean_error_m=float(motion[method].mean()),
                    terminal_m=float(error[..., -1].mean()), seed_means=tab[method].mean(1).tolist(),
                    tasks=dict(zip(TASKS, hits.mean((0,1,3)).tolist())),
                    inside_error_m=float(error[:, inside].mean()), outside_error_m=float(error[:, ~inside].mean()))
        result[w] = dict(methods=detail, ceiling=float(u.max(-1).mean()), random=float(u.mean()),
                         inside=float(inside.mean()))
        rows[w], errors[w] = tab, motion
        print(w, {k:round(r["utility"],4) for k,r in detail.items()}, flush=True)
    matched = [(k+"_three", k+"_"+alt) for k in ("direct","rollout")
               for alt in ("zero","one","mismatch")]
    matched += [(k+"_three","memory_observed") for k in ("direct","rollout")]
    matched += [("rollout_three","direct_three"), ("rollout_zero","direct_zero"),
                ("memory_observed","memory_mismatch")]
    summary = dict(worlds=result, aggregate={}, comparisons={})
    for key in tab:
        summary["aggregate"][key] = dict(utility=float(np.mean([r[key] for r in rows.values()])),
             mean_error_m=float(np.mean([r[key] for r in errors.values()])))
    for left, right in matched:
        comp = contrast(rows,left,right)
        summary["comparisons"][left+"_minus_"+right] = comp
        print(left, "-", right, round(comp["gain"],5), np.round(comp["ci"],5))
    # Does observation improve the recurrent model more than the direct model?
    for r in rows.values():
        for k in ("rollout", "direct"):
            r[k+"_effect"] = r[k+"_three"]-r[k+"_zero"]
    summary["adaptation_difference"] = contrast(rows,"rollout_effect","direct_effect")
    print("Overall", summary["aggregate"], "interaction", summary["adaptation_difference"])
    np.savez_compressed(root/"choices.npz", **chosen)
    summary["choices_sha256"] = digest(root/"choices.npz")
    (root/"summary.json").write_text(json.dumps(summary, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    score(args.out)
