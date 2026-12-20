"""Compare all frozen forecasts against identical goals and simulator outcomes."""
import json
from pathlib import Path

import numpy as np

from .build_cascade import digest
from .build_demo import archive
from .context_data import OUT
from .demo_memory import weights
from .score_demo import contrast, value
from .score_suite import choose
from .suite_tasks import TASKS, utilities
from .suite_worlds import HELD


def pairs():
    for v in ("context", "hybrid"):
        for k in ("direct", "rollout"):
            left = k+"_"+v
            for right in ("memory_observed", "independent", k+"_parent", k+"_external",
                          left+"_blank", left+"_mismatch"):
                yield left, right
            if v == "hybrid":
                yield left, left+"_wrong_code"
                yield left, k+"_context"
        yield "rollout_"+v, "direct_"+v
    yield "memory_observed", "memory_mismatch"


def score(root=OUT/"test"):
    info = json.loads((root/"forecasts.json").read_text())
    if digest(root/"manifest.json") != info["manifest"]:
        raise ValueError("Draw changed")
    rows, worlds, chosen = {}, {}, {}
    for w in HELD:
        path = root/w/"predictions.npz"
        if digest(path) != info["files"][w]:
            raise ValueError("Forecasts changed")
        d, t = archive(root,w,"inputs"), archive(root,w,"truth")
        xy, g, a = t["target"], t["goals"], d["actions"]
        u = value(xy[None], g, a)[0]
        ref = np.zeros((*xy.shape[:-1], 1, 6), np.float32)
        ref[..., 0, :2] = xy
        np.testing.assert_allclose(u, utilities(ref, d["scene"], a, g, TASKS), atol=1e-6)
        chosen[w+"_truth"] = u
        inside = (weights(a, d["demo_actions"]) >= 0).all(-1)
        tab, detail = {}, {}
        with np.load(path) as f:
            for method in f.files:
                p = f[method]
                ids = choose(value(p, g, a), a)
                hits = np.take_along_axis(u[None], ids, -1)[..., 0]
                chosen[w+"_"+method] = ids[..., 0].astype(np.uint8)
                error = np.linalg.norm(p-xy, axis=-1)
                tab[method] = hits.mean((2,3))
                detail[method] = dict(utility=float(hits.mean()), mean_error_m=float(error.mean()),
                    terminal_m=float(error[..., -1].mean()), seed_means=tab[method].mean(1).tolist(),
                    tasks=dict(zip(TASKS, hits.mean((0,1,3)).tolist())),
                    inside_error_m=float(error[:, inside].mean()), outside_error_m=float(error[:, ~inside].mean()))
        worlds[w] = dict(methods=detail, ceiling=float(u.max(-1).mean()), random=float(u.mean()),
                         inside=float(inside.mean()))
        rows[w] = tab
        print(w, {k:round(r["utility"],4) for k,r in detail.items()}, flush=True)
    summary = dict(worlds=worlds, aggregate={}, comparisons={}, excluding_field={},
                   forecasts=digest(root/"forecasts.json"), scorer=digest(Path(__file__)))
    for key in tab:
        methods = [worlds[w]["methods"][key] for w in HELD]
        summary["aggregate"][key] = dict(
            utility=float(np.mean([m["utility"] for m in methods])),
            tasks={t: float(np.mean([m["tasks"][t] for m in methods])) for t in TASKS},
            mean_error_m=float(np.mean([m["mean_error_m"] for m in methods])))
    for left, right in pairs():
        key = left+"_minus_"+right
        comp = contrast(rows,left,right)
        summary["comparisons"][key] = comp
        if right == "memory_observed" or right in ("direct_context","direct_hybrid"):
            summary["excluding_field"][key] = contrast(
                {w:v for w,v in rows.items() if w != "field"}, left, right)
        print(left, "-", right, round(comp["gain"],5), np.round(comp["ci"],5))
    np.savez_compressed(root/"choices.npz", **chosen)
    summary["choices_sha256"] = digest(root/"choices.npz")
    (root/"summary.json").write_text(json.dumps(summary, indent=2)+"\n")


if __name__ == "__main__":
    score()
