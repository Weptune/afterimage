"""Post-score diagnostics on frozen checkpoints. No updates or model selection."""
import json
import numpy as np
import torch

from .draw_transfer import frozen
from .report_transfer import DOC
from .score_suite import aggregate, metrics, read_data
from .suite_tasks import TASKS, utilities
from .suite_worlds import WORLDS, HELD
from .train_transfer import load
from .transfer_models import KINDS, SEEDS, OUT, predict


def check(out=OUT):
    frozen(out)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    models = {k:[load(out, k, seed) for seed in SEEDS] for k in KINDS}
    cold = max(float(m.edge[0].weight[:, -7:].abs().max().detach()) for group in models.values()
               for m in group)
    assert cold == 0.
    results, differences = {}, {}
    for w in WORLDS:
        obs, goals, tasks, u, truth = read_data(out/"evaluation"/"test"/w)
        indices = np.array([0, 11, 77, 255])
        full = obs.data
        obs.data = {k:v[indices].copy() for k,v in full.items()}
        for k in KINDS:
            with np.load(out/k/(w+".npz")) as archive:
                saved = archive["paths"][:, indices]
            for i, net in enumerate(models[k]):
                np.testing.assert_allclose(predict(net, obs), saved[i], rtol=1e-4, atol=1e-5)
        if w in HELD[1:]:
            differences[w] = {}
            for k in KINDS:
                deltas = []
                for net in models[k]:
                    obs.data["scene"] = full["scene"][indices].copy()
                    original = predict(net, obs)
                    obs.data["scene"][:, 6:] = 0.
                    erased = predict(net, obs)
                    deltas.append(float(np.max(abs(erased-original))))
                differences[w][k] = deltas
                assert max(deltas) == 0.
        obs.data = full
        estimates = np.stack([utilities(predict(m, obs, feedback=False), full["scene"],
                                        full["actions"], goals, TASKS) for m in models["rollout"]])
        detail, selected = metrics(u, estimates, full["actions"])
        results[w] = {task: detail[i] for i, task in enumerate(tasks)}
        print(w, round(float(selected.mean()), 5), flush=True)
    summary = dict(max_unused_weight=cold, max_path_change_by_seed=differences,
                   feedback_disabled=dict(cells=aggregate(results), worlds=results))
    print(summary["feedback_disabled"]["cells"])
    (DOC/"diagnostics.json").write_text(json.dumps(summary, indent=2)+"\n")


if __name__ == "__main__":
    check()
