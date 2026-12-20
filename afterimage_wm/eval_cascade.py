"""Compare frozen models on the same fresh menus. Report family-paired effects."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from .audit_cascade import audit, shortcuts
from .build_cascade import digest
from .cascade import TRIPLES
from .cascade_models import (KINDS, OUT, SEEDS, Predictor, coordinates, features,
                             labels, predict, tensor)
from .holdout_cascade import frozen
from .score_cascade import bootstrap, choose, evaluate, take


@torch.inference_mode()
def profile(model, x, g):
    # One decision, one goal, 67 candidate executions. Input tensors resident.
    xx, gg = x[0, 0, 0], g[0, 0, 0, :, :1]
    gather = torch.as_tensor(TRIPLES, device=x.device)
    mac = []

    def count(layer, args, y):
        mac.append(y.numel()*layer.in_features)

    hooks = [layer.register_forward_hook(count) for layer in model.modules()
             if isinstance(layer, torch.nn.Linear)]

    def menu():
        logits, _ = model(xx, gg)
        return logits[:, 0].sigmoid()[gather].mean(-1)

    menu()
    for h in hooks:
        h.remove()
    for _ in range(30):
        menu()
    torch.cuda.synchronize()
    start_mem = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    samples = []
    for _ in range(100):
        start = time.perf_counter()
        menu()
        torch.cuda.synchronize()
        samples.append(1000*(time.perf_counter()-start))
    return dict(linear_macs=sum(mac), median_ms=float(np.median(samples)),
                p90_ms=float(np.percentile(samples, 90)),
                extra_bytes=torch.cuda.max_memory_allocated()-start_mem,
                weights_bytes=sum(p.numel()*p.element_size() for p in model.parameters()))


@torch.inference_mode()
def motion_stats(model, x, g, p, c):
    states = []
    for a, b in zip(x.reshape(-1, 7).split(4096), g.reshape(-1, 2, 1).split(4096)):
        states.append(model(a, b)[1].cpu().numpy())
    pred = np.concatenate(states)
    delta = (pred[..., :24]-p).reshape(-1, 15, 4, 2)*100
    err = np.linalg.norm(delta, axis=-1)
    contact = pred[..., 24:] > 0
    return dict(mean_mm=float(err.mean(dtype=float)),
                target_final_mm=float(err[:, -1, -1].mean(dtype=float)),
                contact_f1=float(2*(contact & c).sum()/(contact.sum()+c.sum())))


def paired(a, b):
    # a,b both [seed, family, start, kick, goal]. Resample families only.
    diff = a-b
    gains = diff.reshape(len(diff), -1).mean(1)
    # Opposite one-third gains can leave a tiny floating point residue in a tie.
    gains[np.abs(gains) < 1e-14] = 0.
    return dict(mean=float(diff.mean()), ci95=bootstrap(diff.mean(0)),
                positive_seeds=int((gains > 0).sum()), by_seed=gains.tolist(),
                per_seed_ci95=[bootstrap(row) for row in diff],
                won=int((diff > 0).sum()), tied=int((diff == 0).sum()),
                lost=int((diff < 0).sum()))


def score(out):
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    lock = frozen(out)
    stamp = json.loads((out/"holdout.json").read_text())
    folder = out/"test"/"transfer3"
    manifest = json.loads((folder.parent/"manifest.json").read_text())
    if stamp["lock"] != digest(out/"locked.json") or stamp["seed"] != manifest["seed"]:
        raise ValueError("Test set does not match the holdout draw")
    coords = coordinates(folder, True)
    if len(coords[0]) != lock["config"]["families"]:
        raise ValueError("Incomplete evaluation")
    x, g = [tensor(arr, "cuda") for arr in features(*coords)]
    models, forecasts, timings = {}, {}, {}
    for k in KINDS:
        models[k], forecasts[k], timings[k] = [], [], []
    forecasts["feedback_off"] = []
    for seed in SEEDS:
        for k in KINDS:
            net = Predictor(k).to("cuda")
            net.load_state_dict(torch.load(out/f"{k}_{seed}.pt", map_location="cuda", weights_only=True))
            models[k].append(net.eval())
            forecasts[k].append(predict(net, x, g))
            timings[k].append(profile(net, x, g))
            if k == "rollout":
                forecasts["feedback_off"].append(predict(net, x, g, False))
    forecasts = {k: np.stack(rows) for k, rows in forecasts.items()}
    # Commit predictions before opening labels. The optional ablation reuses the rollout weights.
    if (out/"forecasts.npz").exists():
        with np.load(out/"forecasts.npz") as prior:
            if prior["public_sha256"].item() != digest(folder/"public.npz"):
                raise ValueError("Existing forecasts for different inputs")
            for k, rows in forecasts.items():
                np.testing.assert_array_equal(prior[k], rows)
    else:
        np.savez_compressed(out/"forecasts.npz", **forecasts, seeds=SEEDS, mode="geometry",
                            public_sha256=digest(folder/"public.npz"))
    truth, p, c = labels(folder, coords[0])
    truth = truth.swapaxes(-2, -1)
    u = truth[..., TRIPLES].mean(-1)
    best = u.max(-1)
    anchor = take(u, shortcuts(*coords)["inverse"])
    metrics, chosen, errors, summary = {}, {}, {}, {}
    for k, pred in forecasts.items():
        records, scores = zip(*(evaluate(truth, row) for row in pred))
        chosen[k] = np.array(scores)
        errors[k] = np.stack([np.mean((row-u)**2, -1) for row in pred])
        metrics[k] = records
        summary[k] = {field:float(np.mean([r[field] for r in records]))
                      for field in ("success", "regret", "nominal", "solvable_success", "utility_mse")}
        summary[k]["hits"] = [r["executions"] for r in records]
        summary[k]["missed_optimum"] = (chosen[k] < best).sum((1, 2, 3, 4)).tolist()
        if k in timings:
            summary[k].update({field:float(np.median([r[field] for r in timings[k]]))
                               for field in timings[k][0]})
        print(k, summary[k], flush=True)
    motion = {k: [motion_stats(m, x, g, p, c) for m in models[k]]
              for k in ("parallel", "rollout")}
    gains = {k: paired(chosen["rollout"], v) for k, v in chosen.items() if k != "rollout"}
    gains["inverse"] = paired(chosen["rollout"], anchor[None])
    mse = {k: paired(errors["rollout"], errors[k]) for k in ("parallel", "utility")}
    primary = gains[lock["comparator"]]
    gate = lock["config"]["gate"]
    passed = (primary["mean"] >= gate["gain"] and primary["ci95"][0] > gate["lower_ci_above"]
              and primary["positive_seeds"] >= gate["positive_seeds"])
    print("Primary vs", lock["comparator"], primary, "passed", passed, flush=True)
    oracle = dict(ceiling=float(best.mean()), hits=int(round(best.sum()*3)),
                  inverse=float(anchor.mean()), impossible=int((best == 0).sum()),
                  perfect=int((best == 1).sum()), decisions=int(best.size))
    print("Reference", oracle)
    result = dict(summary=summary, reference=oracle, audit=audit(folder), timing=timings,
                  motion=motion, metrics=metrics, rollout_minus=gains, utility_mse_delta=mse,
                  primary=lock["comparator"], passed=passed,
                  forecasts_sha256=digest(out/"forecasts.npz"))
    (out/"summary.json").write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    score(parser.parse_args().out)
