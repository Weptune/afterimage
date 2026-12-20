"""Train on B1.6 train, freeze, then score all layouts without checkpoint selection."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .build_gate_b16 import PROTOCOL, ROOT, SPLITS, digest, write_json
from .check_puck_layouts import FRESH_SEED
from .puck_position import OUT, SEEDS, STEPS, PuckPredictor, aim_indices, features, fit
from .score_gate_b15 import AIM, PAIRS, TRIPLETS, aim_from_rgb, bootstrap, gather


def observations(path):
    with np.load(path) as f:
        home, first, rgb, ids = (f[k] for k in ("home", "first", "rgb", "frame_ids"))
    x, rule = [], []
    for j in range(4):
        frame = rgb[ids[j, 0, 0]]
        push = first[j % 2]
        x.append(features(frame, home, push))
        rule.append(aim_from_rgb(frame, home, push))
    x = np.stack(x)
    np.testing.assert_array_equal(x[::2, :2], x[1::2, :2])
    np.testing.assert_array_equal(x[:2, 2:], x[2:, 2:])
    return x, rule


def dataset(base, spec, seen):
    manifest = base / "manifest.json"
    m = json.loads(manifest.read_text())
    assert m["protocol"] == PROTOCOL and (len(m["families"]), m["seed"]) == spec
    starts, labels, inputs, rule, limited = [], [], [], [], []
    for i, item in enumerate(m["families"]):
        layout = item["layout"]
        key = tuple(layout["home_xy"])
        if key in seen:
            raise ValueError("Duplicate layout across data")
        seen.add(key)
        frames, truth = (base / f"{k}_{i:03d}.npz" for k in ("frames", "truth"))
        for path in (frames, truth):
            assert digest(path) == m["sha256"][path.name]
        x, rgb = observations(frames)
        inputs.append(x)
        rule.append(rgb)
        limited.append(item["limited"])
        # Privileged values used only for labels and the separate ideal-start control.
        starts.append(np.repeat(np.array(item["starts"]) - key, 2, axis=0) * 1000)
        with np.load(truth) as f:
            np.testing.assert_array_equal(f["hidden_xy"], item["hidden_xy"])
            labels.append(f["hidden_xy"] * 1000)
    replay = json.loads((base / "replay.json").read_text())
    path = base / "planning_check.npz"
    assert replay["dataset"] == digest(manifest) and replay["planning_sha256"] == digest(path)
    with np.load(path) as f:
        utility = f["truth"][..., 1][..., TRIPLETS].mean(-1)
    assert utility.shape == (spec[0], 4, 25)
    return dict(x=np.array(inputs), rgb=np.array(rule), starts=np.array(starts),
                y=np.array(labels), limited=np.array(limited), utility=utility,
                manifest=digest(manifest), replay=digest(path))


def design(data, mode):
    x = data["x"]
    if mode == "command":
        return x[..., 2:]
    if mode == "image":
        return x[..., :2]
    if mode == "ideal_start":
        return np.concatenate((data["starts"], x[..., 2:]), axis=-1)
    if mode == "mlp":
        return x
    raise ValueError(mode)


def linear_input(x):
    return np.concatenate((x, np.ones_like(x[..., :1])), axis=-1)


def train(data, dest):
    models = {}
    for mode in ("mlp", "command", "image", "ideal_start"):
        models[mode] = []
        for seed in SEEDS:
            model = fit(design(data, mode), data["y"], seed)
            if mode == "mlp":
                path = dest / f"puck_{seed}.pt"
                torch.save(model.state_dict(), path)
                model = PuckPredictor.load(path)
            models[mode].append(model)
    a = linear_input(data["x"]).reshape(-1, 6)
    coef = np.linalg.lstsq(a, data["y"].reshape(-1, 2), rcond=None)[0]
    return models, coef


@torch.inference_mode()
def predict(models, coef, data):
    estimates = {"linear": linear_input(data["x"]) @ coef}
    for mode, group in models.items():
        x = torch.tensor(design(data, mode), dtype=torch.float32)
        values = np.stack([model(x).numpy() for model in group])
        estimates[mode] = values.mean(0)
        if mode == "mlp":
            for seed, xy in zip(SEEDS, values):
                estimates[f"seed_{seed}"] = xy
    return estimates


def score(y_mm, data, xy=None):
    actual = data["y"]
    error = abs(y_mm - actual[..., 1])
    idx = aim_indices(y_mm)
    ref_idx = aim_indices(data["rgb"])
    u, limited = data["utility"], data["limited"]
    success, ref, best = gather(u, idx), gather(u, ref_idx), u.max(-1)
    ref_error = abs(data["rgb"] - actual[..., 1])
    result = dict(y_mae=float(error.mean()), y_p90=float(np.percentile(error, 90)),
                  y_median=float(np.median(error)), within10=int((error <= 10).sum()),
                  y_ci=bootstrap(error), y_vs_rgb_ci=bootstrap(error-ref_error),
                  exits=int(round(3*success.sum())), success=float(success.mean()),
                  normal=float(success[~limited].mean()), short=float(success[limited].mean()),
                  success_ci=bootstrap(success), vs_rgb_ci=bootstrap(success-ref),
                  regret=float((best-success).mean()), aim_mm=AIM[idx].tolist(),
                  selected_exits=np.rint(3*success).astype(int).tolist(),
                  predicted_y=y_mm.tolist())
    if xy is not None:
        d = xy - actual
        result.update(x_mae=float(abs(d[..., 0]).mean()),
                      distance=float(np.linalg.norm(d, axis=-1).mean()),
                      predicted_x=xy[..., 0].tolist())
    for factor, pairs in PAIRS.items():
        a, b = map(list, zip(*pairs))
        opt = u == best[..., None]
        need = (best[:, a]>0) & (best[:, b]>0) & ~(opt[:, a] & opt[:, b]).any(-1)
        hit = success == best
        delta = actual[:, a, 1] - actual[:, b, 1]
        pred = y_mm[:, a] - y_mm[:, b]
        result[factor] = dict(eligible=int(need.sum()), solved=int((need & hit[:, a] & hit[:, b]).sum()),
                              shift_mae=float(abs(pred-delta).mean()),
                              correct_direction=int((pred*delta > 0).sum()))
    return result


def evaluate(data, models, coef):
    predictions = predict(models, coef, data)
    y = data["y"]
    methods = {name: score(xy[..., 1], data, xy) for name, xy in predictions.items()}
    methods.update(rgb=score(data["rgb"], data), center=score(np.zeros(y.shape[:2]), data),
                   ideal_stop=score(y[..., 1], data))
    best = data["utility"].max(-1)
    positions = abs(data["x"][..., :2] - data["starts"])
    for name, row in methods.items():
        print(f"{name:14} lateral {row['y_mae']:6.2f} mm, exits {row['exits']:3}, "
              f"vs RGB {row['vs_rgb_ci']}", flush=True)
    return dict(manifest=data["manifest"], replay=data["replay"], contexts=best.size,
                layouts=len(y), true_xy=y.tolist(), limited=data["limited"].tolist(),
                initial_mae=positions.mean((0, 1)).tolist(), oracle_exits=int(round(3*best.sum())),
                unsolvable=int((best==0).sum()), methods=methods)


def run(out):
    torch.set_num_threads(1)
    dest = out / "fit"
    dest.mkdir(parents=True, exist_ok=False)
    seen = set()
    train_data = dataset(ROOT / "train", SPLITS["train"], seen)
    models, coef = train(train_data, dest)
    sources = [Path(__file__), Path(__file__).with_name("puck_position.py"),
               Path(__file__).with_name("check_puck_layouts.py")]
    spec = dict(seeds=SEEDS, steps=STEPS, torch=str(torch.__version__), linear=coef.tolist(),
                parameters=sum(p.numel() for p in models["mlp"][0].parameters()),
                train_manifest=train_data["manifest"], code={p.name:digest(p) for p in sources},
                weights={p.name:digest(p) for p in sorted(dest.glob("*.pt"))})
    write_json(dest / "setup.json", spec)
    print("Frozen models. Training performance", flush=True)
    report = {"train": evaluate(train_data, models, coef)}
    for name, path, size in (("dev", ROOT / "val", SPLITS["val"]),
                             ("fresh", out / "fresh" / "val", (64, FRESH_SEED))):
        print(name, flush=True)
        data = dataset(path, size, seen)
        report[name] = evaluate(data, models, coef)
    assert report["dev"]["methods"]["rgb"]["exits"] == 119
    assert report["dev"]["methods"]["center"]["exits"] == 70
    write_json(dest / "summary.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    run(parser.parse_args().out)
