"""Fit learned context on fresh source pairs. No evaluation environments or goals."""
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from .build_cascade import digest
from .build_demo import CHECKPOINTS
from .context_data import OUT, SIZES
from .context_models import VARIANTS, ContextNet, inputs, predict_xy, select
from .suite_worlds import SOURCE
from .transfer_models import KINDS, SCALE, SEEDS

UPDATES, PER_WORLD, LR = 2400, 32, .001
TEST_SEED = 18122702


def sources():
    return {name: digest(Path(__file__).with_name(name+".py")) for name in
            ("train_context", "context_models", "context_data", "transfer_models",
             "demo_memory", "suite_worlds", "suite_tasks", "score_demo", "build_demo", "score_suite")}


def dataset(split, device):
    manifest = json.loads((OUT/"source.json").read_text())
    if any(sources()[k] != sha for k, sha in manifest["sources"].items()):
        raise ValueError("Generator changed")
    rows = []
    for w in SOURCE:
        path = OUT/f"{split}_{w}.npz"
        if digest(path) != manifest["files"][path.name]:
            raise ValueError("Modified source data")
        with np.load(path) as f:
            rows.append(dict(f))
    d = {k:np.concatenate([r[k] for r in rows]) for k in rows[0]}
    data = inputs(d, d["observed"], device)
    if split == "dev":
        return data, d["bodies"][:, 0, :2], d["paths"][:, :, :, 0, :2]
    y = d["paths"]
    y -= d["bodies"][:, None, None, :, :6]
    y *= SCALE
    return data, torch.as_tensor(y, device=device)


def initialize(kind, variant, seed):
    torch.manual_seed(seed)
    model = ContextNet(kind, variant)
    path = CHECKPOINTS/f"{kind}_{seed}.pt"
    lock = json.loads((CHECKPOINTS/"locked.json").read_text())
    if digest(path) != lock["results"][kind][SEEDS.index(seed)]["sha256"]:
        raise ValueError("Invalid parent checkpoint")
    missing, extra = model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"),
                                           strict=False)
    assert not extra and set(missing) == {"physics."+k for k in model.physics.state_dict()}
    return model.cuda()


def fit(kind, variant, seed, data, target):
    model = initialize(kind, variant, seed)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=.01, fused=True)
    a = data[4].size(1)
    count = SIZES["train"]*a
    rng = torch.Generator(device="cuda").manual_seed(20000+seed)
    samples = torch.randint(count, (UPDATES, len(SOURCE), PER_WORLD), device="cuda", generator=rng)
    samples += torch.arange(len(SOURCE), device="cuda")[None, :, None]*count
    samples = samples.flatten(1)
    ids = samples[0].clone()

    def backward():
        opt.zero_grad(set_to_none=True)
        scene, shot = ids//a, ids%a
        x = select(data, scene, shot)
        errors = F.smooth_l1_loss(model(*x), target[scene, shot], beta=.1, reduction="none")
        per_body = errors.mean((1, 3))
        loss = .5*((per_body.sum(1)/x[2].sum(1)).mean()+per_body[:, 0].mean())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        return loss

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            backward()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        loss = backward()
    history = []
    for step in range(UPDATES):
        ids.copy_(samples[step])
        graph.replay()
        opt.param_groups[0]["lr"] = .00005+(LR-.00005)*(.5+.5*math.cos(math.pi*step/UPDATES))
        opt.step()
        if step == 0 or (step+1) % 400 == 0:
            history.append([step+1, loss.item()])
            if not math.isfinite(history[-1][1]):
                raise RuntimeError("Nonfinite loss")
    return model.eval(), history


def train():
    if (OUT/"locked.json").exists():
        raise FileExistsError("Training already locked")
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    plan = dict(seeds=list(SEEDS), train=list(SOURCE), steps=UPDATES, per_world=PER_WORLD,
                lr=LR, sources=sources(), data=digest(OUT/"source.json"),
                parents=digest(CHECKPOINTS/"locked.json"), variants=list(VARIANTS),
                model_selection="fixed last step", test_per_world=256, test_seed=TEST_SEED,
                primary="direct_context and rollout_context each minus three-clip replay, "
                        "macro realized utility over 4 held worlds and all 5 tasks",
                secondary="trained hybrid minus replay, rollout minus direct, matching vs wrong clips, "
                          "blank encoder and wrong encoder alone, independent motion, no-field subset",
                device=torch.cuda.get_device_name(), torch=str(torch.__version__))
    file = OUT/"protocol.json"
    if file.exists() and json.loads(file.read_text()) != plan:
        raise ValueError("Protocol changed")
    file.write_text(json.dumps(plan, indent=2)+"\n")
    train_data = dataset("train", "cuda")
    dev, start, truth = dataset("dev", "cuda")
    results = {}
    for variant in VARIANTS:
        for seed in SEEDS:
            for kind in KINDS:
                name = f"{kind}_{variant}_{seed}"
                path = OUT/(name+".pt")
                log = path.with_suffix(".json")
                if not log.exists():
                    begin = time.perf_counter()
                    model, history = fit(kind, variant, seed, *train_data)
                    torch.save(model.state_dict(), path)
                    reloaded = ContextNet(kind, variant).cuda().eval()
                    reloaded.load_state_dict(torch.load(path, weights_only=True))
                    pred = predict_xy(model, dev, start)
                    np.testing.assert_array_equal(pred, predict_xy(reloaded, dev, start))
                    blank = predict_xy(model, dev, start, blank=True)
                    def error(y):
                        e = np.linalg.norm(y-truth, axis=-1).reshape(len(SOURCE), -1)
                        return dict(zip(SOURCE, e.mean(1).tolist()))
                    stats = dict(loss=history, seconds=time.perf_counter()-begin, sha256=digest(path),
                                 params=sum(p.numel() for p in model.parameters()),
                                 encoder=sum(p.numel() for p in model.physics.parameters()),
                                 dev_center_m=error(pred), blank_m=error(blank))
                    log.write_text(json.dumps(stats, indent=2))
                stats = json.loads(log.read_text())
                if digest(path) != stats["sha256"]:
                    raise ValueError("Checkpoint changed")
                results[name] = stats
                print(name, "loss", round(stats["loss"][-1][1],5), "dev mm",
                      round(1000*np.mean(list(stats["dev_center_m"].values())),2),
                      "sec", round(stats["seconds"],1), flush=True)
    if sources() != plan["sources"]:
        raise ValueError("Code changed during fitting")
    (OUT/"locked.json").write_text(json.dumps(dict(protocol=plan, results=results), indent=2)+"\n")


if __name__ == "__main__":
    train()
