"""Follow-up with local three-column features. Keep the failed contrast runs."""
import json
import numpy as np
import torch
from torch import nn
from afterimage import fourdoor as fd
from afterimage.splits import allocate
from scripts.wiring_sensor import OUT, network, sensor, compress
from scripts.wiring_count import CounterNet, predict, evaluate, count_white
from scripts.active_calibration import Policy


def patches(images):
    # Each RGB column on the central scanline becomes a bright/not-bright bit.
    # Include both ends, so a tick at the leftmost pixel still has a beginning.
    x = np.pad((images[:, 24] > 220).all(-1), ((0, 0), (2, 2)))
    codes = np.lib.stride_tricks.sliding_window_view(x, 3, axis=1) @ [4, 2, 1]
    return torch.tensor(np.stack([np.bincount(row, minlength=8)[1:] for row in codes]),
                        dtype=torch.float32)


def geometry(images):
    bright = (images[:, 24] > 220).all(-1)
    previous = np.pad(bright[:, :-1], ((0, 0), (1, 0)))
    third = np.pad(bright[:, :-2], ((0, 0), (2, 0)))
    fourth = np.pad(bright[:, :-3], ((0, 0), (3, 0)))
    return (count_white(images) + (bright & previous & third & ~fourth).sum(1)).clip(1, 4)-1


def fit(x, seed):
    torch.manual_seed(seed)
    net = nn.Linear(7, 1, bias=False)
    opt = torch.optim.Adam(net.parameters(), lr=.01)
    target = torch.arange(1., 5.).repeat(len(x)//4)
    for _ in range(400):
        opt.zero_grad()
        (net(x).flatten()-target).square().mean().backward()
        opt.step()
    return net.weight.detach()[0].numpy()


def read(x, w):
    return (x.numpy() @ w).round().clip(1, 4).astype(int)-1


def run():
    torch.set_num_threads(1)
    angles = np.random.default_rng(41413).uniform(-6, 6, 128)
    layouts = [fd.Layout.from_seed(allocate("active/dev", 22000+i)) for i in range(128)]
    fresh = np.stack([sensor(l, a, s) for l, a in zip(layouts, angles) for s in range(4)])
    np.savez_compressed(OUT/"fresh.npz", dev=fresh)
    with np.load(OUT/"frames.npz") as data, np.load(OUT/"new_frames.npz") as extra:
        train, images = data["train"], np.vstack([data["dev"], extra["dev"], fresh])
    x, z = patches(train), patches(images)
    weights = {}
    preds = {"geometry": geometry(images), "white": count_white(images).clip(1, 4)-1}
    for seed in range(1, 6):
        w = fit(x, seed)
        weights[seed] = w.tolist()
        preds[f"patch-{seed}"] = read(z, w)
        for name, net in (("reader", network(4)), ("local", CounterNet())):
            net.load_state_dict(torch.load(OUT/f"{name}-{seed}.pt", weights_only=True, map_location="cpu"))
            preds[f"{name}-{seed}"] = (predict(net, images) if name == "local" else
                                       net(compress(torch.from_numpy(images))).argmax(1).numpy())
        print("patch", seed, "training", (read(x, w) == np.arange(len(x))%4).sum(), "/220")
    probes = json.loads((OUT/"design.json").read_text())["indices"]
    with np.load(OUT/"family.npz") as data:
        y = data["answers"][:, probes]
    policy = Policy(y)
    rows, cache = [], {}
    for name, raw in preds.items():
        totals = []
        for block, start, end in [("original", 0, 13), ("sweep", 13, 109),
                                  ("clip", 109, 113), ("fresh", 113, 241)]:
            labels = raw.reshape(-1, 4)[start:end]
            for key in map(tuple, labels):
                if key not in cache:
                    cache[key] = evaluate(np.array(key), y, policy)
            outcomes = {m: {k: sum(cache[key][m][k] for key in map(tuple, labels))
                            for k in ("correct", "wrong", "rejected", "readings")}
                        for m in ("six", "stop", "fixed")}
            totals.append(round(outcomes["stop"]["correct"]/4096/len(labels), 5))
            rows.append(dict(reader=name, block=block, labels=labels.tolist(), **outcomes))
        print(name, totals)
    (OUT/"patches.json").write_text(json.dumps(dict(
        weights=weights, angles=angles.tolist(), layouts=[l.seed for l in layouts],
        rows=rows), separators=(",", ":"))+"\n")


if __name__ == "__main__":
    run()
