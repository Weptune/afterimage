"""Follow-up after position-specific readers failed. Geometry-assisted, label-supervised."""
import json
import numpy as np
import torch
from torch import nn
from afterimage import fourdoor as fd
from afterimage.splits import allocate
from scripts.active_calibration import Policy, score
from scripts.wiring_sensor import sensor, OUT, compress, network

ANGLES = [float(a) for a in (np.arange(96)+.5)/8-6] + [-10., -8., 8., 10.]


def count_white(images):
    bright = (images[:, 24] > 220).all(-1)
    return (bright & ~np.pad(bright[:, :-1], ((0, 0), (1, 0)))).sum(1)


def contrasts(images):
    # The first column can itself begin a tick.
    strip = torch.from_numpy(images[:, 24]).float()/255
    return strip - nn.functional.pad(strip[:, :-1], (0, 0, 1, 0))


class CounterNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.local = nn.Sequential(nn.Linear(3, 16), nn.ReLU(), nn.Linear(16, 1, bias=False))

    def forward(self, x):
        return self.local(x).sum(1).flatten()


def fit(train, seed):
    torch.manual_seed(seed)
    net = CounterNet()
    opt = torch.optim.Adam(net.parameters(), lr=.004)
    x = contrasts(train)
    target = torch.arange(1., 5.).repeat(len(x)//4)
    for _ in range(400):
        opt.zero_grad()
        (net(x)-target).square().mean().backward()
        opt.step()
    return net.eval()


def predict(net, images):
    return net(contrasts(images)).detach().numpy().round().clip(1, 4).astype(int)-1


def evaluate(labels, y, policy):
    reports = labels[y]
    return {mode: score(*policy.read(reports, mode)) for mode in ("six", "stop", "fixed")}


def run():
    torch.set_num_threads(1)
    with np.load(OUT/"frames.npz") as data:
        train, old = data["train"], data["dev"]
    layouts = [fd.Layout.from_seed(allocate("active/dev", 21000+i)) for i in range(len(ANGLES))]
    new = np.stack([sensor(l, a, s) for l, a in zip(layouts, ANGLES) for s in range(4)])
    images = np.vstack([old, new])
    np.savez_compressed(OUT/"new_frames.npz", dev=new)
    angles = json.loads((OUT/"sensor.json").read_text())["angles"] + ANGLES
    x, z = (compress(torch.from_numpy(a)) for a in (train, images))
    nearest = torch.cat([(chunk[:, None]-x[None]).square().sum(-1).argmin(1)
                         for chunk in z.split(32)]).numpy() % 4
    preds = dict(white=count_white(images).clip(1, 4)-1, nearest=nearest)
    trained = {}
    for seed in range(1, 6):
        base = network(4)
        base.load_state_dict(torch.load(OUT/f"reader-{seed}.pt", weights_only=True, map_location="cpu"))
        preds[f"position-{seed}"] = base(z).argmax(1).numpy()
        net = fit(train, seed)
        torch.save(net.state_dict(), OUT/f"local-{seed}.pt")
        trained[seed] = int((predict(net, train) == np.arange(len(train))%4).sum())
        preds[f"local-{seed}"] = predict(net, images)
    print("local training /220", trained)
    probes = json.loads((OUT/"design.json").read_text())["indices"]
    with np.load(OUT/"family.npz") as data:
        y = data["answers"][:, probes]
    policy = Policy(y)
    rows, cache = [], {}
    for name, raw in preds.items():
        for i, (angle, labels) in enumerate(zip(angles, raw.reshape(-1, 4), strict=True)):
            key = tuple(labels)
            if key not in cache:
                cache[key] = evaluate(labels, y, policy)
            rows.append(dict(reader=name, angle=angle, block="old" if i < 13 else
                             "sweep" if i < 109 else "clip", labels=labels.tolist(), **cache[key]))
        print(name, [(int((raw[a:b] == np.arange(b-a)%4).sum()),
                      round(np.mean([r["stop"]["correct"] for r in rows[-113:][a//4:b//4]])/4096,4))
                     for a,b in [(0,52),(52,436),(436,452)]])
    report = dict(train=trained, layouts=[l.seed for l in layouts], rows=rows,
                  distinct=[len(np.unique(x, axis=0)) for x in np.split(images, len(angles))])
    (OUT/"counting.json").write_text(json.dumps(report, separators=(",", ":"))+"\n")


if __name__ == "__main__":
    run()
