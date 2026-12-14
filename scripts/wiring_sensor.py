"""Read only the first source tick count from the existing simulator board."""
from pathlib import Path
import json
import math
import numpy as np
import torch
from torch.nn import functional as F

from afterimage import fourdoor as fd
from afterimage.splits import allocate
from scripts.visual_inspection import compress, network

OUT = Path("docs/evidence/active-calibration")
ANGLES = (0., .75, 1.25, 2.25, 2.75, 3.75, 5.5, -.75, -1.25, -2.25, -2.75, -3.75, -5.5)


def sensor(layout, angle, source):
    if source not in range(4):
        raise ValueError("invalid source")
    # The route renderer draws slot + 1 ticks. -1 leaves a blank field.
    display = fd.Scene("board", board="route", route=(int(source), -1, -1, -1))
    return fd.render(layout, display, (*fd.CAMERA, fd.FACING_BOARD + math.radians(angle)))


def examples():
    palettes = {}
    for offset in range(200):
        layout = fd.Layout.from_seed(allocate("active/train", offset, stream=4))
        palettes.setdefault(layout.palette, layout)
        if len(palettes) == len(fd.world_gen.WALL_COLORS):
            break
    assert len(palettes) == 5
    train = [sensor(l, a, s) for l in palettes.values() for a in range(-5, 6) for s in range(4)]
    layouts = [fd.Layout.from_seed(allocate("active/dev", 20000+i)) for i in range(len(ANGLES))]
    dev = [sensor(l, a, s) for l, a in zip(layouts, ANGLES) for s in range(4)]
    return np.stack(train), np.stack(dev), [l.seed for l in palettes.values()], [l.seed for l in layouts]


def train():
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True, parents=True)
    train_rgb, dev_rgb, tr, te = examples()
    x, z = [compress(torch.from_numpy(a)) for a in (train_rgb, dev_rgb)]
    targets = torch.arange(4).repeat(len(x)//4)
    distance = (z[:, None] - x[None]).square().sum(-1)
    pred = {"nearest": targets[distance.argmin(1)].reshape(-1, 4).tolist()}
    meta = dict(angles=ANGLES, train_layouts=tr, dev_layouts=te,
                train_accuracy={}, predictions=pred,
                seen_images=sum(any(np.array_equal(a, b) for b in train_rgb) for a in dev_rgb))
    for seed in range(1, 6):
        torch.manual_seed(seed)
        net = network(4)
        opt = torch.optim.Adam(net.parameters(), lr=.004)
        for _ in range(400):
            opt.zero_grad()
            F.cross_entropy(net(x), targets).backward()
            opt.step()
        meta["train_accuracy"][seed] = int((net(x).argmax(1) == targets).sum())
        pred[str(seed)] = net(z).argmax(1).reshape(-1, 4).tolist()
        torch.save(net.state_dict(), OUT / f"reader-{seed}.pt")
    for k, v in pred.items():
        print(k, (np.array(v) == np.arange(4)).sum(), "/", len(z), v[0])
    print("train", meta["train_accuracy"], "exact images", meta["seen_images"])
    (OUT/"sensor.json").write_text(json.dumps(meta, indent=1)+"\n")
    np.savez_compressed(OUT/"frames.npz", train=train_rgb, dev=dev_rgb)


if __name__ == "__main__":
    train()
