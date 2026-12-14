"""Learn which readings can share a display from pairs of initial and centred RGB frames."""
import json
from pathlib import Path

import numpy as np
from afterimage import fourdoor as fd
from afterimage.splits import allocate
from scripts.wiring_sensor import sensor, OUT as CAL
from scripts.wiring_patches import patches, read

OUT = Path("docs/evidence/active-recheck")
ANGLES = (0., 10.)


def render_set(lay):
    return np.stack([[sensor(lay, angle, slot) for slot in range(4)] for angle in ANGLES])


def keys(images):
    bits = (images[:, 24] > 220).all(-1)
    return np.packbits(bits, axis=1).copy().view("<u8").reshape(-1)


def learn(before, corrected):
    # No sensor condition, yaw or true source is supplied. Each bit denotes a source
    # that has previously produced this observation under the centred readout.
    hist = {}
    for x, label in zip(keys(before), corrected, strict=True):
        hist.setdefault(int(x), [0]*4)[int(label)] += 1
    return hist


def support(hist, images):
    return np.array([sum(1 << j for j, n in enumerate(hist.get(int(k), ())) if n) or 15
                     for k in keys(images)], dtype=np.uint8)


def run():
    OUT.mkdir(exist_ok=True, parents=True)
    layouts = [fd.Layout.from_seed(allocate("active/train", i, stream=5)) for i in range(32)]
    dev = [fd.Layout.from_seed(allocate("active/dev", 23000+i)) for i in range(64)]
    # A balanced rehearsal set for each appearance, with pairs shuffled together.
    initial = np.stack([render_set(l) for l in layouts])
    after = np.repeat(initial[:, :1], 2, axis=1)
    order = np.random.default_rng(4900).permutation(len(layouts)*8)
    before, centre = [a.reshape(-1, 48, 64, 3)[order] for a in (initial, after)]
    frames = np.stack([render_set(l) for l in dev])
    flat = frames.reshape(-1, 48, 64, 3)
    weights = json.loads((CAL/"patches.json").read_text())["weights"]
    histories, masks, raw = [], [], []
    for seed in range(1, 6):
        w = np.array(weights[str(seed)])
        history = learn(before, read(patches(centre), w))
        histories.append(history)
        masks.append(support(history, flat).reshape(64, 2, 4))
        raw.append(read(patches(flat), w).reshape(64, 2, 4))
    info = dict(train=[l.seed for l in layouts], dev=[l.seed for l in dev],
                hist=histories, angles=ANGLES)
    (OUT/"sensor.json").write_text(json.dumps(info, indent=1)+"\n")
    np.savez_compressed(OUT/"frames.npz", before=before, centre=centre, dev=frames,
                        masks=masks, raw=raw)
    print("mask bits and point reports", masks[0][0], raw[0][0], "seeds agree",
          np.all(np.array(masks) == masks[0]) and np.all(np.array(raw) == raw[0]))


if __name__ == "__main__":
    run()
