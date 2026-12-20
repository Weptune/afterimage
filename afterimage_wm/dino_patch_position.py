"""Small linear readout for a frozen DINOv2 ViT-S/14 patch embedding grid."""
import argparse
import json
from pathlib import Path

import numpy as np

from .encode_dino_precision import OUT, anchors, unproject, digest


def position(tokens,home,readout):
    """B x 196 x 384 initial patch embeddings, B x 2 home in meters -> XY mm from home.

    Use the initial patch embedding before class and positional tokens, at 196 x 196.
    readout is the mapping returned by np.load('patch_linear.npz').
    """
    tokens,home = np.asarray(tokens),np.asarray(home)
    if tokens.shape!=(len(home),196,384) or home.shape!=(len(tokens),2):
        raise ValueError("Expected a batch of 14x14 patch grids and XY commands")
    center,idx = anchors(home,(0,0))
    x = tokens[np.arange(len(tokens))[:,None],idx].reshape(len(tokens),-1)
    pixel = x.astype(float) @ readout["weight"] + readout["bias"] + center
    return (unproject(pixel)-home)*1000


def export(out):
    source = out/"readouts/patch_aug.npz"
    spec = json.loads((out/"readouts/lock.json").read_text())["methods"]["patch_aug"]
    assert digest(source)==spec["sha"]
    with np.load(source) as m:
        assert float(m["band"])==0
        weight = m["base"].T @ m["alpha"] / m["scale"]
        bias = m["offset"]-m["mu"] @ weight
    np.savez(out/"patch_linear.npz",weight=weight,bias=bias)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=OUT)
    export(p.parse_args().out)
