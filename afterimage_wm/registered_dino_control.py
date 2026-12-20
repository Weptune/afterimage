"""Match training translations for the old bilinear readout without moving the table."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .encode_dino_precision import (Encoder, SHIFTS, SOURCES, OUT, inputs, translate,
                                    registered, project, unproject, digest, write_json)
from .fit_dino_precision import start_xy, fit_one, features


@torch.inference_mode()
def run(out):
    torch.set_num_threads(2)
    folder = out/"features"
    dest = out/"readouts"
    hashes = {}
    enc = Encoder(hashes)
    enc.net.requires_grad_(False)
    assert hashes == json.loads((folder/"index.json").read_text())["encoder"]
    rgb,home,_ = inputs(SOURCES["train"],False)
    target = start_xy("train")
    # Fix the same start relative to the same physical home as the camera image shifts.
    anchor = project(home.astype(float)+[.135,0])
    items = []
    for shift in SHIFTS:
        # registered() accepts home coordinates. This virtual home moves only the
        # sampling point, by precisely the known number of image pixels.
        # The archived projection uses rounded camera axes. Undo their
        # squared length for an exact inverse on the horizontal coordinate.
        virtual = unproject(anchor+shift)
        virtual[:,0] *= .992**2+.126**2
        virtual -= [.135,0]
        frames = translate(rgb,*shift)
        final = np.concatenate([enc(frames[i:i+32]).cpu().numpy() for i in range(0,len(rgb),32)])
        x = registered(final.astype(np.float32),virtual).astype(np.float32)
        if shift==(0,0):
            np.testing.assert_allclose(x,features(folder,"train")["registered"],atol=1e-5)
        items.append(x)
    fit,err = fit_one(np.concatenate(items),np.tile(target,(len(items),1)),
                      features(folder,"dev"),start_xy("dev"),"registered")
    path = dest/"registered_aug.npz"
    np.savez(path,**fit)
    write_json(dest/"matched.json",dict(code=digest(__file__),sha=digest(path),
               dev=err.tolist(),band=fit["band"],ridge=fit["ridge"]))
    print("matched registered",err)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=OUT)
    run(p.parse_args().out)
