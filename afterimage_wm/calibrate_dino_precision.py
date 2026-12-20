"""Post-hoc calibration diagnostic for the frozen, RGB-trained one-push predictor."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .score_dino_precision import (OUT,SOURCES,inputs,features,commands,initial_xy,propagate,
                                   calibrated_controls,digest,write_json,bootstrap)
from .fit_dino_precision import start_xy


@torch.inference_mode()
def run(out):
    torch.set_num_threads(2)
    s = json.loads((out/"results.json").read_text())
    models,_ = calibrated_controls()
    rgb,home,_ = inputs(SOURCES["train"],False)
    detector = np.stack([initial_xy(im,h) for im,h in zip(rgb,home)])
    residual = detector-start_xy("train")
    shift = residual.mean(0)
    report = dict(offset_mm=shift.tolist(),sd_mm=residual.std(0).tolist(),source=digest(out/"results.json"),
                  code=digest(__file__))
    print("training offset",shift,"std",residual.std(0))
    for name in ("old_a","old_b","new"):
        row = features(out/"features",name)
        cmd = commands(np.repeat(row["home"],2,0),row["first"].reshape(-1,2,2))
        y = np.asarray(s[name]["hidden"])[...,1]
        report[name] = {}
        for key in ("ideal","patch_aug","block3_aug","final_aug","registered_aug"):
            prev = s[name]["methods"][key]
            xy = np.array(prev["initial"]["predicted"])
            before = abs(np.array(prev["predicted_y"])-y)
            after = abs(propagate(models,xy+shift,cmd)[...,1]-y)
            report[name][key] = dict(before=float(before.mean()),after=float(after.mean()),
                                     paired_ci=bootstrap(after-before))
            print(name,key,round(before.mean(),3),round(after.mean(),3),bootstrap(after-before))
    write_json(out/"calibration.json",report)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=OUT)
    run(p.parse_args().out)
