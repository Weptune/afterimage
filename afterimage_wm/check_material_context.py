"""Check public-only encoder API, CPU/GPU parity, replay and solver hashes."""
import json
import numpy as np
import torch

from .evaluate_material_context import config, arguments, signatures
from .material_context import ClipEncoder
from .unknown_material import TRACKS, sha, read, verify


def main():
    torch.set_num_threads(2)
    out,_,panels=config()
    weights=out/"encoder.pt"
    train=read(out/"train.json")
    assert train["archive"]==verify()["archive_sha256"]
    assert train["solver"]==signatures() and train["encoder_sha"]==sha(weights.read_bytes())
    gpu=ClipEncoder(weights=weights)
    host=ClipEncoder("cpu",weights=weights)
    saved=read(out/"predictions.json")
    checks=[]
    for panel,path in panels.items():
        for s in read(path/"observations.json")["scenes"]:
            rec=next(r for r in saved["records"] if r["name"]==s["name"])
            assert rec["panel"]==panel
            for t in TRACKS:
                for i,c in enumerate(s["clips"][t]):
                    checks.append((arguments(s,t,c),rec[t]["rows"][i]["encoder"]["estimate"]))
    delta=[]
    for args,pair in reversed(checks):
        assert gpu.estimate(*args)==pair
        delta.append(float(np.max(np.abs(np.subtract(host.estimate(*args),pair)))))
    assert max(delta)<1.e-4 and len(delta)==(224 if "confirm" in panels else 160)
    track,impulse,start,clip=checks[0][0]
    for args in [(track,impulse,start,clip[:5]),("unknown",impulse,start,clip),
                 (track,[0,0,0],start,clip),(track,impulse,start,np.full((6,3,3),np.nan))]:
        try:
            gpu.estimate(*args)
        except ValueError:
            continue
        raise AssertionError("Malformed clip accepted")
    result=dict(solver_match=True,archive_match=True,encoder_sha=train["encoder_sha"],
        replay_exact=len(checks),max_cpu_delta=max(delta),invalid_rejected=4)
    (out/"checks.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result)


if __name__=="__main__":
    main()
