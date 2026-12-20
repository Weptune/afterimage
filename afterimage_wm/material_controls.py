"""Post-prediction controls. Only this phase can use true coefficients."""
import json

import numpy as np
import torch

from .unknown_material import (METHODS, TRACKS, OUT, DATA, MaterialProbe, read, mesh_for,
                               load_model, verify, sha, PRIOR)


@torch.inference_mode()
def main():
    lock=verify()
    torch.set_num_threads(2)
    file=OUT/"predictions.json"
    pred=read(file)
    private=read(DATA/"private.json")
    inputs=read(DATA/"observations.json")
    assert sha((DATA/"observations.json").read_bytes())==private["inputHash"]==pred["inputHash"]
    model=load_model()
    probes={}
    controls=[]
    for scene,record,labels in zip(inputs["scenes"],pred["rows"],private["labels"],strict=True):
        assert scene["name"]==record["name"]==labels["name"]
        mesh=mesh_for(scene)
        result=dict(name=scene["name"])
        for method,other in (METHODS,METHODS[::-1]):
            if method not in probes:
                probes[method]=MaterialProbe(model,mesh,method=="frozen")
            else:
                probes[method].install(mesh)
            probe=probes[method]
            result[method]={}
            for track in TRACKS:
                probe.surface((.3,.28))
                probe.prepare(scene["query"],scene["menu"])
                assert np.array_equal(probe.run(track,PRIOR,False).cpu().numpy(),record[method][track]["prior"])
                def forecast(pair):
                    return probe.run(track,pair,False).cpu().tolist()
                rows=[]
                for ep,a,b in zip(labels[track],record[method][track]["episodes"],
                                  record[other][track]["episodes"],strict=True):
                    assert forecast(a["estimate"])==a["endpoints"]
                    rows.append(dict(oracle=forecast(ep["pair"]),cross=forecast(b["estimate"])))
                result[method][track]=rows
        controls.append(result)
        print(scene["name"],"confirmed all predictions",flush=True)
    assert verify()==lock
    (OUT/"controls.json").write_text(json.dumps(dict(predictionsHash=sha(file.read_bytes()),rows=controls),
                                               allow_nan=False)+"\n")


if __name__=="__main__":
    main()
