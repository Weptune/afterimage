"""Offline spatial coverage check on observed development states only."""
import json
from dataclasses import replace

import torch

from .mesh_inputs import INPUT, OUTPUT, scene
from .mesh_rollout import MeshRollout


@torch.inference_mode()
def main():
    raw = json.loads((INPUT.parent/"mesh-audit/intervals.json").read_text())
    torch.manual_seed(37)
    model = MeshRollout().eval().requires_grad_(False).cuda()
    assert raw["dt"] == model.dt
    results = []
    for pitch in (.25, .125, .0625):
        rows = []
        for name, samples in raw["data"].items():
            (_, gravity, _), (v,i,*props) = scene(name)
            field = model.encode(v.cuda(), i.cuda(), *props, pitch=pitch)
            # A value of one at each occupied node isolates interpolation
            # support from the untrained network's arbitrary latent values.
            occupied = torch.ones(len(field.keys), 1, device="cuda")
            occupied[-1] = 0
            field = replace(field, features=occupied)
            pos = torch.tensor([r["pos"] for r in samples], device="cuda")[:,None,:]
            vel = torch.tensor([r["vel"] for r in samples], device="cuda")[:,None,:]
            contacts = torch.tensor([r["contact"] for r in samples], device="cuda")
            t = model.times.view(1,3,1)
            arc = pos + vel*t + gravity.cuda()*(.5*t*t)
            query = arc.unsqueeze(2) + model.probes*raw["radius"]
            weight = model.sample(field,query).squeeze(-1)
            full = weight.amax((1,2))
            start = weight[:,0].amax(1)
            center = weight[:,:,0].amax(1)
            def covered(w):
                return int(((w>0)&contacts).sum())
            rows.append(dict(world=name,intervals=len(samples),contact_starts=int(contacts.sum()),
                             center_only=covered(center),start_only=covered(start),
                             all_probes=covered(full),any_signal=int((full>0).sum())))
        totals = {k:sum(r[k] for r in rows) for k in rows[0] if k!="world"}
        print(pitch, totals)
        results.append(dict(pitch_m=pitch,totals=totals,worlds=rows))
    OUTPUT.mkdir(exist_ok=True,parents=True)
    (OUTPUT/"coverage.json").write_text(json.dumps(results,indent=2)+"\n")


if __name__=="__main__":
    main()

