"""After scoring, compare model and simulator on the identical successful plans."""
import json
from statistics import median,mean

import torch

from .benchmark_chains import OUT,load_model,public_scene,read,read_public,verify
from .chain_planner import ChainPlanner
from .freeze_delivery import PANEL
from .mesh_inputs import schedules


@torch.inference_mode()
def main():
    verify()
    torch.set_num_threads(2)
    model = load_model()
    menu = schedules()[:,:,0,:].contiguous().cuda()
    forecasts = {}
    planner = None
    world = None
    for prefix in ("","elastic-","geometry-","moving-"):
        proof = {p["key"]:p for p in read(PANEL.parent/"chains-v2"/(prefix+"proofs.json"))}
        scored = read(OUT/(("" if prefix=="elastic-" else prefix)+"guarded.json"))["rows"]
        for case in read(OUT/(prefix+"panel.json"))["panel"]:
            key,n = case["key"],case["n"]
            result = next(r for r in scored if r["key"]==key)
            win = result["success"]
            plan = win["id"] if win else proof[key]["id"]
            truth = (win if win else proof[key]["cert"])["checks"][0]["end"]
            if world!=case["name"]:
                world = case["name"]
                mesh = public_scene(world)[1]
                if planner is None:
                    planner = ChainPlanner(model,mesh,menu,"hybrid")
                else:
                    planner.replace_scene(mesh)
            state = read_public(case["public"])
            flat = planner._screen(state[0])[plan,1]
            commands = torch.zeros((1,8,n,3),device="cuda")
            commands[0,:,0] = menu[plan]
            path = torch.stack([planner.session.predict(state,commands[:,:i])[0,:,:3] for i in range(1,9)])
            assert torch.isfinite(path).all()
            target = torch.tensor(truth)
            forecasts[key] = dict(id=plan,solved=bool(win),body_count=n,actual=truth,
                model_error=float((path[-1,1]-target).norm()),planar_error=float((flat-target).norm()),
                predicted=path.tolist())
    verify()
    for group in ("all","geometry-","moving-","elastic-"):
        subset = [v for k,v in forecasts.items() if group=="all" or k.startswith(group)]
        for field in ("model_error","planar_error"):
            values = [r[field] for r in subset]
            print(group,field,len(values),median(values),mean(values),sum(x<=.14 for x in values))
    (OUT/"predictions.json").write_text(json.dumps(forecasts,separators=(",",":"))+"\n")


if __name__=="__main__":
    main()

