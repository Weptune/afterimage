"""Score a single locked seed through the original planning and impact code."""
import json

import numpy as np
import torch

from . import mesh_impact as impact
from . import report_mesh_impact
from . import score_mesh_comparison as previous
from .mesh_inputs import schedules
from .train_response import ARMS, REPORT, RUN, build, pilot


def read(path):
    return json.loads(path.read_text())


def verify():
    previous.check_models()
    lock=read(pilot.REPORT/"training-data.json")
    common=read(REPORT/"baseline.json")["initial"]
    for arm in ARMS:
        record=read(REPORT/f"{arm}.json")
        assert record["arm"]==arm and record["initial"]==common and record["params"]==5028328
        assert record["updates"]==1152 and record["seed"]==473
        assert record["data"]==lock["data_sha256"] and record["order"]==lock["order_sha256"]
        assert record["checkpoint_sha256"]==pilot.digest((RUN/f"{arm}.pt").read_bytes())


def load(arm):
    model=build(arm)
    model.load_state_dict(torch.load(RUN/f"{arm}.pt",map_location="cpu",weights_only=True))
    return model.eval().requires_grad_(False).cuda()


def compare_orders():
    summary={}
    for split in ("dev","test"):
        rows={a:read(RUN/f"{a}-{split}-rank.json") for a in ARMS}
        base=rows["baseline"]
        for arm in ARMS:
            assert [(r["id"],r["j"],r["center"]) for r in rows[arm]]==[(r["id"],r["j"],r["center"]) for r in base]
        pairs={}
        for a,b in (("baseline","momentum"),("momentum","response"),("baseline","response")):
            ranks=[(x["first"],y["first"]) for x,y in zip(rows[a],rows[b])]
            pairs[a+" to "+b]={k:dict(gained=sum(x>k>=y for x,y in ranks),lost=sum(y>k>=x for x,y in ranks))
                               for k in previous.BUDGETS}
        summary[split]=dict(paired=pairs,first_robust_rank=[dict(world=r["id"],start=r["j"],
                       **{a:rows[a][i]["first"] for a in ARMS}) for i,r in enumerate(base)])
    (REPORT/"ranks.json").write_text(json.dumps(summary,indent=2)+"\n")


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    verify()
    for arm in ARMS:
        previous.predict(arm,model=load(arm),run=RUN)
    previous.score(ARMS,RUN,REPORT)
    compare_orders()
    # The original four-width evaluation remains independent and read-only.
    original=read(pilot.REPORT/"results.json")["models"]["416"]
    fresh=read(REPORT/"results.json")["models"]["baseline"]
    print("Baseline reproduces previous scores:",original==fresh,flush=True)
    labels=read(previous.LABELS/"labels.json")
    worlds={r["id"]:r for r in labels["worlds"] if r["split"]=="test"}
    panel={}
    for record in read(impact.DATA/"manifest.json"):
        name=record["id"]
        panel[name]=impact.inputs(name,record,worlds[name])
        np.savez(RUN/f"impact-ref-{name}.npz",**panel[name][2])
    assert set(panel)==set(worlds)
    commands=schedules()
    for arm in ARMS:
        model=load(arm)
        with torch.autocast("cuda",dtype=torch.float16):
            for name,data in panel.items():
                impact.evaluate(model,arm,name,data,commands,run_dir=RUN)
        print("Restarts verified",arm,flush=True)
        del model
    report_mesh_impact.main(RUN,REPORT,REPORT)
    verify()


if __name__=="__main__":
    main()

