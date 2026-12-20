"""Frozen evaluation. Predict from public inputs first, then score with the separate labels."""
import hashlib
import json

import numpy as np
import torch

from .mesh_inputs import INPUT, schedules, scene
from .mesh_rollout import MeshRollout
from .mesh_session import MeshSession
from .profile_mesh import NAMES
from .train_mesh_comparison import REPORT, RUN, WIDTHS, digest

LABELS = INPUT.parent/"mesh-score"
PANEL = np.rint(np.linspace(0,3552,256)).astype(int)
BUDGETS = (1,7,16,64)


def check_models():
    lock = json.loads((REPORT/"training-data.json").read_text())
    assert lock["action_sha256"] == digest((INPUT/"actions.json").read_text().split('"plans":',1)[1][:-1].encode())
    for w in WIDTHS:
        record = json.loads((REPORT/f"train-{w}.json").read_text())
        assert record["width"] == w and record["data"] == lock["data_sha256"]
        assert record["order"] == lock["order_sha256"] and record["updates"] == 1152
        assert record["checkpoint_sha256"] == digest((RUN/f"width-{w}.pt").read_bytes())


@torch.inference_mode()
def predict(w, *, model=None, run=RUN):
    if model is None:
        model = MeshRollout(width=w,depth=2)
        model.load_state_dict(torch.load(run/f"width-{w}.pt",map_location="cpu",weights_only=True))
    model.eval().requires_grad_(False).cuda()
    commands = schedules().pin_memory()
    # All models use the same inference path and the complete schedule menu.
    for name in NAMES:
        start,mesh = scene(name)
        session = MeshSession(model,start,mesh,batch=512)
        summaries = []
        for j in range(4):
            public = scene(name,j)[0]
            parts = [session.predict(public,chunk,full=True) for chunk in commands.split(512)]
            states,events,static = [torch.cat(t).numpy() for t in zip(*parts)]
            assert all(np.isfinite(t).all() for t in (states,events,static))
            contact = events[:,:,0,1].reshape(len(commands),32)
            summaries.append(dict(target=states[:,-1,1,:3],score=contact.max(1),bin=contact.argmax(1),
                                  positions=states[PANEL,:,:,:3],support=static[PANEL].max(-1)))
        np.savez(run/f"{w}-{name}.npz",**{k:np.stack([v[k] for v in summaries]) for k in summaries[0]})
        del session
    print("Predictions saved",w,flush=True)


def load_labels(world):
    name = world["id"]
    full = (LABELS/(name+".all")).read_bytes()
    panel = (LABELS/(name+".panel")).read_bytes()
    assert digest(full+panel) == world["sha"]
    all_rows = np.frombuffer(full,"<f4").reshape(4,3553,4)
    samples = np.frombuffer(panel,"<f4").reshape(4,256,210)
    assert np.all(samples[:,:,0]==PANEL[None])
    return dict(hit=all_rows[:,:,0],end=all_rows[:,:,1:],truth=samples[:,:,2:146].reshape(4,256,8,2,9)[...,:3],
                surface=samples[:,:,146:].reshape(4,256,2,8,4).max(-1).transpose(0,1,3,2))


def curve(score, label):
    # Evaluate tied scores together to avoid rewarding the original action order.
    x,y = score.ravel(), label.ravel().astype(bool)
    order = np.argsort(-x,kind="stable")
    ends = np.flatnonzero(np.r_[np.diff(x[order])!=0, True])
    tp = y[order].cumsum()[ends]
    p = tp/(ends+1)
    recall = tp/max(1,y.sum())
    f1 = 2*tp/np.maximum(1,ends+1+y.sum())
    ap = float(np.dot(np.diff(np.r_[0.,recall]),p))
    return ap,float(x[order[ends[f1.argmax()]]])


def classification(score,label,threshold):
    truth = label.astype(bool)
    pred = score>=threshold
    tp = int((pred & truth).sum())
    n = int(truth.sum())
    count = int(pred.sum())
    return dict(cases=truth.size,positives=n,predicted=count,true_positive=tp,
                accuracy=float((pred==truth).mean()),precision=tp/max(1,count),recall=tp/max(1,n),
                f1=2*tp/max(1,n+count),average_precision=curve(score,truth)[0])


def metrics(parts,cut,static_cut):
    x={key:np.concatenate([p[key] for p in parts]) for key in parts[0]}
    label = x["hit"]>0
    pair = classification(x["score"],label,cut)
    diff = np.linalg.norm(x["positions"]-x["truth"],axis=-1)
    end = np.linalg.norm(x["target"]-x["end"],axis=-1)
    true_bin = np.floor((x["hit"]-1)*32/144)
    pair["peak_bin_mae_ms_on_hits"] = float(np.abs(true_bin-x["bin"])[label].mean()*37.5)
    return dict(pair=pair,static=classification(x["support"],x["surface"],static_cut),
                ade=float(diff.mean()),mean_position_m_by_step=diff.mean((0,1,3)).tolist(),
                target_fde_m=float(end.mean()),target_on_hit_m=float(end[label].mean()),
                target_on_miss_m=float(end[~label].mean()),target_p90_m=float(np.quantile(end,.9)))


def planning(predictions,goals):
    # Goal input is limited to the requested center. Commit before consulting winners.
    orders = []
    for goal in goals:
        target = predictions[goal["id"]]["target"][goal["j"]]
        error = np.linalg.norm(target-np.array(goal["center"]),axis=1)
        orders.append(np.argsort(error,kind="stable").tolist())
    results=[]
    for goal,order in zip(goals,orders):
        results.append(dict(id=goal["id"],j=goal["j"],center=goal["center"],top64=order[:64],
                            first=min(order.index(i)+1 for i in goal["wins"]),
                            nominal=min(order.index(i)+1 for i in goal["nominal"])))
    groups={}
    for r in results:
        groups.setdefault((r["id"],r["j"]),[]).append(r)
    pairs=[g for g in groups.values() if len(g)==2]
    aggregate=dict(cases=len(results),pairs=len(pairs),median_rank=float(np.median([r["first"] for r in results])))
    for k in BUDGETS:
        aggregate[str(k)]=dict(robust=sum(r["first"]<=k for r in results),nominal=sum(r["nominal"]<=k for r in results),
                               bothGoals=sum(all(r["first"]<=k for r in g) for g in pairs),
                               byWorld={name:[sum(r["first"]<=k for r in results if r["id"]==name),
                                               sum(r["id"]==name for r in results)]
                                        for name in sorted(set(r["id"] for r in results))})
    return aggregate,results


def score(widths=WIDTHS, run=RUN, report_dir=REPORT):
    meta = json.loads((LABELS/"labels.json").read_text())
    sets = {s:[w["id"] for w in meta["worlds"] if w["split"]==s] for s in ("dev","test")}
    assert len(sets["dev"])==6 and len(sets["test"])==4 and sorted(sum(sets.values(),[]))==sorted(NAMES)
    ref={w["id"]:load_labels(w) for w in meta["worlds"]}
    report=dict(worlds=meta["worlds"],analytic_motion=meta["baseline"],models={})
    for w in widths:
        predictions={}
        for name in NAMES:
            with np.load(run/f"{w}-{name}.npz") as z:
                predictions[name]=dict(z)
        rows={n:{**ref[n],**predictions[n]} for n in NAMES}
        def dev(k):
            return np.concatenate([rows[n][k] for n in sets["dev"]])
        cut=curve(dev("score"),dev("hit")>0)[1]
        static_cut=curve(dev("support"),dev("surface"))[1]
        model=dict(pair_cut=cut,static_cut=static_cut)
        for split,names in sets.items():
            goals=[g for g in meta["goals"] if g["id"] in names]
            aggregate,orders=planning(predictions,goals)
            assert aggregate["cases"]==(28 if split=="dev" else 19)
            result=metrics([rows[n] for n in names],cut,static_cut)
            model[split]=dict(result,planning=aggregate,by_world={n:metrics([rows[n]],cut,static_cut) for n in names})
            (run/f"{w}-{split}-rank.json").write_text(json.dumps(orders))
            print(w,split,result["pair"]["average_precision"],result["pair"]["f1"],result["target_fde_m"],
                  result["target_on_hit_m"],[aggregate[str(k)]["robust"] for k in BUDGETS])
        report["models"][str(w)]=model
    (report_dir/"results.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    torch.set_num_threads(2)
    check_models()
    for width in WIDTHS:
        predict(width)
    score()

