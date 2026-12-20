"""Eight-cell scaling pilot. Without --train this only lists the locked run matrix."""
import argparse
import csv
import gc
import hashlib
import json
import math
from pathlib import Path
import shutil
import time

import numpy as np
import torch

from .build_cascade import digest
from .build_scale import Bank, batch_indices, materialize
from .profile_scale import ShapeModel
from .scale_tokens import Tokens, forecast, trajectory_loss
from .scale_validation import TRANSFER, development, fingerprint, score_paths
from .scaling_plan import BATCH, DOC, STEPS, jobs

OUT = Path("runs/scale-pilot-v1")
CHECKS = (300,1200,2400,4800)
WARMUP, PEAK, FLOOR = 240,.0003,.00003
MICRO = 32
CHECKPOINT = 300
RECIPE = dict(steps=STEPS, batch=BATCH, micro=MICRO, snapshots=list(CHECKS), warmup=WARMUP,
              peak=PEAK, floor=FLOOR, betas=[.9,.95], decay=.01, clip=1., precision="bf16",
              loss="smooth_l1(4*xy_displacement,beta=0.1)", selection="last")


def pilot():
    rows = [r for r in jobs() if r["phase"]=="pilot"]
    with (DOC/"matrix.csv").open(newline="") as f:
        csv_rows = [r for r in csv.DictReader(f) if r["phase"]=="pilot"]
    if len(rows)!=8 or csv_rows!=[{k:str(v) for k,v in r.items()} for r in rows]:
        raise ValueError("Pilot differs from study matrix")
    return rows


def sources():
    return {k:digest(Path(__file__).with_name(k+".py")) for k in
            ("train_scale","scale_tokens","scale_validation","profile_scale","scaling_plan",
             "build_scale","scale_physics","hidden_physics","build_hidden","score_hidden",
             "score_demo","score_suite","suite_tasks","demo_memory","analyze_scale","preflight_scale")}


def write_json(path,record):
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(record,indent=2,allow_nan=False)+"\n")
    tmp.replace(path)


def rate(step):
    if not 1<=step<=STEPS:
        raise ValueError("Expected 1-based update")
    if step<=WARMUP:
        return PEAK*step/WARMUP
    return FLOOR+(PEAK-FLOOR)*.5*(1+math.cos(math.pi*(step-WARMUP)/(STEPS-WARMUP)))


def initialize(row,device):
    torch.manual_seed(row["init_seed"])
    net = ShapeModel(row["width"])
    if sum(p.numel() for p in net.parameters())!=row["parameters"]:
        raise ValueError("Parameter count changed")
    return net.to(device)


def state_hash(net):
    h = hashlib.sha256()
    for x in net.state_dict().values():
        h.update(x.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def dataset(spec,device):
    if spec.split!="train":
        raise ValueError("Only source training data allowed")
    bank = materialize(spec)
    identity = fingerprint(bank)
    tokens = Tokens(bank["inputs"],bank["clips"]["observed"],device)
    labels = tokens.labels(bank["truth"]["target"])
    return tokens,labels,identity


def tensors_for_step(pair,device):
    rows,shots = pair
    if (len(rows)!=BATCH or not np.array_equal(rows[::2]^1,rows[1::2])
            or not np.array_equal(shots[::2],shots[1::2])):
        raise ValueError("Unpaired training batch")
    return torch.as_tensor(np.stack([rows,shots]),device=device,dtype=torch.long).unbind()


def losses(net,tokens,labels,pair):
    rows,shots = tensors_for_step(pair,labels.device)
    for a,b in zip(rows.split(MICRO),shots.split(MICRO),strict=True):
        with torch.autocast("cuda",dtype=torch.bfloat16,enabled=labels.is_cuda):
            pred = net(tokens.get(a,b))
            yield_loss = trajectory_loss(pred,labels[a,b])
        yield yield_loss


def evaluation(net,dev,device,row):
    """No network access to goals, family labels or answers. Score after forecasting."""
    net.eval()
    report,paths = {},{}
    for key,bank in dev.items():
        tokens = Tokens(bank["inputs"],bank["clips"]["observed"],device)
        paths[key] = forecast(net,tokens)
    for key,bank in dev.items():
        pred = paths[key]
        entry = score_paths(bank,{"model":pred})
        m = entry["methods"]["model"]
        m["fraction_gap_recovered"] = m["above_blind"]/entry["utility_gap"]
        entry["xy_mm_by_frame"] = (np.linalg.norm(pred-bank["truth"]["target"],axis=-1)
                                    .mean((0,1))*1000).tolist()
        entry["forecast_sha256"] = hashlib.sha256(pred.tobytes()).hexdigest()
        if key=="source":
            laws = bank["truth"]["law"]
            seen = np.isin(laws,row["law_roster"].split("|"))
            entry["by_exposure"] = {}
            for label,mask in (("trained_laws",seen),("other_source_laws",~seen)):
                if not mask.any():
                    continue
                indices = np.flatnonzero(mask)
                np.testing.assert_array_equal(bank["truth"]["twin"][indices],indices[np.arange(len(indices))^1])
                subset = dict(inputs={"actions":bank["inputs"]["actions"][mask]},
                              goals={"goals":bank["goals"]["goals"][mask]},
                              truth={"target":bank["truth"]["target"][mask],"twin":np.arange(len(indices))^1})
                entry["by_exposure"][label] = score_paths(subset,{"model":pred[mask]})
            entry["source_mm"] = {str(k):float(np.linalg.norm(
                pred[laws==k]-bank["truth"]["target"][laws==k],axis=-1).mean()*1000)
                for k in np.unique(laws)}
        report[key] = entry
    for metric in ("above_blind","matched_minus_swapped","utility","mean_error_mm"):
        report["transfer_"+metric] = float(np.mean(
            [report[k]["methods"]["model"][metric] for k in TRANSFER]))
    return report,paths


def store(path,payload):
    temp = path.with_suffix(".tmp")
    torch.save(payload,temp)
    temp.replace(path)


def fit(row,dev,out,preflight):
    name = row["run"]
    final,log = out/(name+".pt"),out/(name+".json")
    resume = out/(name+".resume.pt")
    if log.exists():
        stats = json.loads(log.read_text())
        if (stats["job"]!=row or stats["weights"]!=digest(final)
                or stats["decisions"]!=digest(out/(name+".npz"))):
            raise ValueError("Completed run changed")
        return stats
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    spec = Bank.from_job(row)
    tokens,labels,identity = dataset(spec,"cuda")
    net = initialize(row,"cuda")
    ref = preflight["cells"][name]
    if identity!=ref["data"] or state_hash(net)!=ref["initial"]:
        raise ValueError("Data or initialization differs from preflight")
    optimizer = torch.optim.AdamW(net.parameters(),lr=PEAK,betas=tuple(RECIPE["betas"]),
                                  weight_decay=RECIPE["decay"],fused=True)
    completed,elapsed,history,validation = 0,0.,[],{}
    if resume.exists():
        saved = torch.load(resume,map_location="cpu",weights_only=True)
        if saved["run"]!=name:
            raise ValueError("A different run is incomplete")
        net.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        completed,elapsed = saved["step"],saved["elapsed"]
        history,validation = saved["history"],saved["validation"]
        del saved
    # No dropout, stochastic augmentation or random batches after initialization.
    # Regenerate consumed indices on restart to recover the exact next batch.
    net.train()
    tic = time.perf_counter()
    for step,pair in enumerate(batch_indices(spec),1):
        if step<=completed:
            continue
        for group in optimizer.param_groups:
            group["lr"] = rate(step)
        optimizer.zero_grad(set_to_none=True)
        total = 0.
        for loss in losses(net,tokens,labels,pair):
            scaled = loss*(MICRO/BATCH)
            scaled.backward()
            total = total+scaled.detach()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(),RECIPE["clip"],error_if_nonfinite=True)
        optimizer.step()
        if step==1 or step%100==0:
            history.append(dict(step=step,loss=total.item(),norm=norm.item(),lr=rate(step)))
            if not math.isfinite(history[-1]["loss"]):
                raise ValueError("Nonfinite loss")
        if step in CHECKS or step%CHECKPOINT==0:
            torch.cuda.synchronize()
            elapsed += time.perf_counter()-tic
            if step in CHECKS:
                summary,paths = evaluation(net,dev,"cuda",row)
                summary["train_seconds"] = elapsed
                validation[str(step)] = summary
                print(name,step,"loss",history[-1]["loss"],"transfer excess",
                      summary["transfer_above_blind"],flush=True)
                if step==STEPS:
                    from .analyze_scale import save_decisions
                    save_decisions(out/(name+".npz"),dev,paths)
                del paths
                net.train()
            if step<STEPS:
                store(resume,dict(run=name,step=step,elapsed=elapsed,history=history,
                                  validation=validation,model=net.state_dict(),
                                  optimizer=optimizer.state_dict()))
            tic = time.perf_counter()
    store(final,net.state_dict())
    reload_net = initialize(row,"cuda")
    reload_net.load_state_dict(torch.load(final,map_location="cpu",weights_only=True))
    if state_hash(net)!=state_hash(reload_net):
        raise RuntimeError("Final weight round-trip failed")
    stats = dict(job=row,history=history,validation=validation,train_seconds=elapsed,
                 weights=digest(final),decisions=digest(out/(name+".npz")),
                 peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                 peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
    write_json(log,stats)
    if resume.exists():
        resume.unlink()
    return stats


def checked_plan():
    preflight = json.loads((DOC/"preflight.json").read_text())
    plan = dict(source=sources(),matrix=digest(DOC/"matrix.csv"),recipe=RECIPE,
                jobs=pilot(),device=torch.cuda.get_device_name(),torch=str(torch.__version__),
                numpy=np.__version__)
    if any(v!=preflight[k] for k,v in plan.items()):
        raise ValueError("Repeat preflight after source, hardware or environment changes")
    plan["validation"] = preflight["validation"]
    plan["banks"] = {r["run"]:{k:preflight["cells"][r["run"]][k] for k in ("data","initial")}
                     for r in plan["jobs"]}
    return plan,preflight


def train(out):
    from .analyze_scale import analyze
    if (out/"locked.json").exists():
        raise FileExistsError("Pilot already locked")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("This recipe requires BF16 CUDA")
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    plan,preflight = checked_plan()
    out.mkdir(parents=True,exist_ok=True)
    protocol = out/"protocol.json"
    if protocol.exists():
        if json.loads(protocol.read_text())!=plan:
            raise ValueError("Pilot protocol changed")
    elif any(out.iterdir()):
        raise FileExistsError("Use an empty directory for a new pilot")
    else:
        write_json(protocol,plan)
    dev = development()
    if {k:fingerprint(b) for k,b in dev.items()}!=preflight["validation"]:
        raise ValueError("Development data changed")
    results = {}
    for row in plan["jobs"]:
        if shutil.disk_usage(out).free<500_000_000:
            raise OSError("Insufficient working space for checkpoints")
        results[row["run"]] = fit(row,dev,out,preflight)
    if sources()!=plan["source"]:
        raise ValueError("Implementation changed during pilot")
    analyze(out,results)
    write_json(out/"locked.json",dict(protocol=plan,results=results,summary=digest(out/"effects.json")))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train",action="store_true",help="Explicitly run/resume all eight jobs")
    parser.add_argument("--out",type=Path,default=OUT)
    args = parser.parse_args()
    if args.train:
        train(args.out)
    else:
        for row in pilot():
            print(row["run"],row["parameters"],"parameters")
        print("Preview only. No training requested.")
