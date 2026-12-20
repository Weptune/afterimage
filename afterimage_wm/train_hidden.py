"""First paired hidden-physics experiment. Fit from scratch on the three source factors."""
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from .build_cascade import digest
from .build_hidden import OUT as DATA, observations, read
from .context_models import ContextNet, inputs, select
from .hidden_physics import SOURCE
from .transfer_models import KINDS, SCALE, SEEDS

OUT = Path("runs/hidden-first-paired")
STEPS, PAIRS, LR = 4800, 32, .0025
METHODS = tuple(k+suffix for suffix in ("","_blind") for k in KINDS)


def sources():
    return {name:digest(Path(__file__).with_name(name+".py")) for name in
            ("train_hidden","hidden_physics","build_hidden","score_hidden","score_demo",
             "suite_tasks","score_suite","transfer_models","demo_memory","context_models")}


def data_for(d, clips, device):
    if d["bodies"][:,5:,6].any() or d["scene"][:,2:].any():
        raise ValueError("Unexpected bodies, delay or private scene fields")
    return inputs(dict(d,bodies=d["bodies"][:,:5],demo_bodies=d["demo_bodies"][:,:5]),clips,device)


@torch.inference_mode()
def predict_xy(net, data, start, blank=False):
    # Identical matrix shapes for every forward pass, including the last chunk.
    n, menu = data[4].shape[:2]
    ids = torch.arange(n*menu, device=data[0].device)
    blocks = []
    for part in ids.split(400):
        fixed = F.pad(part,(0,400-len(part)))
        y = net(*select(data,fixed//menu,fixed%menu),blank=blank)
        blocks.append(y[:len(part),:,0,:2])
    xy = torch.cat(blocks).reshape(n,menu,-1,2).cpu().numpy()/SCALE[:2]
    return xy+start[:,None,None].astype(np.float32)


def dataset(split, device):
    if split not in ("train","dev"):
        raise ValueError("Source splits only")
    rows = []
    for factor in SOURCE:
        key = f"{split}/familiar/{factor}"
        d, clips = observations(DATA,key)
        truth = read(DATA,key,"truth")
        twins = truth["twin"]
        left = np.where(np.arange(len(twins))<twins)[0]
        order = np.stack((left,twins[left]),1).reshape(-1)
        np.testing.assert_array_equal(np.sort(order),np.arange(len(twins)))
        for x in d.values():
            np.testing.assert_array_equal(x,x[twins])
        rows.append({k:v[order] for k,v in dict(d,clips=clips,xy=truth["target"]).items()})
    batch = {k:np.concatenate([r[k] for r in rows]) for k in rows[0]}
    clips, xy = batch.pop("clips"), batch.pop("xy")
    x = data_for(batch,clips,device)
    start = batch["bodies"][:,0,:2]
    if split=="dev":
        return x,start,xy
    target = (xy-start[:,None,None]).astype(np.float32)*SCALE[:2]
    return x,torch.as_tensor(target,device=device)


def schedule(seed, rows, menu, device):
    # Same action on both twins in each minibatch. Pair identity never enters the model.
    count = rows//(2*len(SOURCE))
    rng = torch.Generator(device=device).manual_seed(seed+30000)
    ids = torch.randint(count*menu,(STEPS,len(SOURCE),PAIRS),device=device,generator=rng)
    ids += torch.arange(len(SOURCE),device=device)[None,:,None]*count*menu
    first = (ids//menu)*2*menu+ids%menu
    return torch.stack((first,first+menu),-1).flatten(1)


def fit(method, seed, data, target):
    torch.manual_seed(seed)
    net = ContextNet(method.split("_")[0],"context").cuda()
    opt = torch.optim.AdamW(net.parameters(),lr=LR,weight_decay=.01,fused=True)
    menu = target.size(1)
    batches = schedule(seed,len(target),menu,"cuda")
    ids = batches[0].clone()
    blind = method.endswith("_blind")

    def backward():
        opt.zero_grad(set_to_none=True)
        scene,shot = ids//menu,ids%menu
        pred = net(*select(data,scene,shot),blank=blind)[:,:,0,:2]
        loss = F.smooth_l1_loss(pred,target[scene,shot],beta=.10)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        return loss

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            backward()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        loss = backward()
    history = []
    for step in range(STEPS):
        ids.copy_(batches[step])
        graph.replay()
        opt.param_groups[0]["lr"] = .00005+(LR-.00005)*(.5+.5*math.cos(math.pi*step/STEPS))
        opt.step()
        if step==0 or (step+1)%600==0:
            history.append([step+1,loss.item()])
            if not math.isfinite(history[-1][1]):
                raise RuntimeError("Nonfinite training loss")
    return net.eval(),history


def load(method, seed, device):
    net = ContextNet(method.split("_")[0],"context")
    net.load_state_dict(torch.load(OUT/f"{method}_{seed}.pt",map_location="cpu",weights_only=True))
    return net.eval().requires_grad_(False).to(device)


def train():
    if (OUT/"locked.json").exists():
        raise FileExistsError(OUT)
    OUT.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    manifest = json.loads((DATA/"manifest.json").read_text())
    code = sources()
    if any(code[k]!=v for k,v in manifest["source"].items()):
        raise ValueError("Benchmark changed")
    plan = dict(source=code, data=digest(DATA/"manifest.json"), methods=list(METHODS),
        seeds=list(SEEDS), factors=list(SOURCE), initialization="scratch, paired", steps=STEPS,
        lr=LR, pairs_per_factor=PAIRS, target="tracked XY displacement, smooth L1",
        selection="fixed last update", primary=manifest["primary"],
        contrasts=["each model vs common ceiling, per new law and macro",
                   "matched vs twin swap", "rollout vs direct", "separately trained blind models",
                   "replay and source-equation controls"],
        uncertainty="10000 paired layout bootstraps within each factor after averaging seeds",
        device=torch.cuda.get_device_name(), torch=str(torch.__version__))
    path = OUT/"protocol.json"
    if path.exists() and json.loads(path.read_text())!=plan:
        raise ValueError("Protocol changed")
    path.write_text(json.dumps(plan,indent=2)+"\n")
    training = dataset("train","cuda")
    dev,start,truth = dataset("dev","cuda")
    print("Source paths",training[1].shape,"validation",truth.shape,flush=True)
    results = {}
    for seed in SEEDS:
        for method in METHODS:
            key = f"{method}_{seed}"
            file = OUT/(key+".pt")
            log = file.with_suffix(".json")
            if not log.exists():
                t = time.perf_counter()
                model,history = fit(method,seed,*training)
                torch.save(model.state_dict(),file)
                blind = method.endswith("_blind")
                pred = predict_xy(model,dev,start,blank=blind)
                other = predict_xy(load(method,seed,"cuda"),dev,start,blank=blind)
                np.testing.assert_array_equal(pred,other)
                if blind:
                    np.testing.assert_allclose(pred[::2],pred[1::2],atol=1e-6,rtol=0)
                mm = np.linalg.norm(pred-truth,axis=-1).reshape(len(SOURCE),-1).mean(1)*1000
                stats = dict(sha256=digest(file),loss=history,dev_mm=dict(zip(SOURCE,mm.tolist())),
                             params=sum(p.numel() for p in model.parameters()),seconds=time.perf_counter()-t)
                log.write_text(json.dumps(stats,indent=2))
            stats = json.loads(log.read_text())
            if digest(file)!=stats["sha256"]:
                raise ValueError("Checkpoint changed")
            results[key] = stats
            print(key,"validation mm",round(np.mean(list(stats["dev_mm"].values())),2),
                  "seconds",round(stats["seconds"],1),flush=True)
    if sources()!=code or digest(DATA/"manifest.json")!=plan["data"]:
        raise ValueError("Source changed during fitting")
    (OUT/"locked.json").write_text(json.dumps(dict(protocol=plan,results=results),indent=2)+"\n")


if __name__=="__main__":
    train()
