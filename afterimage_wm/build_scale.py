"""Deterministic source banks for the scaling matrix. No ML dependencies."""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from .build_cascade import digest
from .hidden_physics import FRAMES, layout
from .scale_physics import BANDS, LAWS, simulate, twin_values
from .scaling_plan import (ACTIONS, BATCH, DIVERSITIES, PANELS, SEEDS, STEPS,
                           VOLUMES, draws, family, roster)

# A block is a fixed address in the RNG namespace, independent of loader chunking.
BLOCK = 192
SPLITS = {"train":0,"dev":1,"calibration":2}
VERSION = 1


@dataclass(frozen=True)
class Bank:
    pairs: int = 768
    diversity: int = 3
    panel: int = 0
    seed: int = 601
    split: str = "train"

    def __post_init__(self):
        if (self.pairs not in VOLUMES or self.diversity not in DIVERSITIES
                or self.panel not in PANELS or self.seed not in SEEDS or self.split not in SPLITS):
            raise ValueError("Unsupported source bank. Final test laws and streams are reserved.")

    @classmethod
    def from_job(cls,job):
        return cls(*(int(job[k]) for k in ("pairs","families","panel","seed")))


def base_block(seed,split,index):
    """Common random numbers for geometry, menu, commands, goals and twin strengths."""
    if not (0<=index<max(VOLUMES)//BLOCK and seed in SEEDS and split in SPLITS):
        raise ValueError("Invalid source address")
    def stream(tag):
        return np.random.default_rng([7000+seed,VERSION,SPLITS[split],index,tag])
    # Retain the hidden benchmark's exact arena and reset distribution. Draw
    # menus and supports on independent streams so geometry never keys their order.
    d,_ = layout(stream(0),BLOCK)
    d["actions"] = layout(stream(1),BLOCK)[0]["actions"]
    d["demo_actions"] = layout(stream(2),BLOCK)[0]["demo_actions"]
    b = d["bodies"]
    center = .5*(b[:,[1,3],[0,1]]+b[:,[2,4],[0,1]])
    half = b[:,[2,4],[0,1]]-center-.02
    goals = np.empty((BLOCK,2,5))
    rng = stream(3)
    for j in (0,2):
        goals[:,:,j:j+2] = center[:,None]+half[:,None]*rng.uniform(
            [-.18,-.72],[.84,.72],(BLOCK,2,2))
    goals[...,4] = np.array([.22,.91])[rng.random((BLOCK,2)).argsort(1)]
    return d,goals,stream(4).random((BLOCK,2)),stream(5).random(BLOCK)<.5


def render(base,laws,substeps=12):
    """Private row order is pair-major with a randomized physical side per twin."""
    public,goals,quantile,flip = base
    laws = np.asarray(laws)
    n = len(goals)
    if laws.shape!=(n,) or not np.isin(laws,LAWS).all():
        raise ValueError("Invalid law assignment")
    d = {k:np.repeat(x,2,axis=0) for k,x in public.items()}
    observed = np.empty((2*n,3,FRAMES,2),np.float32)
    target = np.empty((2*n,ACTIONS,FRAMES,2),np.float32)
    values = np.empty(2*n)
    support_hit = np.zeros((2*n,3),bool)
    query_hit = np.zeros((2*n,ACTIONS),bool)
    for name in np.unique(laws):
        pairs = np.flatnonzero(laws==name)
        rows = (2*pairs[:,None]+[0,1]).ravel()
        h = twin_values(name,quantile[pairs],flip[pairs]).ravel()
        values[rows] = h
        for prefix,xy,hit in (("demo_",observed,support_hit),("",target,query_hit)):
            xy[rows],hit[rows] = simulate(d[prefix+"bodies"][rows],d[prefix+"actions"][rows],
                                         name,h,substeps)
    return dict(inputs=d,clips=dict(observed=observed),goals=dict(goals=np.repeat(goals,2,axis=0)),
                truth=dict(target=target,law=np.repeat(laws,2).astype("U20"),coefficient=values,
                           support_hit=support_hit,query_hit=query_hit))


def assignments(spec,index):
    return np.array([family(i,spec.diversity,spec.panel,spec.seed)
                     for i in range(index*BLOCK,(index+1)*BLOCK)])


def block(spec,index):
    if index<0 or index>=spec.pairs//BLOCK:
        raise IndexError(index)
    return render(base_block(spec.seed,spec.split,index),assignments(spec,index))


def blocks(spec):
    for index in range(spec.pairs//BLOCK):
        yield block(spec,index)


def materialize(spec):
    """One in-memory bank. Preallocate to avoid a second full copy on concatenation."""
    result = {}
    for i,chunk in enumerate(blocks(spec)):
        for section,table in chunk.items():
            dest = result.setdefault(section,{})
            for k,x in table.items():
                if i==0:
                    dest[k] = np.empty((spec.pairs*2,*x.shape[1:]),dtype=x.dtype)
                dest[k][2*i*BLOCK:2*(i+1)*BLOCK] = x
    result["truth"]["twin"] = np.arange(2*spec.pairs)^1
    return result


def batch_indices(spec):
    """Return paired row and menu indices. Use only inside the loader."""
    if spec.split!="train":
        raise ValueError("Only training banks have an exposure schedule")
    schedule = iter(draws(spec.pairs,spec.seed))
    for _ in range(STEPS):
        pairs,shots = np.asarray([next(schedule) for _ in range(BATCH//2)]).T
        yield (2*pairs[:,None]+[0,1]).ravel(),np.repeat(shots,2)


def examples(spec):
    """Yield public inputs with a one-command menu, clips, and separate XY targets."""
    if spec.split!="train":
        raise ValueError("Cannot use validation or calibration for fitting")
    bank = materialize(spec)
    for rows,shots in batch_indices(spec):
        data = {k:(x[rows,shots][:,None] if k=="actions" else x[rows])
                for k,x in bank["inputs"].items()}
        yield data,bank["clips"]["observed"][rows],bank["truth"]["target"][rows,shots]


def export(spec,out):
    """Optional one-bank export compatible with build_hidden.read and observations."""
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(out)
    key = f"{spec.split}/d{spec.diversity}/p{spec.panel}"
    folder = out/key
    folder.mkdir(parents=True,exist_ok=True)
    meta = dict(version=VERSION,bank=vars(spec),numpy=np.__version__,pairs={key:spec.pairs},
                bands=BANDS,roster=roster(spec.diversity,spec.panel,spec.seed),files={},
                source={k:digest(Path(__file__).with_name(k+".py")) for k in
                        ("scaling_plan","hidden_physics","scale_physics","build_scale")})
    for name,table in materialize(spec).items():
        file = folder/(name+".npz")
        np.savez_compressed(file,**table)
        meta["files"][key+"/"+file.name] = digest(file)
    (out/"manifest.json").write_text(json.dumps(meta,indent=2)+"\n")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs",type=int,choices=VOLUMES,default=768)
    parser.add_argument("--diversity",type=int,choices=DIVERSITIES,default=3)
    parser.add_argument("--panel",type=int,choices=PANELS,default=0)
    parser.add_argument("--seed",type=int,choices=SEEDS,default=601)
    parser.add_argument("--split",choices=SPLITS,default="train")
    parser.add_argument("--out",required=True,type=Path)
    args = parser.parse_args()
    export(Bank(args.pairs,args.diversity,args.panel,args.seed,args.split),args.out)
