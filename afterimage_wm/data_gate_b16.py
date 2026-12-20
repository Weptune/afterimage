"""Read-only B1.6 batches and one-time encoding with the local, frozen DINOv2."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import time

import numpy as np
import torch

from .build_gate_b16 import PROTOCOL, ROOT, SPLITS, digest, write_json


def manifest_at(base):
    m=json.loads((base/"manifest.json").read_text())
    if m["protocol"]!=PROTOCOL or m["split"]!=base.name:
        raise ValueError("Unexpected dataset")
    return m


@torch.inference_mode()
def encode_split(base, encoder, weight_hash):
    manifest=manifest_at(base)
    start=time.perf_counter()
    cache=base/"features"
    cache.mkdir(exist_ok=True)
    hashes={}
    count=0
    for i in range(len(manifest["families"])):
        src=base/f"frames_{i:03d}.npz"
        if digest(src)!=manifest["sha256"][src.name]:
            raise ValueError(src)
        path=cache/f"z_{i:03d}.npy"
        with np.load(src,allow_pickle=False) as f:
            rgb=f["rgb"]
        if not path.exists():
            values=encoder(rgb).cpu().numpy()
            tmp=path.with_suffix(".partial.npy")
            np.save(tmp,values,allow_pickle=False)
            tmp.rename(path)
        values=np.load(path,mmap_mode="r",allow_pickle=False)
        if (values.shape!=(len(rgb),196,384) or values.dtype!=np.float16
                or not np.isfinite(values).all()):
            raise ValueError(path)
        count+=len(values)
        hashes[path.name]=digest(path)
        if (i+1)%16==0:
            print(base.name,i+1,count,"frames",round(time.perf_counter()-start,1),"s",flush=True)
    write_json(cache/"index.json",dict(encoder="dinov2_vits14",weights=weight_hash,
               dataset_sha256=digest(base/"manifest.json"),frames=count,
               hashes=hashes,bytes=sum((cache/f).stat().st_size for f in hashes),
               seconds=round(time.perf_counter()-start,2)))


@dataclass(frozen=True)
class Context:
    """Four independent roots. Within each root, shots share its observations only."""
    z_observed: torch.Tensor         # [4, observed frames, 196, 384]
    observed_commands: torch.Tensor  # [4, observed frames, 2], home precedes step 0
    commands: torch.Tensor           # [4, shots, remaining time, 2]
    reference_commands: torch.Tensor # [4, remaining time, 2], hold home


@dataclass(frozen=True)
class Targets:
    """Never pass these values to the rollout or router."""
    z_future: torch.Tensor
    contact: torch.Tensor
    exit: torch.Tensor
    final_xy: torch.Tensor
    hidden_xy: torch.Tensor
    reveal: torch.Tensor


def read_family(base: Path, family: int, mode: str, shots=None):
    """Materialize selected shots from a single layout. Select shots before batching.

    'imagined' sees frame 0. 'observed' sees frames 0..6, including the commanded
    push. Pass the first three Context tensors through the usual B1 observation
    and rollout code with four reference groups. Do not use the old T1 pair
    collator, which would share memory across different observed histories.
    """
    if mode not in ("imagined","observed"):
        raise ValueError(mode)
    t=0 if mode=="imagined" else 6
    with np.load(base/f"frames_{family:03d}.npz",allow_pickle=False) as f:
        first,home,menu,ids=f["first"],f["home"],f["menu"],f["frame_ids"]
    selected=np.arange(len(menu)) if shots is None else np.asarray(shots)
    if (selected.ndim!=1 or not len(selected) or selected.dtype.kind not in "iu"
            or selected.min()<0 or selected.max()>=len(menu)):
        raise ValueError("Expected valid shot indices")
    z=np.load(base/"features"/f"z_{family:03d}.npy",mmap_mode="r",allow_pickle=False)
    a=np.tile(first,(2,1,1))
    commands=np.concatenate((np.repeat(a[:,None,t:],len(selected),axis=1),
                             np.tile(menu[selected][None],(4,1,1,1))),axis=2)
    obs=np.concatenate((np.tile(home,(4,1,1)),a[:,:t]),axis=1)
    ctx=Context(torch.from_numpy(z[ids[:,0,:t+1]]).float(),torch.from_numpy(obs),
                torch.from_numpy(commands),torch.from_numpy(np.tile(home,(4,commands.shape[2],1))))
    with np.load(base/f"truth_{family:03d}.npz",allow_pickle=False) as f:
        labels=torch.from_numpy(f["labels"][:,selected]).float()
        targets=Targets(torch.from_numpy(z[ids[:,selected,t+1:]]),labels[...,0],labels[...,1],
                        labels[...,2:4],torch.from_numpy(f["hidden_xy"]).float(),
                        torch.from_numpy(f["reveal"][:,selected]))
    return ctx,targets


if __name__=="__main__":
    from .diagnose_b15_heads import Encoder
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=ROOT)
    parser.add_argument("--split",choices=[*SPLITS,"both"],default="both")
    args=parser.parse_args()
    torch.set_num_threads(3)
    hashes={}
    with torch.inference_mode():
        enc=Encoder(hashes)
        expected=json.loads(Path("runs/gate-b15/dev/predictions/persistent_mem.json").read_text())["weights"]
        name="dinov2_vits14_pretrain.pth"
        if hashes[name]!=expected[name]:
            raise ValueError("Frozen encoder differs from B1.5")
        for split in SPLITS:
            if args.split in ("both",split):
                encode_split(args.root/split,enc,hashes[name])
