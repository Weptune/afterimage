"""Instrument the frozen B1 production rollout on crossed B1.5 scenes.

Each intervention changes only the private slots entering the second shot.
A donor has the same candidate index, with one experimental factor changed.
No observation bank, reference, parameter, or file from B1 is modified.
"""
from collections import defaultdict
import torch
import numpy as np

from .diagnose_b15_heads import DEVICE, DTYPE, OUT, ROOT, load_model, validate
from .eval_gate_b15 import (evaluate_family, FrozenDINOVisualProbe, load_frozen, read_inputs,
                            encode, MODES)
from .build_gate_b15 import write_json

SWAPS = {"geometry": [2,3,0,1], "push": [1,0,3,2]}


def rms(x):
    return x.float().square().mean().sqrt()


def sensitivity(x):
    # Input [4, ..., features]. Hold one factor fixed and change the other.
    return torch.stack([rms(x.float() - x[ix].float()) for ix in SWAPS.values()])


def geometry_direction(x):
    return (x[2:].float()-x[:2].float()).flatten(1)


def alignment(x, y):
    return torch.nn.functional.cosine_similarity(geometry_direction(x), geometry_direction(y))


def trace(model, probe, family, features, mode, intervention="none"):
    n = len(family["menu"])
    cut = len(family["first"][0]) - (6 if mode == "observed" else 0)
    result = {}
    step = -1
    base = intervention == "none"
    checkpoints = {0:"start", cut:"cut"}
    if mode == "imagined":
        checkpoints.update({1:"aim", 2:"strike", 3:"retract", 6:"delay"})
    if base:
        puck = torch.as_tensor(family["rgb"][:,:2],device=DEVICE).int()
        r,g,b = puck.unbind(-1)
        mask = (r>160)&(g<230)&(b<90)
        mask[:,:,:64] = False
        mask[:,:,132:] = False
        masks = mask.reshape(4,2,14,14,14,14).any((3,5)).view(4,2,196)
        z = features[:,0].to(DEVICE).float()
        with torch.autocast("cuda",dtype=DTYPE):
            projected = model.in_proj(z)
        result["input"] = sensitivity(z)
        result["projected"] = sensitivity(projected)
        result["projected_direction"] = geometry_direction(projected)
        result["input_direction"] = geometry_direction(z)

    def on_input(module, args):
        nonlocal step
        if args[0].shape[0] != 4*n:
            return
        step += 1
        if not base:
            return
        if step in checkpoints:
            z = args[0][::n].float()
            result["grid_"+checkpoints[step]] = sensitivity(z)
            if step == 1 and mode == "imagined":
                actual = features[:,1].to(DEVICE).float()
                start = features[:,0].to(DEVICE).float()
                result["aim_actual"] = sensitivity(actual)
                result["aim_alignment"] = alignment(z,actual)
                result["aim_copy_alignment"] = alignment(start,actual)
                result["aim_update_alignment"] = alignment(z-start,actual-start)
                result["aim_mse_ratio"] = rms(z-actual).square()/rms(start-actual).square()

    def on_block(module,args):
        # The dense reference has only four streams. Private branches have 4*n.
        if args[0].shape[0] != 4*n:
            return
        mem = args[3]
        if step == cut and intervention in SWAPS:
            # This tensor is the private clone local to rollout_counterfactual.
            with torch.no_grad():
                view = mem.view(4,n,*mem.shape[1:])
                view.copy_(view[SWAPS[intervention]])
            result["swapped"] = 1
        if not base:
            return
        if step in checkpoints:
            before = mem[::n].float().clone()
            result["mem_"+checkpoints[step]] = sensitivity(before)
            result["slots_"+checkpoints[step]] = before
        if step in (0,1) and mode == "imagined" and args[2] is not None:
            ids = args[2][::n]
            visible = masks[:,step]
            result[f"route_{step}"] = visible.gather(1,ids).sum(1)/visible.sum(1).clamp_min(1)
            true = features[:,step].to(DEVICE).float()
            change = (true-true[SWAPS["geometry"]]).square().sum(-1)
            result[f"retained_{step}"] = change.gather(1,ids).sum(1)/change.sum(1).clamp_min(1e-8)

    def on_output(module, args, output):
        result["logit"] = output["exit_logit"].float().view(4,n)
        if base:
            x = args[0].float().view(4,n,196,384)
            result["grid_final"] = sensitivity(x)

    handles = [model.in_proj.register_forward_pre_hook(on_input),
               model.blocks[0].register_forward_pre_hook(on_block),
               model.outcome_head.register_forward_hook(on_output)]
    try:
        result["pred"] = evaluate_family(model,probe,family,features,mode,DEVICE)
        assert step == cut+6
        if not base:
            assert result.pop("swapped") == 1
    finally:
        for handle in handles:
            handle.remove()
    return {k:v.cpu().numpy() if torch.is_tensor(v) else v for k,v in result.items()}


def agreement(x):
    """Compare the direction of moving the puck upwards in distinct layouts, no fit."""
    x = x.astype(np.float64).reshape(len(x),2,-1)
    x = x/np.maximum(1e-20,np.linalg.norm(x,axis=2,keepdims=True))
    sims = np.einsum("isd,jsd->ijs", x,x, optimize=True)
    upper = sims[np.triu_indices(len(x),k=1)]
    return dict(positive=float((upper>0).mean()), median_cosine=float(np.median(upper)))


@torch.inference_mode()
def main():
    torch.set_num_threads(3)
    OUT.mkdir(exist_ok=True)
    hashes = {}
    inputs = read_inputs(ROOT)
    z = encode(inputs,DEVICE,hashes)
    probe = load_frozen(FrozenDINOVisualProbe(),"frozen_visual_probe.pt",DEVICE,hashes)
    summary = {}
    for name in ["persistent_mem","dense_mem"]:
        net = load_model(name, hashes)
        validate(hashes)
        for mode in MODES:
            original = np.load(ROOT/"predictions"/(name+".npz"))[mode]
            data = defaultdict(list)
            for i,(f,feat) in enumerate(zip(inputs,z)):
                for iv in ["none",*SWAPS]:
                    result = trace(net,probe,f,feat,mode,iv)
                    if iv=="none":
                        np.testing.assert_allclose(result["pred"],original[i],rtol=0,atol=1e-6)
                    for k,val in result.items():
                        if k in ("projected_direction","input_direction"):
                            if mode=="observed":
                                continue
                        elif iv != "none":
                            k = iv+"_"+k
                        data[k].append(val)
            data = {k:np.stack(v) for k,v in data.items()}
            stats = {}
            for k,x in data.items():
                if k.endswith("_direction"):
                    stats[k] = agreement(x)
                elif k.startswith("slots_"):
                    stats[k] = agreement(x[:,2:]-x[:,:2])
                elif k.startswith(("mem_", "grid_", "route_", "retained_", "aim_")) or k in ("input","projected"):
                    stats[k] = x.mean(axis=0).tolist() if x.shape==(len(inputs),2) and "alignment" not in k else float(x.mean())
            delay = "slots_start" if mode=="observed" else "slots_delay"
            stats["max_delay_change"] = float(abs(data["slots_cut"]-data[delay]).max())
            tag = name+"_"+mode
            np.savez_compressed(OUT/(tag+".npz"), **{k:v for k,v in data.items() if not k.endswith("_direction")})
            summary[tag] = stats
            write_json(OUT/"trace.json",summary)
            print(tag, "mem_cut",stats["mem_cut"], "grid_final", stats["grid_final"],flush=True)


if __name__=="__main__":
    main()
