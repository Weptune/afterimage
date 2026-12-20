"""Causal substitutions in the existing sparse branch memory writer during entry."""
import numpy as np
import torch

from .diagnose_b15_heads import DEVICE, ROOT, OUT, load_model, validate
from .eval_gate_b15 import (evaluate_family, FrozenDINOVisualProbe, load_frozen, read_inputs, encode)
from .diagnose_b15_trace import SWAPS


def substitute(model, probe, data, features, source):
    """Only alter inputs to the private memory writer. The grid still gets the original actions."""
    n = len(data["menu"])
    calls = 0
    def writer(module, args):
        nonlocal calls
        mem, tokens, delta, action = args
        if len(mem) != 4*n:  # exclude observation initialization and dense reference
            return
        t = calls
        calls += 1
        if t >= 3:  # step 0 lateral, step 1 strike, step 2 retract, then stationary
            return
        def other(x):
            return x.reshape(4,n,*x.shape[1:])[SWAPS["push"]].reshape_as(x)
        if source in ("action", "both"):
            action = other(action)
        if source in ("tokens", "both"):
            tokens, delta = other(tokens), other(delta)
        return mem,tokens,delta,action

    handle = model.mem_writer.register_forward_pre_hook(writer)
    try:
        result = evaluate_family(model, probe, data, features, "imagined", DEVICE)
        assert calls==len(data["first"][0])+7
    finally:
        handle.remove()
    return result[...,0]


@torch.inference_mode()
def main():
    torch.set_num_threads(3)
    hashes = {}
    inputs = read_inputs(ROOT)
    z = encode(inputs, DEVICE, hashes)
    model = load_model("persistent_mem", hashes)
    probe = load_frozen(FrozenDINOVisualProbe(),"frozen_visual_probe.pt",DEVICE,hashes)
    validate(hashes)
    original = np.load(ROOT/"predictions/persistent_mem.npz")["imagined"][...,0]
    results = {}
    for source in ("action","tokens","both"):
        pred = np.stack([substitute(model,probe,f,x,source) for f,x in zip(inputs,z)])
        results[source] = pred
        print(source,"mean absolute shift",float(abs(pred-original).mean()),
              "distance to opposite push",float(abs(pred-original[:,SWAPS["push"]]).mean()),flush=True)
    np.savez_compressed(OUT/"writer.npz",**results)


if __name__ == "__main__":
    main()
