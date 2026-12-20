"""Same FP32 pair and optimization as fit_one_pair, restoring the rollout losses."""
import json
import time

import numpy as np
import torch

from . import train_gate_b16 as b
from .fit_one_pair import (OUT, ROOT, RANKED, IDS, MODES, STEPS, DEVICE, setup, load_model,
                           read_family, rollout, assess, exit_ranking, digest, write_json)


def control_step(net, batch):
    logits = []
    def save(module, inputs, output):
        logits.append(output["exit_logit"])
    h = net.outcome_head.register_forward_hook(save)
    try:
        # CUDA autocast disables itself for FP32. Verify the actual output dtype.
        base, _ = b.compute_group_step(net, batch, False, torch.float32)
    finally:
        h.remove()
    assert len(logits)==1 and logits[0].dtype == torch.float32
    extra, n = exit_ranking(logits[0], batch["y_exit"])
    assert n.item()==2
    return base + extra, logits[0].reshape(2,2), extra


def run():
    log = setup()
    pair = json.loads((OUT/"pair/pair.json").read_text())
    assert pair["start"] == log["history"][-1]["sha256"]
    folder = OUT/"control"
    folder.mkdir(exist_ok=False)
    shots = pair["shots"]
    y = np.array(pair["exits"])
    data = [b.read_training(ROOT/"train")[IDS[0]]]
    info = dict(start=pair["start"], shots=shots, modes={}, code=digest(__file__))
    start = time.monotonic()
    for mode in MODES:
        net = load_model(RANKED, log["history"][-1])
        ctx, _ = read_family(ROOT/"train", IDS[0], mode)
        batch = b.collate(data, mode=="imagined", [(0,0,np.array(shots))], DEVICE)
        np.testing.assert_array_equal(batch["y_exit"].cpu().numpy().reshape(2,2), y[:,shots])
        main = [p for k,p in net.named_parameters() if not k.startswith("outcome_head.")]
        opt = torch.optim.AdamW([dict(params=main, lr=1e-4),
                                 dict(params=net.outcome_head.parameters(), lr=3e-5)], weight_decay=0.)
        records = []
        for t in range(STEPS+1):
            net.train()
            opt.zero_grad(set_to_none=True)
            total, scores, extra = control_step(net, batch)
            rec = dict(step=t, loss=extra.item(), total=total.item(), logits=scores.detach().cpu().tolist())
            if t == 0:
                np.testing.assert_allclose(rec["logits"], pair["modes"][mode]["history"][0]["logits"],
                                           atol=2e-4, rtol=1e-4)
            if t % 10 == 0 or t == 1:
                net.eval()
                with torch.no_grad():
                    full = rollout(net, ctx, list(range(y.shape[1])))
                    rec["test"] = assess(full, y, shots)
                print(mode, t, rec["loss"], rec["test"]["two"]["success"], rec["test"]["all"]["success"], flush=True)
                net.train()
            if t < STEPS:
                total.backward()
                rec["grad"] = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.,
                                                            error_if_nonfinite=True).item()
                opt.step()
            records.append(rec)
        path = folder/f"pair_{mode}.pt"
        torch.save(dict(state_dict=net.state_dict(), mode=mode, steps=STEPS), path)
        info["modes"][mode] = dict(history=records, sha256=digest(path))
        info["seconds"] = round(time.monotonic()-start, 2)
        write_json(folder/"pair.json", info)
        del opt, net, main, total, scores, extra


if __name__ == "__main__":
    run()
