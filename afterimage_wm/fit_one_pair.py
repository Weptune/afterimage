"""Isolate one geometry pair with two reciprocal exit outcomes, rank loss only."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from .build_gate_b16 import ROOT, digest, write_json
from .data_gate_b16 import read_family
from .eval_eight import load_model, DEVICE
from .overfit_gate_b16 import IDS
from .rank_eight import OUT as RANKED, exit_ranking
from .score_eight import MODES, exact_inputs


OUT = Path("runs/gate-b16-gradient")
STEPS = 100


def setup():
    torch.set_num_threads(3)
    torch.manual_seed(1729)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    log = json.loads((RANKED/"train.json").read_text())
    for name, sha in log["files"].items():
        assert digest(Path(__file__).with_name(name)) == sha
    assert log["ids"] == IDS and log["history"][-1]["updates"] == 1160
    assert log["training"] == digest(ROOT/"train/manifest.json")
    return log


def reciprocal(y, aims):
    """Nearest to the median of each exclusive success band, using labels only."""
    picks = []
    for i in (0, 1):
        ok = np.flatnonzero(y[i] & ~y[1-i])
        if not len(ok):
            raise ValueError("No exclusive success")
        picks.append(int(ok[np.argmin(abs(aims[ok]-np.median(aims[ok])))]))
    return picks


def rollout(net, ctx, picks, push=0, intervention="none"):
    # Geometry-major. The only real frames are the prefix supplied by Context.
    roots = [push, push+2]
    obs = ctx.z_observed[roots].to(DEVICE)
    history = ctx.observed_commands[roots].to(DEVICE)
    a = ctx.commands[roots][:, picks].to(DEVICE)
    m = net.observe_prefix(obs, history)
    n = len(picks)
    out = net.rollout_counterfactual(
        obs[:, -1].repeat_interleave(n, 0), m.repeat_interleave(n, 0),
        a.flatten(0, 1), history[:, -1].repeat_interleave(n, 0),
        ref_actions=ctx.reference_commands[roots].to(DEVICE), n_groups=2,
        cut_step=a.shape[2]-7, intervention=intervention)
    return out["outcomes"]["exit_logit"].reshape(2, n)


def assess(logits, labels, picks):
    """Both directions matter. Across positions is supervised, across shots is not."""
    s = logits.detach().cpu().numpy()
    if not np.isfinite(s).all():
        raise ValueError("Non-finite prediction")
    chosen = s[:, picks]
    assert np.array_equal(labels[:, picks], np.eye(2, dtype=bool))
    def choose(ids):
        idx = np.array(ids)[np.argmax(s[:, ids], axis=1)]
        return dict(indices=idx.tolist(), success=labels[np.arange(2), idx].tolist())
    return dict(logits=s.tolist(), pair_logits=chosen.tolist(),
                world_margin=(chosen.diagonal()-chosen[::-1].diagonal()).tolist(),
                aim_margin=(chosen.diagonal()-chosen[:, ::-1].diagonal()).tolist(),
                two=choose(picks), all=choose(list(range(s.shape[1]))),
                other=choose([i for i in range(s.shape[1]) if i not in picks]))


def run(out):
    log = setup()
    out.mkdir(parents=True, exist_ok=False)
    labels, aims = exact_inputs([IDS[0]])
    y, a = labels[0, [0, 2], :, 1], aims[0]
    shots = reciprocal(y, a)
    target = torch.as_tensor(y[:, shots], device=DEVICE)
    info = dict(layout=IDS[0], push=0, shots=shots, aims_mm=a.tolist(), exits=y.tolist(),
                start=log["history"][-1]["sha256"], modes={}, code=digest(__file__))
    start = time.monotonic()
    for mode in MODES:
        net = load_model(RANKED, log["history"][-1])
        ctx, _ = read_family(ROOT/"train", IDS[0], mode)
        assert torch.equal(ctx.commands[0], ctx.commands[2])
        main = [p for k,p in net.named_parameters() if not k.startswith("outcome_head.")]
        opt = torch.optim.AdamW([dict(params=main, lr=1e-4),
                                 dict(params=net.outcome_head.parameters(), lr=3e-5)], weight_decay=0.)
        records = []
        for t in range(STEPS+1):
            net.train()
            opt.zero_grad(set_to_none=True)
            logits = rollout(net, ctx, shots)
            loss, count = exit_ranking(logits, target)
            assert count.item() == 2
            rec = dict(step=t, loss=loss.item(), logits=logits.detach().cpu().tolist())
            if t % 10 == 0 or t == 1:
                net.eval()
                with torch.no_grad():
                    full = rollout(net, ctx, list(range(len(a))))
                    rec["test"] = assess(full, y, shots)
                    if t in (0, STEPS):
                        rec["erase"] = assess(rollout(net, ctx, list(range(len(a))),
                                                     intervention="erase_mem"), y, shots)
                print(mode, t, round(loss.item(), 6), rec["test"]["two"],
                      rec["test"]["all"], rec["test"]["other"], flush=True)
                net.train()
            if t < STEPS:
                loss.backward()
                assert all(p.grad is None for p in net.router.parameters())
                rec["grad"] = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.,
                                                            error_if_nonfinite=True).item()
                opt.step()
            records.append(rec)
        path = out/f"pair_{mode}.pt"
        torch.save(dict(state_dict=net.state_dict(), mode=mode, steps=STEPS), path)
        info["modes"][mode] = dict(history=records, sha256=digest(path))
        info["seconds"] = round(time.monotonic()-start, 2)
        write_json(out/"pair.json", info)
        del opt, net, main, loss, logits


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT/"pair")
    run(parser.parse_args().out)
