"""Latch interventions with matched controls (replaces the broad shams of latch_interventions.py).

For each recipient episode and each factor, the edit is applied at the same set of positions in
four ways, so that a flip can be compared with controls of the same size and location:

  real       donor states from the same-layout episode that differs only in the factor
  same_ans   donor states from the same-layout episode (f, 1-l, s, m), whose whole episode has the
             same correct bay. A partial patch mixes the two histories, so the patched hybrid's
             correct answer can differ; this is reported but is not a valid sham. The natural
             answer-preserving control at matched positions is the lamp factor itself.
  identity   the recipient's own states (must change nothing; checks the patch machinery)
  noise      recipient states plus Gaussian noise scaled per position to the norm of (real - recipient)
             (a norm-matched, direction-random edit)

Positions: "evidence" (where the factor's input frames differ), "span" (from the first evidence
position to the step before the decision) and "final" (the decision position), each after the
first block (layer 0). Inputs are also spliced directly ("input" level, real donor only).

Rows record recipient and donor IDs, factor, edit kind, level, positions, the change in the safe-bay
probability, whether the choice flipped, and the edit's L2 norm. The joint check asks, per base
episode, whether fault flips, recorder flips and both together restore the answer simultaneously.

    python -m scripts.latch_interventions_v2 --checkpoints A.pt B.pt --out DIR
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from afterimage.latch_doors import CASES, Case, build, layout_range, libraries
from scripts.latch_interventions import DONORS, load, stacked

FACTORS = ("fault", "recorder", "both", "lamp")


@torch.inference_mode()
def states(model, f, a, v, stop):
    tok = model.tokens(f, a, v, stop)
    h = model.token_in(tok) + model.pos[:, :tok.shape[1]]
    return model.blocks[0](h)


@torch.inference_mode()
def finish(model, h0):
    h = h0
    for blk in model.blocks[1:]:
        h = blk(h)
    out = model.norm(h)[:, -1]
    return {k: head(out).softmax(-1) for k, head in model.heads.items()}


@torch.inference_mode()
def full(model, f, a, v, stop):
    return finish(model, states(model, f, a, v, stop))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoints", nargs="+", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--dev-layouts", type=int, default=48)
    a = p.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(0)
    _, dev = libraries()
    layouts = layout_range(7_100_000, a.dev_layouts, dev)
    rows = []
    for ck in a.checkpoints:
        model = load(ck)
        name = ck.parent.name
        for layout in layouts:
            eps = {c: build(layout, c, "send_left") for c in CASES}
            f0, a0, v = stacked([eps[c] for c in CASES])
            stop = layout.reveal
            h_rec = states(model, f0, a0, v, stop)
            base = finish(model, h_rec)["safe_bay"]
            same_ans = [eps[Case(c.fault_bay, 1 - c.left_at_fault, c.swap, c.lamp)] for c in CASES]
            fs, as_, _ = stacked(same_ans)
            h_same = states(model, fs, as_, v, stop)
            for factor in FACTORS:
                donors = [eps[DONORS[factor](c)] for c in CASES]
                fd, ad, _ = stacked(donors)
                diff = np.any(np.stack([d.inputs[:stop + 1] for d in donors]) != np.stack([eps[c].inputs[:stop + 1] for c in CASES]),
                              axis=(2, 3, 4)).any(0)
                ev = sorted(np.nonzero(diff)[0].tolist())
                levels = dict(evidence=ev, span=list(range(ev[0], stop)), final=[stop])
                h_real = states(model, fd, ad, v, stop)
                fi = f0.clone(); fi[:, ev] = fd[:, ev]
                outs = {("input", "real"): full(model, fi, a0, v, stop)["safe_bay"]}
                for lvl, pos in levels.items():
                    delta = (h_real - h_rec)[:, pos]
                    for kind, src in (("real", h_real), ("same_ans", h_same), ("identity", h_rec)):
                        h = h_rec.clone(); h[:, pos] = src[:, pos]
                        outs[(lvl, kind)] = (finish(model, h)["safe_bay"], (src - h_rec)[:, pos].flatten(1).norm(dim=1))
                    noise = torch.randn_like(delta)
                    noise = noise / noise.norm(dim=-1, keepdim=True).clamp_min(1e-9) * delta.norm(dim=-1, keepdim=True)
                    h = h_rec.clone(); h[:, pos] = h_rec[:, pos] + noise
                    outs[(lvl, "noise")] = (finish(model, h)["safe_bay"], noise.flatten(1).norm(dim=1))
                for i, c in enumerate(CASES):
                    b_choice = int(base[i].argmax())
                    for (lvl, kind), val in outs.items():
                        prob, norm = (val, None) if lvl == "input" else val
                        rows.append(dict(model=name, layout=layout.seed, recipient=eps[c].id, donor=donors[i].id,
                                         same_answer_donor=same_ans[i].id, factor=factor, level=lvl, kind=kind,
                                         positions=" ".join(map(str, levels.get(lvl, ev))),
                                         base_p_right=float(base[i][1]), p_right=float(prob[i][1]),
                                         flip=int(int(prob[i].argmax()) != b_choice),
                                         edit_norm="" if norm is None else float(norm[i]),
                                         expected_flip={"fault": 1, "recorder": 1, "both": 0, "lamp": 0}[factor]))
        print(name, flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    with open(a.out / "rows.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summary = {}
    for m in sorted({r["model"] for r in rows}):
        rs = [r for r in rows if r["model"] == m]
        tab = {}
        for factor in FACTORS:
            for lvl in ("input", "evidence", "span", "final"):
                for kind in ("real", "same_ans", "identity", "noise"):
                    sel = [r for r in rs if r["factor"] == factor and r["level"] == lvl and r["kind"] == kind]
                    if sel:
                        tab[f"{factor}/{lvl}/{kind}"] = dict(flip=float(np.mean([r["flip"] for r in sel])), n=len(sel),
                                                             mean_edit_norm=float(np.mean([r["edit_norm"] for r in sel])) if sel[0]["edit_norm"] != "" else None)
        joint = {}
        for rec in {r["recipient"] for r in rs}:
            get = lambda fac: next(r["flip"] for r in rs if r["recipient"] == rec and r["factor"] == fac and r["level"] == "input")
            joint[rec] = int(get("fault") == 1 and get("recorder") == 1 and get("both") == 0 and get("lamp") == 0)
        tab["joint_input_consistency"] = dict(rate=float(np.mean(list(joint.values()))), n=len(joint))
        summary[m] = tab
    (a.out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({m: {k: v for k, v in t.items() if "span" in k or "joint" in k} for m, t in summary.items()}, indent=1)[:4000])


if __name__ == "__main__":
    main()
