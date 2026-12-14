"""Causal interventions on the memory of a latch sequence classifier.

For each development episode (the recipient) and each factor, a donor episode from the same
layout differs from the recipient in exactly that factor. The positions where the two input
sequences differ are found from the pixels and recorded. Three levels of intervention:

  input        replace the donor's frames at those positions (this equals the natural
               counterfactual episode, which is checked)
  stored_l0    replace only the stored states at those positions after the first Transformer
               block; every later position keeps the states it computed from the recipient's
               own history (an isolated edit of cached memory, no recomputation)
  stored_l1    the same after the second block, where only the final position reads nothing
               later (a location the decision no longer reads: expected to do nothing)
  span_l0      after the first block, every position from the first differing one up to (not
               including) the decision position: all cached history downstream of the evidence
  final_l0     after the first block, only the decision position itself

Factors (donor case relative to recipient (f, l, s, m)):
  fault      (1-f, l, s, m)       latch frames; the safe bay should flip
  recorder   (f, 1-l, 1-s, m)     recorder-panel frames only (current arrangement unchanged);
                                  the safe bay should flip
  both       (1-f, 1-l, 1-s, m)   both edits; the safe bay should stay
  lamp       (f, l, s, 1-m)       lamp frames; the safe bay should stay, the lamp answer flip
  sham       same case, another development layout, fault positions only; the fault value is
             preserved while the pixels change (different wall palette); nothing should change

Run on the saved component-supervised classifiers and on the label-only classifiers.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from afterimage.latch_doors import CASES, Case, build, layout_range, libraries
from afterimage.sequence_models import SequenceClassifier

LEVELS = ("input", "stored_l0", "stored_l1", "span_l0", "final_l0")
DONORS = {
    "fault": lambda c: Case(1 - c.fault_bay, c.left_at_fault, c.swap, c.lamp),
    "recorder": lambda c: Case(c.fault_bay, 1 - c.left_at_fault, 1 - c.swap, c.lamp),
    "both": lambda c: Case(1 - c.fault_bay, 1 - c.left_at_fault, 1 - c.swap, c.lamp),
    "lamp": lambda c: Case(c.fault_bay, c.left_at_fault, c.swap, 1 - c.lamp),
}


def load(path):
    """Rebuild a latch SequenceClassifier from its state dict (heads, comparisons, recall inferred)."""
    snap = torch.load(path, map_location="cpu", weights_only=True)
    state = snap["model"]
    heads = {k.split(".")[1]: v.shape[0] for k, v in state.items() if k.startswith("heads.") and k.endswith(".weight")}
    compare = state["cmp_q.weight"].shape[0] // 32 if "cmp_q.weight" in state else 0
    model = SequenceClassifier(heads, context=24, compare=compare)
    if any(k.startswith("recall.") for k in snap["model"]):
        model.enable_recall(24)
    model.load_state_dict(snap["model"])
    return model.eval()


def stacked(eps):
    f = torch.from_numpy(np.stack([e.inputs for e in eps]))
    a = torch.from_numpy(np.stack([e.actions for e in eps])).long()
    return f, a, [bool(x) for x in eps[0].visible]


@torch.inference_mode()
def run(model, f, a, v, stop, patch=None):
    """patch = (level, positions, donor_states_by_level) replaces states at those positions."""
    tok = model.tokens(f, a, v, stop)
    h = model.token_in(tok) + model.pos[:, :tok.shape[1]]
    states = []
    for i, blk in enumerate(model.blocks):
        h = blk(h)
        if patch is not None and patch[0] == i:
            h = h.clone()
            h[:, patch[1]] = patch[2][i][:, patch[1]]
        states.append(h)
    out = model.norm(h)[:, -1]
    return {k: head(out).softmax(-1) for k, head in model.heads.items()}, states


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoints", nargs="+", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--dev-layouts", type=int, default=48)
    a = p.parse_args()
    torch.set_num_threads(1)
    _, dev_lib = libraries()
    layouts = layout_range(7_100_000, a.dev_layouts, dev_lib)
    results, rows = {}, []
    for ck in a.checkpoints:
        model = load(ck)
        name = ck.parent.name
        for li, layout in enumerate(layouts):
            same = [L for L in layouts if L.seed != layout.seed and
                    (L.pre_wait, L.settle, L.dark) == (layout.pre_wait, layout.settle, layout.dark)]
            other = same[0] if same else None
            eps = {c: build(layout, c, "send_left") for c in CASES}
            f_all, a_all, v = stacked([eps[c] for c in CASES])
            stop = layout.reveal
            base, base_states = run(model, f_all, a_all, v, stop)
            index = {c: i for i, c in enumerate(CASES)}
            for factor in ("fault", "recorder", "both", "lamp", "sham"):
                if factor == "sham":
                    if other is None:
                        continue                      # shams need another layout with the same schedule
                    donors = [build(other, c, "send_left") for c in CASES]
                    positions = sorted({t for t in range(stop + 1)
                                        if np.any(eps[CASES[0]].inputs[t] != eps[Case(1, 0, 0, 0)].inputs[t])})
                else:
                    donors = [eps[DONORS[factor](c)] for c in CASES]
                    diff = np.any(np.stack([d.inputs[:stop + 1] for d in donors]) !=
                                  np.stack([eps[c].inputs[:stop + 1] for c in CASES]), axis=(2, 3, 4))
                    positions = sorted(set(np.nonzero(diff.any(0))[0].tolist()))
                fd, ad, _ = stacked(donors)
                donor_out, donor_states = run(model, fd, ad, v, stop)
                # Input level: splice donor frames at the positions.
                fi = f_all.clone()
                fi[:, positions] = fd[:, positions]
                outs = {"input": run(model, fi, a_all, v, stop)[0]}
                for lvl in (0, 1):
                    outs[f"stored_l{lvl}"] = run(model, f_all, a_all, v, stop, (lvl, positions, donor_states))[0]
                span = list(range(positions[0], stop))
                outs["span_l0"] = run(model, f_all, a_all, v, stop, (0, span, donor_states))[0]
                outs["final_l0"] = run(model, f_all, a_all, v, stop, (0, [stop], donor_states))[0]
                for i, c in enumerate(CASES):
                    d = donors[i].case
                    expect_flip = {"fault": 1, "recorder": 1, "both": 0, "lamp": 0, "sham": 0}[factor]
                    b_bay = int(base["safe_bay"][i].argmax())
                    row = dict(model=name, layout=layout.seed, case=f"f{c.fault_bay}l{c.left_at_fault}s{c.swap}m{c.lamp}",
                               factor=factor, positions=" ".join(map(str, positions)), recipient_safe=c.safe_bay,
                               donor_safe=d.safe_bay, expected_flip=expect_flip, base_bay=b_bay,
                               natural_donor_bay=int(donor_out["safe_bay"][i].argmax()),
                               base_lamp=int(base["lamp"][i].argmax()))
                    for lvl, o in outs.items():
                        bay = int(o["safe_bay"][i].argmax())
                        row[f"{lvl}_bay"] = bay
                        row[f"{lvl}_flip"] = int(bay != b_bay)
                        row[f"{lvl}_p_right"] = round(float(o["safe_bay"][i][1]), 4)
                        row[f"{lvl}_lamp_flip"] = int(int(o["lamp"][i].argmax()) != row["base_lamp"])
                    rows.append(row)
        summ = {}
        for factor in ("fault", "recorder", "both", "lamp", "sham"):
            rs = [r for r in rows if r["model"] == name and r["factor"] == factor]
            if not rs:
                continue
            summ[factor] = dict(n=len(rs), positions=sorted({r["positions"] for r in rs}),
                                base_correct=float(np.mean([r["base_bay"] == r["recipient_safe"] for r in rs])),
                                natural_donor_correct=float(np.mean([r["natural_donor_bay"] == r["donor_safe"] for r in rs])),
                                **{f"{lvl}_flip": float(np.mean([r[f"{lvl}_flip"] for r in rs])) for lvl in LEVELS},
                                **{f"{lvl}_lamp_flip": float(np.mean([r[f"{lvl}_lamp_flip"] for r in rs])) for lvl in LEVELS},
                                input_equals_natural=float(np.mean([r["input_bay"] == r["natural_donor_bay"] for r in rs])) if factor != "sham" else None)
        results[name] = summ
        print(name, json.dumps(summ), flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "interventions_summary.json").write_text(json.dumps(results, indent=1))
    import csv
    with open(a.out / "intervention_rows.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
