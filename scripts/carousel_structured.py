"""Train the hypothesis-keeping carousel model, or its unstructured comparator, on the shared pool.

Both receive the same five event frames per episode (reference board, carousel view, flash,
photograph, reveal), the same crop boxes and the same learned perception module, and are trained
on the repair decision only (cross-entropy), batch 16, Adam 1e-3, same batch order. See
afterimage/hypothesis_model.py for what is supplied, learned and hard-coded.

    python -m scripts.carousel_structured --pool runs/carousel/pools/fixed-s0 --fold 0 \\
        --model structured --init-seed 1 --updates 3000 --out DIR
"""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from afterimage.carousel_doors import Layout, arrangement, build, layout_range, libraries
from afterimage.carousel_folds import displacement, held_out
from afterimage.carousel_pairs import audit, opposite_pairs
from afterimage.hypothesis_model import Equivariant, Structured, Unstructured
from afterimage.splits import allocate
from scripts.carousel_matched_eval import git_commit, sha256, write_csv
from scripts.carousel_train import Pool


def event_steps(wait, dark):
    view = 5
    shutter = view + 2 + wait
    flash = shutter + 2
    photo = flash + 2 + dark + 4
    return dict(board=0, view=view, flash=flash, photo=photo, reveal=photo + 6)


class EventPool(Pool):
    def batch(self, rng, size):
        g = self.groups[int(rng.integers(4))]
        idx = np.sort(rng.choice(g["keep"], size, replace=False))
        meta = g["meta"]
        steps = event_steps(*meta["timing"])
        pos = {k: meta["visible_steps"].index(v) for k, v in steps.items()}
        frames = torch.from_numpy(np.asarray(g["frames"][idx]))
        ev = {k: frames[:, p] for k, p in pos.items()}
        y = {k: torch.from_numpy(v[idx]) for k, v in g["labels"].items()}
        eps = [g["episodes"][i] for i in idx]
        y["view_ids"] = torch.tensor([list(arrangement(e["start"], e["order"])) for e in eps])
        y["now_ids"] = torch.tensor([[int(c) for c in e["now"]] for e in eps])
        return ev, y


def episode_events(ep):
    s = event_steps(ep.layout.wait, ep.layout.dark)
    return {k: torch.from_numpy(ep.inputs[v][None]) for k, v in s.items()}


def evaluate(model, name, layouts, memories):
    rows = []
    for layout in layouts:
        for pair in opposite_pairs(layout.seed):
            _, (ea, eb) = audit(layout, pair)
            evs = [episode_events(e) for e in (ea, eb)]
            ev = {k: torch.cat([e[k] for e in evs]) for k in evs[0]}
            for mem in memories:
                with torch.inference_mode():
                    out = model(ev, mem)
                pr = out["repair_bay"].exp().double()
                pr = (pr / pr.sum(1, keepdim=True)).numpy()
                pj = None
                if "jammed" in out:
                    pj = out["jammed"].exp().double()
                    pj = (pj / pj.sum(1, keepdim=True)).numpy()
                for i, (which, ep) in enumerate((("a", ea), ("b", eb))):
                    c = ep.case
                    row = dict(checkpoint=f"{name}:{mem}", branch=pair.branch_id(which), pair=pair.id, family="opposite",
                               which=which, layout=layout.seed, order=c.order, start=c.start, turn=c.turn,
                               fault_bay=c.fault_bay, clue_bay=c.clue_bay, clue_id=c.clue[1],
                               displacement=displacement(c.fault_bay, c.clue_bay), now="".join(map(str, c.now)),
                               decisive=int(c.fault_bay != c.clue_bay), jammed=c.jammed, repair_bay=c.repair_bay,
                               held_legacy=int(held_out("legacy", c.order, c.fault_bay, c.clue_bay)),
                               **{f"held_fold{k}": int(held_out(k, c.order, c.fault_bay, c.clue_bay)) for k in range(3)},
                               p_repair=json.dumps(pr[i].tolist()), repair_choice=int(pr[i].argmax()))
                    row["repair_correct"] = int(row["repair_choice"] == c.repair_bay)
                    if pj is None:
                        row.update(p_jammed="", jammed_choice="", identity_correct="")
                    else:
                        row.update(p_jammed=json.dumps(pj[i].tolist()), jammed_choice=int(pj[i].argmax()),
                                   identity_correct=int(int(pj[i].argmax()) == c.jammed))
                    rows.append(row)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pool", type=Path, required=True)
    p.add_argument("--fold", required=True)
    p.add_argument("--model", choices=("structured", "unstructured", "equivariant"), required=True)
    p.add_argument("--memory", choices=("joint", "marginal", "commit"), default="joint",
                   help="memory used in training (structured only); evaluation reports all three")
    p.add_argument("--transition", choices=("rotation", "learned"), default="rotation",
                   help="structured only: hard-coded cyclic rotation, or a learned 6 x 6 transition")
    p.add_argument("--perception-labels", action="store_true",
                   help="also supervise perception directly (identities per bay, photo identity, flash and photo bays): privileged")
    p.add_argument("--init-seed", type=int, required=True)
    p.add_argument("--order-seed", type=int, default=0)
    p.add_argument("--updates", type=int, default=3000)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--dev-layouts", type=int, default=24)
    p.add_argument("--predictions-commit", default="")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    fold = None if a.fold == "none" else ("legacy" if a.fold == "legacy" else int(a.fold))
    a.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    pool = EventPool(a.pool, fold)
    torch.manual_seed(a.init_seed)
    model = (Structured(a.memory, a.transition) if a.model == "structured" else
             Equivariant() if a.model == "equivariant" else Unstructured())
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    rng = np.random.default_rng([a.order_seed, 2026])
    history, began = [], time.perf_counter()
    for step in range(1, a.updates + 1):
        ev, y = pool.batch(rng, a.batch)
        out = model(ev)
        loss = F.nll_loss(out["repair_bay"], y["repair_bay"])
        if a.perception_labels:
            pp = model.perception(ev)
            loss = loss + (F.cross_entropy(pp["view"].flatten(0, 1), y["view_ids"].flatten())
                           + F.cross_entropy(pp["now"].flatten(0, 1), y["now_ids"].flatten())
                           + F.cross_entropy(pp["photo"], y["photo_door"]) + F.cross_entropy(pp["flash"], y["flash_bay"])
                           + F.cross_entropy(pp["mark"], y["photo_bay"]))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        history.append(dict(step=step, loss=float(loss), acc=float((out["repair_bay"].argmax(1) == y["repair_bay"]).float().mean())))
        if step % 100 == 0:
            print(step, f"acc={np.mean([h['acc'] for h in history[-100:]]):.3f}", flush=True)
    wall = time.perf_counter() - began
    torch.save(dict(model=model.state_dict(), config=vars(a) | dict(out=str(a.out), pool=str(a.pool))), a.out / "final.pt")
    model.eval()
    _, dev = libraries()
    identity = pool.groups[0]["identity"]
    layouts = [layout_range(allocate("carousel/dev", i), 1, dev, identity)[0] for i in range(a.dev_layouts)]
    memories = ("joint", "marginal", "commit") if a.model == "structured" else ("none",)
    rows = evaluate(model, a.model, layouts, memories)
    write_csv(rows, a.out / "rows.csv")
    from scripts.carousel_score import score
    summary = score(a.out / "rows.csv")
    (a.out / "summary.json").write_text(json.dumps(summary, indent=1))
    manifest = dict(code_commit=git_commit(), predictions_commit=a.predictions_commit,
                    config=vars(a) | dict(out=str(a.out), pool=str(a.pool)), wall_seconds=wall,
                    parameters=sum(x.numel() for x in model.parameters()), checkpoint_sha256=sha256(a.out / "final.pt"),
                    rows_sha256=sha256(a.out / "rows.csv"),
                    supplied="event timing; fixed crop boxes from renderer geometry" + ("; perception labels (privileged)" if a.perception_labels else ""),
                    hard_coded=("hypothesis space, exact Bayesian combination" + (", cyclic rotation" if a.transition == "rotation" else "; transition learned"))
                    if a.model == "structured" else "none")
    (a.out / "manifest.json").write_text(json.dumps(manifest, indent=1, default=str))
    (a.out / "history.json").write_text(json.dumps(history))
    if getattr(model, "transition_logits", None) is not None:
        (a.out / "learned_transition.json").write_text(json.dumps(model.transition().detach().tolist()))
    key = f"fold{fold}_held" if isinstance(fold, int) else "all"
    print(json.dumps({ck: {k: r[k]["opposite_decisive_both_repair"] for k in ("all", key)} for ck, r in summary.items()}, indent=1))


if __name__ == "__main__":
    main()
