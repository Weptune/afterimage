"""Evaluation version 2: rescore frozen carousel checkpoints with every timing crossed.

Version 1 (the historical evaluation in carousel_train / carousel_structured / carousel_world_model)
built each development layout with `layout_range(allocate("carousel/dev", i), 1, ...)[0]`. Because
layout_range cycles its four timings by local index and each call starts at index 0, all 24 v1
layouts had (wait, dark) = (0, 1). Training pools did cover all four timings.

Version 2 keeps the same 24 layout seeds, appearances (the explicit-timing constructor draws the same
colours and wall for every timing), histories and final arrangements, and crosses each with
(0,1), (0,2), (1,1), (1,2). Every variant of a layout keeps the layout seed as its statistical
cluster. Episodes are rendered once and shared by every model.

    python -m scripts.carousel_timing_v2 --runs RUN_DIR ... --out runs/carousel/timing_v2
"""
from __future__ import annotations

import argparse
import gzip
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

from afterimage.carousel_doors import Layout, libraries
from afterimage.carousel_folds import displacement, held_out
from afterimage.carousel_pairs import audit, opposite_pairs
from afterimage.hypothesis_model import Equivariant, Structured, Unstructured
from afterimage.splits import allocate
from scripts.carousel_matched_eval import git_commit, load, run, sha256
from scripts.carousel_structured import event_steps

TIMINGS = ((0, 1), (0, 2), (1, 1), (1, 2))


def layouts_v2(n, identity):
    _, dev = libraries()
    return [Layout.from_seed(allocate("carousel/dev", i), dev, timing=t, identity=identity)
            for i in range(n) for t in TIMINGS]


def load_any(run_dir: Path):
    man = json.loads((run_dir / "manifest.json").read_text())
    cfg = man["config"]
    if (run_dir / "final.pt").exists():
        kind = cfg["model"]
        model = (Structured(cfg.get("memory", "joint"), cfg.get("transition", "rotation")) if kind == "structured" else
                 Equivariant() if kind == "equivariant" else Unstructured())
        snap = torch.load(run_dir / "final.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(snap["model"] if "model" in snap else snap)
        mems = ("joint", "commit", "marginal") if kind == "structured" else ("none",)
        return "events", model.eval(), kind, mems, sha256(run_dir / "final.pt")
    ck = Path(man["final_checkpoint"])
    model, heads = load(ck)
    return "sequence", model, "rgb", None, sha256(ck)


def base_row(layout, pair, which, ep, timing):
    c = ep.case
    return dict(branch=pair.branch_id(which) + f"-w{timing[0]}d{timing[1]}", pair=pair.id + f"-w{timing[0]}d{timing[1]}",
                family="opposite", which=which, layout=layout.seed, wait=timing[0], dark=timing[1],
                order=c.order, start=c.start, turn=c.turn, fault_bay=c.fault_bay, clue_bay=c.clue_bay, clue_id=c.clue[1],
                displacement=displacement(c.fault_bay, c.clue_bay), now="".join(map(str, c.now)),
                decisive=int(c.fault_bay != c.clue_bay), jammed=c.jammed, repair_bay=c.repair_bay,
                held_legacy=int(held_out("legacy", c.order, c.fault_bay, c.clue_bay)),
                **{f"held_fold{k}": int(held_out(k, c.order, c.fault_bay, c.clue_bay)) for k in range(3)})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", nargs="+", type=Path, required=True)
    p.add_argument("--layouts", type=int, default=24)
    p.add_argument("--identity", default="fixed")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    a.out.mkdir(parents=True, exist_ok=True)
    began = time.perf_counter()
    models = {str(r): load_any(r) for r in a.runs}
    rows = {k: [] for k in models}
    audits = []
    for layout in layouts_v2(a.layouts, a.identity):
        timing = (layout.wait, layout.dark)
        eps = []
        for pair in opposite_pairs(layout.seed):
            facts, (ea, eb) = audit(layout, pair)
            audits.append(dict(layout=layout.seed, wait=timing[0], dark=timing[1], **facts))
            assert ea.inputs.shape[0] <= 32, "episode longer than the sequence model's context"
            eps += [(pair, "a", ea), (pair, "b", eb)]
        steps = event_steps(*timing)
        ev = {k: torch.from_numpy(np.stack([e.inputs[v] for _, _, e in eps])) for k, v in steps.items()}
        for name, (mode, model, kind, mems, _) in models.items():
            if mode == "events":
                outs = []
                for mem in mems:
                    with torch.inference_mode():
                        o = model(ev, mem)
                    pr = o["repair_bay"].exp().double()
                    outs.append((f"{kind}:{mem}", (pr / pr.sum(1, keepdim=True)).numpy()))
            else:
                pr, _ = run(model, [e for _, _, e in eps], layout.reveal)
                outs = [("rgb", pr)]
            for label, pr in outs:
                for i, (pair, which, ep) in enumerate(eps):
                    r = base_row(layout, pair, which, ep, timing)
                    r.update(checkpoint=label, p_repair=json.dumps(pr[i].tolist()), repair_choice=int(pr[i].argmax()))
                    r["repair_correct"] = int(r["repair_choice"] == r["repair_bay"])
                    rows[name].append(r)
    for name, rr in rows.items():
        d = a.out / Path(name).parent.name / Path(name).name
        d.mkdir(parents=True, exist_ok=True)
        with gzip.open(d / "rows.csv.gz", "wt", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rr[0]))
            w.writeheader()
            w.writerows(rr)
        (d / "manifest.json").write_text(json.dumps(dict(
            evaluation="v2 crossed timing", source_run=name, checkpoint_sha256=models[name][4], code_commit=git_commit(),
            layouts=[allocate("carousel/dev", i) for i in range(a.layouts)], timings=TIMINGS), indent=1))
    with gzip.open(a.out / f"audit-{int(time.time())}.csv.gz", "wt", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(audits[0]))
        w.writeheader()
        w.writerows(audits)
    print(f"{len(models)} runs, {time.perf_counter() - began:.0f} s")


if __name__ == "__main__":
    main()
