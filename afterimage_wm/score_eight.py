"""Recompute the eight-layout experiment from cached labels and forecasts."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .build_gate_b16 import ROOT, digest, write_json
from .build_gate_b15 import TRIPLETS
from .score_gate_b15 import gather, bootstrap
from .score_gate_b16 import truth, summarize, localization, binary, effect


MODES = ("imagined", "observed")


def exact_inputs(ids):
    meta = json.loads((ROOT/"train/manifest.json").read_text())
    labels, aims = [], []
    for i in ids:
        for key in ("truth", "frames"):
            path = ROOT/f"train/{key}_{i:03d}.npz"
            assert digest(path) == meta["sha256"][path.name]
            with np.load(path) as f:
                if key == "truth":
                    labels.append(f["labels"][..., :2])
                else:
                    aims.append((f["menu"][:, 0, 1]-f["home"][1])*1000)
    return np.stack(labels).astype(bool), np.stack(aims)


def choose_exact(p, aims):
    # Training commands have random storage order. Break ties nearest center,
    # then by lower lateral coordinate, consistent with the full-grid planner.
    order = np.lexsort((aims, abs(aims)), axis=-1)[:, None]
    ranks = np.take_along_axis(p, order, axis=2)
    return gather(np.broadcast_to(order, ranks.shape), ranks.argmax(-1))


def exact_metrics(labels, aims, pred):
    if pred.shape[:3] != labels.shape[:3] or not np.isfinite(pred).all():
        raise ValueError("Unexpected predictions")
    hit, exited = labels[..., 0], labels[..., 1]
    p, c = pred[..., 0], pred[..., 1]
    idx = choose_exact(p, aims)
    solved = gather(exited, idx)
    available = exited.any(-1)
    flipped = exited[:, :2] != exited[:, 2:]
    disjoint = available[:, :2] & available[:, 2:] & ~(exited[:, :2] & exited[:, 2:]).any(-1)
    both = solved[:, :2] & solved[:, 2:]
    replay = gather(exited, idx[:, [2, 3, 0, 1]])
    left, right = [0, 1], [2, 3]
    report = dict(success=float(solved.mean()), solved=int(solved.sum()),
                  solvable=int(available.sum()), solved_fraction=float(solved[available].mean()),
                  exit=binary(p, exited), contact=binary(c, hit),
                  max_exit=float(p.max()), min_exit=float(p.min()),
                  exit_correct=int(((p >= .5)==exited).sum()), contact_correct=int(((c >= .5)==hit).sum()),
                  contact_geometry=effect(c, hit, left, right),
                  exit_geometry=effect(p, exited, left, right),
                  exit_push=effect(p, exited, [0, 2], [1, 3]),
                  both_exit_labels=int((((p >= .5)==exited)[:, :2] &
                                         ((p >= .5)==exited)[:, 2:] & flipped).sum()),
                  disjoint=int(disjoint.sum()), both_solved=int((disjoint & both).sum()),
                  changed=int((idx[:, :2]!=idx[:, 2:]).sum()),
                  replay=float(replay.mean()), tied=int(((p==p.max(-1, keepdims=True)).sum(-1)>1).sum()),
                  picks=idx.tolist())
    if pred.shape[-1] == 6:
        report["probe_success"] = float(gather(exited, choose_exact(pred[..., 4], aims)).mean())
    return report


def curve(out, log, labels, aims):
    scores = {}
    for rec in log["history"]:
        if "exact" not in rec:
            continue
        path = out/f"epoch_{rec['epoch']:02d}.npz"
        assert digest(path) == rec["predictions"]
        with np.load(path) as f:
            assert f["counts"].min() > 0 and int(f["counts"].sum()*2) == rec["updates"]//29*304
            row = {}
            for mode in MODES:
                info = exact_metrics(labels, aims, f[mode])
                for key in ("contact", "exit"):
                    np.testing.assert_allclose(info[key]["balanced"], rec["exact"][mode][key])
                row[mode] = info
        scores[str(rec["updates"])] = row
    return scores


def compare(out):
    log = json.loads((out/"train.json").read_text())
    base = out/"eval"
    meta = json.loads((base/"forecasts.json").read_text())
    ids = meta["ids"]
    assert ids == log["ids"] and len(set(ids)) == 8
    labels, aims = exact_inputs(ids)
    y = labels[..., 1]
    center = choose_exact(np.zeros_like(y, dtype=float), aims)
    exact = dict(contacts=int(labels[..., 0].sum()), exits=int(y.sum()),
                 cases=int(y.size), center=float(gather(y, center).mean()),
                 command_ceiling=float((y[:, :2].astype(int)+y[:, 2:]).max(-1).mean()/2),
                 oracle=float(y.any(-1).mean()), methods={})
    report = dict(ids=ids, exact=exact, curve=curve(out, log, labels, aims))
    arrays = {}
    for tag in ("pilot", "step580", "step1160"):
        if tag == "step1160" and log["history"][-1]["epoch"] == 20:
            continue
        path = base/f"{tag}.npz"
        assert digest(path) == meta["files"][path.name]
        with np.load(path) as f:
            arrays[tag] = dict(f)
            for mode in (*MODES, "real"):
                exact["methods"][tag+"_"+mode] = exact_metrics(labels, aims, f[mode])
    for split in ("train", "val"):
        rows, controls, limited = truth(split, meta["datasets"][split])
        families = json.loads((ROOT/split/"manifest.json").read_text())["families"]
        hidden = np.array([f["hidden_xy"] for f in families])[..., 1]*1000
        rgb = controls["rgb_geometry"]
        if split == "train":
            rows, limited, hidden, rgb = rows[ids], limited[ids], hidden[ids], rgb[ids]
        u = rows[..., 1][..., TRIPLETS].mean(-1)
        common = ((u[:, :2]+u[:, 2:])/2).max(-1)
        info = dict(oracle=float(u.max(-1).mean()), command_ceiling=float(common.mean()),
                    rgb=float(gather(u, rgb).mean()), center=float(u[..., 12].mean()),
                    true_shift_mm=float(abs(hidden[:, 2:]-hidden[:, :2]).mean()),
                    true_contact=localization(rows[..., 0], hidden), methods={})
        for mode in MODES:
            for tag, values in arrays.items():
                p = values[split+"_"+mode]
                scores, success = summarize(rows, limited, p, {})
                scores["localization"] = localization(p[..., 1], hidden)
                if tag == "pilot":
                    prior = success
                else:
                    scores["delta_vs_pilot"] = float((success-prior).mean())
                    scores["delta_ci95"] = bootstrap(success-prior)
                info["methods"][tag+"_"+mode] = scores
                print(split, tag, mode, "success", round(scores["success"], 4),
                      "shift (mm)", round(scores["localization"]["mean_abs_shift_mm"], 2))
        report[split] = info
    write_json(base/"metrics.json", report)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("runs/gate-b16-eight"))
    compare(p.parse_args().out)
