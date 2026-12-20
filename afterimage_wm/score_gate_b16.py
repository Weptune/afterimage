"""Score precomputed forecasts, using layouts as the unit of uncertainty."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .build_gate_b15 import DEFAULT_ROOT, GRID_MM, TRIPLETS, digest, write_json
from .build_gate_b16 import ROOT
from .score_gate_b15 import AIM, PAIRS, baselines, bootstrap, choose, gather


def truth(split, sha):
    if split == "b15":
        manifest = DEFAULT_ROOT/"dataset.json"
        meta = json.loads(manifest.read_text())
        path = DEFAULT_ROOT/"truth.npz"
        assert digest(path) == meta["files"][path.name]
        controls = baselines(DEFAULT_ROOT, len(meta["families"]))
        rows = np.load(path)["rows"]
    else:
        base = ROOT/split
        manifest = base/"manifest.json"
        meta = json.loads(manifest.read_text())
        replay = json.loads((base/"replay.json").read_text())
        path = base/"planning_check.npz"
        assert replay["dataset"] == sha and digest(path) == replay["planning_sha256"]
        rows = np.load(path)["truth"]
        controls = {}
        for key, item in json.loads((ROOT/"controls.json").read_text())[split].items():
            controls[key] = np.searchsorted(AIM, item["aim_mm"])
            np.testing.assert_array_equal(AIM[controls[key]], item["aim_mm"])
    assert digest(manifest) == sha
    limited = np.array([f.get("limited", False) for f in meta["families"]])
    return rows, controls, limited


def binary(p, y):
    pred = p >= .5
    tp, tn = float(pred[y].mean()), float((~pred[~y]).mean())
    return dict(balanced=(tp+tn)/2, recall=tp, specificity=tn,
                predicted_fraction=float(pred.mean()), actual_fraction=float(y.mean()),
                brier=float(((p-y)**2).mean()))


def localization(p, hidden):
    """Implied location from the centroid of contact scores. No fitting.

    This is a behavioral proxy. Finite reach and truncated menus can shift
    even the centroid of the simulator's own contact band away from the puck.
    """
    mass = p.sum(-1)
    estimated = np.divide(p @ GRID_MM, mass, out=np.zeros_like(hidden, dtype=float), where=mass>0)
    delta = estimated[:, 2:] - estimated[:, :2]
    actual = hidden[:, 2:] - hidden[:, :2]
    return dict(mae_mm=float(abs(estimated-hidden).mean()), zero_mass=int((mass==0).sum()),
                mean_abs_shift_mm=float(abs(delta).mean()), shift_mae_mm=float(abs(delta-actual).mean()),
                signed_fraction=float((delta*np.sign(actual)).mean()/abs(actual).mean()),
                centers_mm=estimated.tolist())


def terminal_scores(folder):
    base = ROOT/"val"
    meta = json.loads((base/"manifest.json").read_text())
    labels = []
    for i in range(len(meta["families"])):
        file = base/f"truth_{i:03d}.npz"
        assert digest(file) == meta["sha256"][file.name]
        with np.load(file) as f:
            labels.append(f["labels"][..., :2])
    hit, exit_y = np.stack(labels).astype(bool).transpose(3, 0, 1, 2)
    result = dict(available=float(exit_y.any(-1).mean()))
    for tag in ("old", "pilot"):
        with np.load(folder/f"val_{tag}.npz") as f:
            for mode in ("imagined", "observed", "real"):
                p = f["terminal_"+mode]
                assert p.shape == (*exit_y.shape, 2) and np.isfinite(p).all()
                pick = p[..., 0].argmax(-1)
                result[tag+"_"+mode] = dict(success=float(gather(exit_y, pick).mean()),
                    contact=binary(p[..., 1], hit), exit=binary(p[..., 0], exit_y))
    return result


def effect(p, y, left, right):
    # Compare the SAME action in two different worlds. Positive signed gaps
    # mean that the model favors the world where that action really succeeds.
    d = p[:, left] - p[:, right]
    dy = y[:, left].astype(int) - y[:, right].astype(int)
    signed = (d*dy)[dy != 0]
    return dict(changes=int(len(signed)), abs_shift=float(abs(d).mean()),
                signed_gap=float(signed.mean()),
                ordering=float(((signed>0)+.5*(signed==0)).mean()))


def summarize(rows, limited, pred, interventions):
    if pred.shape != (*rows.shape[:-1], 6) or not np.isfinite(pred).all():
        raise ValueError("Invalid predictions")
    contact, exit_y = rows[..., 0].astype(bool), rows[..., 1].astype(bool)
    u = exit_y[..., TRIPLETS].mean(-1)
    best = u.max(-1)
    exit_p, contact_p = pred[..., 0], pred[..., 1]
    robust = exit_p[..., TRIPLETS].mean(-1)
    idx = choose(robust)
    result = gather(u, idx)
    probe = gather(u, choose(pred[..., TRIPLETS, 4].mean(-1)))
    glancing = contact & ~exit_y
    report = dict(success=float(result.mean()), ci95=bootstrap(result),
                  normal=float(result[~limited].mean()),
                  short=float(result[limited].mean()) if limited.any() else None,
                  regret=float((best-result).mean()), aim_mm=AIM[idx].tolist(),
                  probe_success=float(probe.mean()),
                  exit=binary(exit_p, exit_y), contact=binary(contact_p, contact),
                  glancing_correct=float(((contact_p>=.5) & (exit_p<.5))[glancing].mean()),
                  xy_mae_mm=float(1000*abs(pred[..., 2:4]-rows[..., 2:4])[exit_y].mean()),
                  unique_aims=int(len(np.unique(idx))),
                  tied_maxima=int(((robust==robust.max(-1, keepdims=True)).sum(-1)>1).sum()))
    for axis, pairs in PAIRS.items():
        left, right = [list(i) for i in zip(*pairs)]
        perm = np.empty(4, int)
        perm[left], perm[right] = right, left
        replay = gather(u, idx[:, perm])
        gap = result - replay
        opt = (u == best[..., None])
        disjoint = ((best[:, left]>0) & (best[:, right]>0) &
                    ~(opt[:, left] & opt[:, right]).any(-1))
        solved = result == best
        a = dict(exit=effect(exit_p, exit_y, left, right),
                 contact=effect(contact_p, contact, left, right),
                 changed=int((idx[:, left]!=idx[:, right]).sum()),
                 disjoint=int(disjoint.sum()),
                 both_optimal=int((disjoint & solved[:, left] & solved[:, right]).sum()),
                 replay=float(replay.mean()), advantage=float(gap.mean()), ci95=bootstrap(gap))
        if axis in interventions:
            s = interventions[axis][..., 0]
            pick = choose(s[..., TRIPLETS].mean(-1))
            a["slot_swap"] = dict(abs_shift=float(abs(s-exit_p).mean()),
                                  changed=int((idx!=pick).sum()), success=float(gather(u, pick).mean()))
        report[axis] = a
    return report, result


def score(folder):
    meta = json.loads((folder/"forecasts.json").read_text())
    report = {}
    for split in ("val", "b15", "train"):
        rows, controls, limited = truth(split, meta["datasets"][split])
        manifest = DEFAULT_ROOT/"dataset.json" if split=="b15" else ROOT/split/"manifest.json"
        families = json.loads(manifest.read_text())["families"]
        hidden = np.array([f["hidden_xy"] for f in families])[..., 1]*1000
        assert rows.shape == (len(limited), 4, len(GRID_MM), 4)
        u = rows[..., 1][..., TRIPLETS].mean(-1)
        common = ((u[:, :2] + u[:, 2:])/2).max(-1)
        rgb = gather(u, controls["rgb_geometry"])
        summary = dict(layouts=len(rows), oracle=float(u.max(-1).mean()),
                       command_ceiling=float(common.mean()), center=float(u[..., len(AIM)//2].mean()),
                       hidden_y_mm=hidden.tolist(), center_mae_mm=float(abs(hidden).mean()),
                       true_shift_mm=float(abs(hidden[:, 2:]-hidden[:, :2]).mean()),
                       true_contact=localization(rows[..., 0], hidden),
                       rgb=float(rgb.mean()), methods={}, comparisons={})
        for mode in ("imagined", "observed"):
            results = {}
            for tag in (("pilot",) if split=="train" else ("old", "pilot")):
                path = folder/f"{split}_{tag}.npz"
                if digest(path) != meta["files"][path.name]:
                    raise ValueError(path)
                with np.load(path) as f:
                    iv = {axis:f[f"{mode}_{axis}"] for axis in PAIRS} if split=="b15" else {}
                    info, selected = summarize(rows, limited, f[mode], iv)
                    info["localization"] = localization(f[mode][..., 1], hidden)
                results[tag] = selected
                summary["methods"][f"{tag}_{mode}"] = info
                print(split, tag, mode, "success", round(info["success"], 4),
                      "geometry advantage", round(info["geometry"]["advantage"], 4))
            diffs = dict(rgb=results["pilot"]-rgb,
                         command_ceiling=results["pilot"].reshape(len(rows), 2, 2).mean(1)-common)
            if "old" in results:
                diffs["old"] = results["pilot"]-results["old"]
            summary["comparisons"][mode] = {
                key: dict(delta=float(x.mean()), ci95=bootstrap(x)) for key, x in diffs.items()}
        report[split] = summary
    report["val"]["terminal_control"] = terminal_scores(folder)
    write_json(folder/"metrics.json", report)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=Path("runs/gate-b16-pilot/eval"))
    score(p.parse_args().folder)
