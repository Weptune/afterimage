"""Natural false-dream cohort analysis and multi-frame correction latency (development only).

Evaluates unedited episodes across 200 fresh independent worlds (``dev18_natural_latency``:
``1950000..1950199``) on any five-seed model family:
  observe(4) -> blind(12) -> direct recontact frame 1 -> +3 additional real frames
  (k_real in {0, 1, 2, 3, 4}, either stationary Action.WAIT or moving along identical actions).

Addresses two explicit paper limitations:
  1. Natural false-dream frequency under a prespecified calibrated precontact threshold,
     stratified by ground-truth wall label ``y in {0, 1}`` so prevalence confounds do not
     distort comparisons between natural false vs natural correct dreams.
  2. Multi-frame correction latency: error rate, Brier error, native RGB center-cone MSE,
     and frames-to-correct (1..4, or >4) as consecutive real frames arrive.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
from statistics import mean
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from afterimage import contamination as c
from afterimage import matched_history as mh
from afterimage.environment import Action, build_map, fingerprint
from afterimage.training import checkpoint
from scripts.study_lock import digest

SEEDS = (1729, 1730, 1731, 1732, 1733)
K_FRAMES = (0, 1, 2, 3, 4)


def fit_latency_probe(model, probe_seeds, *, blind: int, shape: tuple[int, int]):
    """Fit one fixed latent-only probe across blind-end and 1..4 post-recontact frames."""
    xs, ys = [], []
    h_dim = model.hidden
    for s in probe_seeds:
        ag, ev, _, _, st = mh._run_prefix(model, s, s * 7, blind=blind, shape=shape)
        xs.append(ag.features()[h_dim:]); ys.append(ev.wall_ahead())
        w = copy.deepcopy(ev.world)
        for k in range(1, 5):
            if k > 1:
                ag.imagine(Action.WAIT)
            ag.see(c.Observation(w.observe(), st + k))
            if k in (1, 2, 4):
                xs.append(ag.features()[h_dim:]); ys.append(c.wall_ahead(w))
    return c.fit_probe(xs, ys, l2=0.01)


def run_seed(ckpt_path: Path, *, dev_base: int = 1_950_000, n_worlds: int = 200,
             n_probe: int = 150, blind: int = 12, conf_margin: float = 0.15) -> dict:
    torch.set_num_threads(1)
    model, snap = checkpoint(ckpt_path, "cpu")
    shape = tuple(snap["config"]["model"]["shape"])
    h_dim = model.hidden

    probe_seeds = list(range(c.SPLITS["probe_train"], c.SPLITS["probe_train"] + n_probe))
    eval_seeds = list(range(dev_base, dev_base + n_worlds))
    fp_p = {fingerprint(build_map(s)[0]) for s in probe_seeds}
    fp_e = {fingerprint(build_map(s)[0]) for s in eval_seeds}
    if len(fp_e) != n_worlds or (fp_p & fp_e):
        raise RuntimeError("Map fingerprint overlap in natural-error latency assay")

    t0 = time.time()
    probe = fit_latency_probe(model, probe_seeds, blind=blind, shape=shape)

    rows = []
    for s in eval_seeds:
        ag, ev, _, _, st = mh._run_prefix(model, s, s, blind=blind, shape=shape)
        y = int(ev.wall_ahead())
        frame = ev.world.observe()

        # Also run a clean reset control (no dream history) at k=1..4 to compare natural false dream vs no-dream
        reset_ag = c.Agent(model)

        traj = {}
        reset_traj = {}
        # k = 0 (blind end, before recontact)
        p0 = float(probe(ag.features()[h_dim:]))
        traj["0"] = {"p": p0, "wrong": int((p0 > 0.5) != bool(y)), "brier": (p0 - y) ** 2,
                     **mh._native_forecast_errors(ag, frame)}
        for k in range(1, 5):
            if k > 1:
                ag.imagine(Action.WAIT)
                reset_ag.imagine(Action.WAIT)
            obs = c.Observation(frame, st + k)
            ag.see(obs)
            reset_ag.see(obs)
            pk = float(probe(ag.features()[h_dim:]))
            pr = float(probe(reset_ag.features()[h_dim:]))
            traj[str(k)] = {"p": pk, "wrong": int((pk > 0.5) != bool(y)), "brier": (pk - y) ** 2,
                            **mh._native_forecast_errors(ag, frame)}
            reset_traj[str(k)] = {"p": pr, "wrong": int((pr > 0.5) != bool(y)), "brier": (pr - y) ** 2}

        is_false = bool(traj["0"]["wrong"])
        is_conf_false = is_false and abs(p0 - 0.5) >= conf_margin
        # Correction latency among natural false dreams: first k in 1..4 where wrong==0 (None if never corrected by 4)
        latency = next((k for k in (1, 2, 3, 4) if traj[str(k)]["wrong"] == 0), None)
        rows.append({
            "seed": int(s), "truth": y, "p_pre": p0,
            "natural_false": int(is_false), "confident_false": int(is_conf_false),
            "correction_latency": latency, "traj": traj, "reset_traj": reset_traj,
        })

    def summarize_subset(sub):
        if not sub:
            return {"n": 0}
        out = {"n": len(sub)}
        for k in ("0", "1", "2", "3", "4"):
            out[f"k{k}_wrong_rate"] = float(np.mean([r["traj"][k]["wrong"] for r in sub]))
            out[f"k{k}_brier"] = float(np.mean([r["traj"][k]["brier"] for r in sub]))
            out[f"k{k}_decode_mse_center"] = float(np.mean([r["traj"][k]["decode_mse_center"] for r in sub]))
            if k != "0":
                diff = np.array([r["traj"][k]["brier"] - r["reset_traj"][k]["brier"] for r in sub])
                out[f"k{k}_brier_minus_reset"] = mh._boot_ci(diff, boots=5000, seed=1729 + int(k))
        return out

    false_rows = [r for r in rows if r["natural_false"] == 1]
    correct_rows = [r for r in rows if r["natural_false"] == 0]
    conf_false_rows = [r for r in rows if r["confident_false"] == 1]

    # Prevalence-stratified comparison: compute (false - correct) within y=0 and y=1 separately
    strata = {}
    for y_val in (0, 1):
        f_y = [r for r in false_rows if r["truth"] == y_val]
        c_y = [r for r in correct_rows if r["truth"] == y_val]
        strata[f"y={y_val}"] = {
            "n_false": len(f_y), "n_correct": len(c_y),
            "false_k1_brier": float(np.mean([r["traj"]["1"]["brier"] for r in f_y])) if f_y else None,
            "correct_k1_brier": float(np.mean([r["traj"]["1"]["brier"] for r in c_y])) if c_y else None,
            "false_k1_minus_reset": float(np.mean([r["traj"]["1"]["brier"] - r["reset_traj"]["1"]["brier"] for r in f_y])) if f_y else None,
            "correct_k1_minus_reset": float(np.mean([r["traj"]["1"]["brier"] - r["reset_traj"]["1"]["brier"] for r in c_y])) if c_y else None,
        }

    lat_hist = {
        str(k): sum(r["correction_latency"] == k for r in false_rows) for k in (1, 2, 3, 4)
    }
    lat_hist["uncorrected_by_4"] = sum(r["correction_latency"] is None for r in false_rows)

    summary = {
        "n_worlds": n_worlds,
        "pre_auc": c.auc([r["p_pre"] for r in rows], [r["truth"] for r in rows]),
        "natural_false_rate": float(len(false_rows) / n_worlds),
        "confident_false_rate": float(len(conf_false_rows) / n_worlds),
        "latency_histogram_among_false": lat_hist,
        "all": summarize_subset(rows),
        "natural_false": summarize_subset(false_rows),
        "natural_correct": summarize_subset(correct_rows),
        "confident_false": summarize_subset(conf_false_rows),
        "by_truth_stratum": strata,
    }
    return {
        "checkpoint": str(ckpt_path),
        "checkpoint_sha256": digest(ckpt_path.read_bytes()),
        "dev_base": dev_base,
        "n_worlds": n_worlds,
        "seconds": time.time() - t0,
        "summary": summary,
        "rows": rows,
    }


def aggregate(runs_dir: Path, out_path: Path) -> dict:
    per_seed = {
        str(s): json.loads((runs_dir / f"s{s}" / "summary.json").read_text(encoding="utf-8"))
        for s in SEEDS
    }
    overall = {
        "mean_pre_auc": mean(per_seed[str(s)]["summary"]["pre_auc"] for s in SEEDS),
        "mean_natural_false_rate": mean(per_seed[str(s)]["summary"]["natural_false_rate"] for s in SEEDS),
        "mean_confident_false_rate": mean(per_seed[str(s)]["summary"]["confident_false_rate"] for s in SEEDS),
        "by_k_natural_false": {},
        "by_k_all": {},
    }
    for k in ("0", "1", "2", "3", "4"):
        for grp, dest in (("natural_false", "by_k_natural_false"), ("all", "by_k_all")):
            entry = {
                "wrong_rate": mean(per_seed[str(s)]["summary"][grp][f"k{k}_wrong_rate"] for s in SEEDS),
                "brier": mean(per_seed[str(s)]["summary"][grp][f"k{k}_brier"] for s in SEEDS),
                "decode_mse_center": mean(per_seed[str(s)]["summary"][grp][f"k{k}_decode_mse_center"] for s in SEEDS),
            }
            if k != "0":
                vals = [per_seed[str(s)]["summary"][grp][f"k{k}_brier_minus_reset"] for s in SEEDS]
                entry["brier_minus_reset_mean"] = mean(v["mean"] for v in vals)
                entry["brier_minus_reset_pos_ci_seeds"] = sum(v["ci95"][0] > 0 for v in vals)
            overall[dest][k] = entry

    rep = {"scope": "development", "runs_dir": str(runs_dir), "overall": overall,
           "per_seed": {str(s): per_seed[str(s)]["summary"] for s in SEEDS}}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    return rep


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt-template", default="runs/replication-20261208/s{seed}/sequence/step-003000.pt")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--out-runs", type=Path, required=True)
    ap.add_argument("--out-summary", type=Path, default=None)
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--dev-base", type=int, default=1_950_000)
    ap.add_argument("--worlds", type=int, default=200)
    a = ap.parse_args()

    if any(a.dev_base < start + 400 and a.dev_base + a.worlds > start for start in (2_000_000, 3_000_000)):
        ap.error("Reserved final cohorts are closed")

    if a.seed is not None:
        ckpt = Path(a.ckpt_template.format(seed=a.seed))
        res = run_seed(ckpt, dev_base=a.dev_base, n_worlds=a.worlds)
        sdir = a.out_runs / f"s{a.seed}"
        sdir.mkdir(parents=True, exist_ok=False)
        rows_bytes = json.dumps(res.pop("rows")).encode("utf-8")
        (sdir / "rows.json").write_bytes(rows_bytes)
        res["rows_sha256"] = hashlib.sha256(rows_bytes).hexdigest()
        (sdir / "summary.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        print(f"seed {a.seed} done in {res['seconds']:.1f}s | pre_auc={res['summary']['pre_auc']:.3f} | false_rate={res['summary']['natural_false_rate']:.3f} | k1_wrong_among_false={res['summary']['natural_false']['k1_wrong_rate']:.3f}")
    if a.aggregate:
        assert a.out_summary is not None
        rep = aggregate(a.out_runs, a.out_summary)
        print(json.dumps(rep["overall"], indent=2))


if __name__ == "__main__":
    main()
