"""Persistence dose-response and detection-floor sweep in the matched-history assay (development only).

Sweeps planted latent persistence ``lambda in (0.0, 0.05, 0.10, 0.20, 0.35, 0.50, 0.70, 0.90)``
on 100 fresh shared worlds (``dev14_dose_response``: ``1910000..1910099``) across the five
replacement GRU checkpoints, reusing the shared observe + blind1 prefix once per world.
Computes signed latent shift, absolute wall-minus-sham shift, truth-aligned Brier error,
native 1-step RGB center-cone MSE, and the exact minimum detectable persistence floor ``lambda*``.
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
from afterimage.environment import build_map, fingerprint
from afterimage.training import checkpoint
from scripts.study_lock import digest

SEEDS = (1729, 1730, 1731, 1732, 1733)
LAMBDAS = (0.0, 0.05, 0.10, 0.20, 0.35, 0.50, 0.70, 0.90)


def run_seed(ckpt_path: Path, *, dev_base: int = 1_910_000, n_worlds: int = 100,
             n_probe: int = 150, n_calib: int = 100, blind: int = 12,
             lambdas=LAMBDAS, boots: int = 5_000) -> dict:
    torch.set_num_threads(1)
    model, snap = checkpoint(ckpt_path, "cpu")
    shape = tuple(snap["config"]["model"]["shape"])
    h_dim = model.hidden

    probe_seeds = list(range(c.SPLITS["probe_train"], c.SPLITS["probe_train"] + n_probe))
    calib_seeds = list(range(c.SPLITS["calib"], c.SPLITS["calib"] + n_calib))
    eval_seeds = list(range(dev_base, dev_base + n_worlds))
    fp_p = {fingerprint(build_map(s)[0]) for s in probe_seeds}
    fp_c = {fingerprint(build_map(s)[0]) for s in calib_seeds}
    fp_e = {fingerprint(build_map(s)[0]) for s in eval_seeds}
    if len(fp_e) != n_worlds or (fp_p & fp_c) or (fp_p & fp_e) or (fp_c & fp_e):
        raise RuntimeError("Map fingerprint overlap or duplicate in dose-response sweep")

    t0 = time.time()
    common_probe, latent_probe, probe_base = mh.fit_common_readouts(
        model, probe_seeds, blind=blind, shape=shape
    )
    direction = mh.fit_wall_direction(model, calib_seeds, blind=blind, shape=shape)

    rows_by_lam = {str(lam): [] for lam in lambdas}
    for s in eval_seeds:
        base_agent, ev, _, _, step0 = mh._run_prefix(model, s, s, blind=blind, shape=shape)
        truth = int(ev.wall_ahead())
        frame = ev.world.observe()
        obs = c.Observation(frame, step0 + 1)
        arm_states, arm_norms = mh.build_arm_states(base_agent.state, direction, world_seed=s, edit_scale=1.0)
        for lam in lambdas:
            post = {}
            traces = {}
            for arm in mh.ARMS:
                ag = copy.deepcopy(base_agent)
                ag.persistence = float(lam)
                ag.state = arm_states[arm]
                ag.see(obs)
                feat = ag.features()
                traces[arm] = mh._obs_trace(ag)
                post[arm] = {
                    "p_common": float(common_probe(feat)),
                    "p_latent": float(latent_probe(feat[h_dim:])),
                    **mh._native_forecast_errors(ag, frame),
                }
            if not all(traces[a] == traces["base"] for a in mh.ARMS):
                raise RuntimeError(f"Real observation hash mismatch at seed {s}, lam={lam}")
            rows_by_lam[str(lam)].append({
                "seed": int(s), "truth": truth, "same_real_inputs": True,
                "post": post, "arm_norms": arm_norms,
            })

    summary = {}
    for lam in lambdas:
        ls = str(lam)
        summary[ls] = mh._contrast_block(rows_by_lam[ls], boots=boots, seed=1729 + int(lam * 1000))
    return {
        "checkpoint": str(ckpt_path),
        "checkpoint_sha256": digest(ckpt_path.read_bytes()),
        "dev_base": dev_base,
        "n_worlds": n_worlds,
        "lambdas": list(lambdas),
        "probe_base_rate": probe_base,
        "seconds": time.time() - t0,
        "summary": summary,
        "rows_by_lambda": rows_by_lam,
    }


def aggregate_and_plot(per_seed: dict, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    overall = {}
    for lam in LAMBDAS:
        ls = str(lam)
        def agg(path_fn):
            vals = [path_fn(per_seed[str(s)]["summary"][ls]) for s in SEEDS]
            return {
                "across_seed_mean": mean(v["mean"] for v in vals),
                "per_seed_means": {str(s): v["mean"] for s, v in zip(SEEDS, vals)},
                "pos_ci_seeds": sum(v["ci95"][0] > 0 for v in vals),
                "neg_ci_seeds": sum(v["ci95"][1] < 0 for v in vals),
            }
        overall[ls] = {
            "signed_prob_shift_wall": agg(lambda b: b["latent"]["signed_prob_shift_wall"]),
            "signed_prob_shift_sham": agg(lambda b: b["latent"]["signed_prob_shift_sham"]),
            "abs_prob_shift_wall": agg(lambda b: b["latent"]["abs_prob_shift_wall"]),
            "abs_prob_shift_sham": agg(lambda b: b["latent"]["abs_prob_shift_sham"]),
            "abs_prob_wall_minus_sham": agg(lambda b: b["latent"]["abs_prob_wall_minus_sham"]),
            "brier_conflict_minus_agree": agg(lambda b: b["latent"]["brier_conflict_minus_agree"]),
            "native_mse_center_c_vs_a": agg(lambda b: b["native_forecast"]["native_mse_center"]["conflict_minus_agree"]),
        }

    # Detection floors: lowest lambda with 5/5 positive CIs (and >=4/5 positive CIs)
    def floor(key, min_seeds):
        for lam in LAMBDAS:
            if overall[str(lam)][key]["pos_ci_seeds"] >= min_seeds:
                return lam
        return None

    floors = {
        "signed_latent_5of5": floor("signed_prob_shift_wall", 5),
        "signed_latent_4of5": floor("signed_prob_shift_wall", 4),
        "abs_wall_minus_sham_5of5": floor("abs_prob_wall_minus_sham", 5),
        "brier_conflict_vs_agree_5of5": floor("brier_conflict_minus_agree", 5),
        "native_rgb_center_3of5": floor("native_mse_center_c_vs_a", 3),
    }

    report = {
        "scope": "development",
        "dev_base": 1_910_000,
        "n_worlds": 100,
        "lambdas": list(LAMBDAS),
        "detection_floors": floors,
        "overall": overall,
        "per_seed_meta": {
            str(s): {k: per_seed[str(s)][k] for k in ("checkpoint_sha256", "seconds", "probe_base_rate")}
            for s in SEEDS
        },
        "per_seed_summary": {str(s): per_seed[str(s)]["summary"] for s in SEEDS},
    }
    (out_dir / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    # 3-panel dose-response figure
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.2), layout="constrained")
    xs = list(LAMBDAS)
    x_strs = [str(x) for x in xs]
    colors = {"1729": "#1f77b4", "1730": "#ff7f0e", "1731": "#2ca02c", "1732": "#d62728", "1733": "#9467bd"}

    for s in SEEDS:
        ss = str(s)
        axes[0].plot(xs, [overall[k]["signed_prob_shift_wall"]["per_seed_means"][ss] for k in x_strs],
                     "-o", ms=4, lw=1.3, alpha=0.8, color=colors[ss], label=f"Seed {ss}")
        axes[1].plot(xs, [overall[k]["brier_conflict_minus_agree"]["per_seed_means"][ss] for k in x_strs],
                     "-o", ms=4, lw=1.3, alpha=0.8, color=colors[ss])
        axes[2].plot(xs, [overall[k]["abs_prob_wall_minus_sham"]["per_seed_means"][ss] for k in x_strs],
                     "-o", ms=4, lw=1.3, alpha=0.8, color=colors[ss])

    axes[0].plot(xs, [overall[k]["signed_prob_shift_sham"]["across_seed_mean"] for k in x_strs],
                 "--s", ms=4, lw=1.6, color="#555555", label="Sham mean")
    for ax, title, ylabel in (
        (axes[0], "Signed latent shift (wall − no-wall)", "Signed Δp_latent"),
        (axes[1], "Brier error (conflict − agree)", "Δ Brier (latent)"),
        (axes[2], "Specificity over equal-norm sham", "|Δp_wall| − |Δp_sham|"),
    ):
        ax.axhline(0.0, ls="--", lw=0.9, color="#777777")
        ax.set_title(title, loc="left")
        ax.set_xlabel("Planted latent persistence (λ)")
        ax.set_ylabel(ylabel)
        ax.spines[["top", "right"]].set_visible(False)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.09), ncol=6, fontsize=9)
    fig.suptitle("Matched-history persistence dose–response & detection floor (cohort 1910000, n=100)", fontsize=13.5)
    fig.savefig(out_dir / "dose_response.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=None, help="Run a single model seed and save raw file")
    ap.add_argument("--out-runs", type=Path, default=Path("runs/dose-response-20261208"))
    ap.add_argument("--out-evidence", type=Path, default=Path("docs/evidence/dose-response-20261208"))
    ap.add_argument("--aggregate", action="store_true", help="Aggregate all 5 saved seed runs and plot")
    ap.add_argument("--dev-base", type=int, default=1_910_000)
    ap.add_argument("--worlds", type=int, default=100)
    a = ap.parse_args()

    if any(a.dev_base < start + 400 and a.dev_base + a.worlds > start for start in (2_000_000, 3_000_000)):
        ap.error("Reserved final cohorts are closed")

    if a.seed is not None:
        ckpt = Path(f"runs/replication-20261208/s{a.seed}/sequence/step-003000.pt")
        res = run_seed(ckpt, dev_base=a.dev_base, n_worlds=a.worlds)
        sdir = a.out_runs / f"s{a.seed}"
        sdir.mkdir(parents=True, exist_ok=False)
        rows_bytes = json.dumps(res.pop("rows_by_lambda")).encode("utf-8")
        (sdir / "rows.json").write_bytes(rows_bytes)
        res["rows_sha256"] = hashlib.sha256(rows_bytes).hexdigest()
        (sdir / "summary.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        print(f"seed {a.seed} done in {res['seconds']:.1f}s")
    if a.aggregate:
        per_seed = {
            str(s): json.loads((a.out_runs / f"s{s}" / "summary.json").read_text(encoding="utf-8"))
            for s in SEEDS
        }
        report = aggregate_and_plot(per_seed, a.out_evidence)
        print(json.dumps(report["detection_floors"], indent=2))
        for lam in LAMBDAS:
            o = report["overall"][str(lam)]
            print(f"lam={lam:4.2f} | sign={o['signed_prob_shift_wall']['across_seed_mean']:+.4f} ({o['signed_prob_shift_wall']['pos_ci_seeds']}/5) | "
                  f"|w|-|s|={o['abs_prob_wall_minus_sham']['across_seed_mean']:+.4f} ({o['abs_prob_wall_minus_sham']['pos_ci_seeds']}/5) | "
                  f"brier={o['brier_conflict_minus_agree']['across_seed_mean']:+.4f} ({o['brier_conflict_minus_agree']['pos_ci_seeds']}/5) | "
                  f"rgb={o['native_mse_center_c_vs_a']['across_seed_mean']:+.5f} ({o['native_mse_center_c_vs_a']['pos_ci_seeds']}/5)")


if __name__ == "__main__":
    main()
