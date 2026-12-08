"""Recontact evidence-strength and ambiguity sweep (development only, cohort 1920000).

Tests whether ordinary GRU dream carryover (``persistence = 0.0``) emerges when sensory
recontact is weak, noisy, or oblique rather than crisp and direct:
  1. Sensor contrast / SNR sweep at heading 0°: ``snr in (1.0, 0.5, 0.25, 0.10, 0.0)``
     blending the real recontact frame toward uniform mid-gray (128), with identical
     degraded pixels verified by SHA-256 across all 5 matched arms.
  2. Oblique view-angle sweep: ``offset in (0, 1, 2, 3, 4)`` turn steps (0°, 15°, 30°,
     45°, 60° away from the target wall, then turning back open-loop to 0°).

Also includes ``persistence = 0.9`` at the same conditions as a positive control.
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
SNRS = (1.0, 0.5, 0.25, 0.10, 0.0)
ANGLES = (0, 1, 2, 3, 4)


def degrade_frame(frame_u8: np.ndarray, snr: float) -> np.ndarray:
    """Attenuate real frame contrast toward neutral mid-gray (128); exact identity at snr=1.0."""
    if snr >= 1.0:
        return frame_u8.copy()
    arr = snr * frame_u8.astype(np.float64) + (1.0 - snr) * 128.0
    return np.clip(np.round(arr), 0, 255).astype(np.uint8)


def run_seed(ckpt_path: Path, *, dev_base: int = 1_920_000, n_worlds: int = 100,
             n_probe: int = 150, n_calib: int = 100, blind: int = 12,
             persistence: float = 0.0, boots: int = 5_000) -> dict:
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
        raise RuntimeError("Map fingerprint overlap in evidence-strength sweep")

    t0 = time.time()
    common_probe, latent_probe, probe_base = mh.fit_common_readouts(
        model, probe_seeds, blind=blind, shape=shape
    )
    direction = mh.fit_wall_direction(model, calib_seeds, blind=blind, shape=shape)

    rows_snr = {str(s): [] for s in SNRS}
    rows_ang = {str(k): [] for k in ANGLES}

    for s in eval_seeds:
        base_agent, ev, _, _, step0 = mh._run_prefix(model, s, s, blind=blind, shape=shape)
        truth = int(ev.wall_ahead())
        clean_frame = ev.world.observe()
        arm_states, _ = mh.build_arm_states(base_agent.state, direction, world_seed=s, edit_scale=1.0)

        # 1. SNR sweep at direct heading (k=0)
        for snr in SNRS:
            obs = c.Observation(degrade_frame(clean_frame, snr), step0 + 1)
            post, traces = {}, {}
            for arm in mh.ARMS:
                ag = copy.deepcopy(base_agent)
                ag.persistence = float(persistence)
                ag.state = arm_states[arm]
                ag.see(obs)
                feat = ag.features()
                traces[arm] = mh._obs_trace(ag)
                post[arm] = {
                    "p_common": float(common_probe(feat)),
                    "p_latent": float(latent_probe(feat[h_dim:])),
                    **mh._native_forecast_errors(ag, clean_frame),
                }
            if not all(traces[a] == traces["base"] for a in mh.ARMS):
                raise RuntimeError("Pixel hash mismatch in SNR sweep")
            rows_snr[str(snr)].append({"seed": int(s), "truth": truth, "same_real_inputs": True, "post": post})

        # 2. Oblique view-angle sweep (k=0..4 turn steps = 0°..60°)
        for k in ANGLES:
            w = copy.deepcopy(ev.world)
            for _ in range(k):
                w.advance(c.turn_action(k))
            obs_k = c.Observation(w.observe(), step0 + 1)
            post, traces = {}, {}
            for arm in mh.ARMS:
                ag = copy.deepcopy(base_agent)
                ag.persistence = float(persistence)
                ag.state = arm_states[arm]
                for _ in range(k):
                    ag.imagine(c.turn_action(k))
                ag.see(obs_k)
                for _ in range(k):
                    ag.imagine(c.turn_action(-k))
                feat = ag.features()
                traces[arm] = mh._obs_trace(ag)
                post[arm] = {
                    "p_common": float(common_probe(feat)),
                    "p_latent": float(latent_probe(feat[h_dim:])),
                    **mh._native_forecast_errors(ag, clean_frame),
                }
            if not all(traces[a] == traces["base"] for a in mh.ARMS):
                raise RuntimeError("Pixel hash mismatch in oblique-angle sweep")
            rows_ang[str(k)].append({"seed": int(s), "truth": truth, "same_real_inputs": True, "post": post})

    def summarize_group(group_dict):
        out = {}
        for k, rows in group_dict.items():
            cal = mh.calibration_metrics([r["post"]["base"]["p_latent"] for r in rows],
                                         [r["truth"] for r in rows])
            out[k] = {"base_latent_calibration": cal, **mh._contrast_block(rows, boots=boots, seed=1729)}
        return out

    return {
        "checkpoint": str(ckpt_path),
        "checkpoint_sha256": digest(ckpt_path.read_bytes()),
        "dev_base": dev_base,
        "n_worlds": n_worlds,
        "persistence": float(persistence),
        "probe_base_rate": probe_base,
        "seconds": time.time() - t0,
        "snr_summary": summarize_group(rows_snr),
        "angle_summary": summarize_group(rows_ang),
        "raw": {"snr": rows_snr, "angle": rows_ang},
    }


def aggregate_and_plot(runs_root: Path, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {"scope": "development", "dev_base": 1_920_000, "n_worlds": 100, "arms": {}}
    for arm in ("0.0", "0.9"):
        per_seed = {
            str(s): json.loads((runs_root / f"s{s}-p{arm}" / "summary.json").read_text(encoding="utf-8"))
            for s in SEEDS
        }
        arm_out = {"snr": {}, "angle": {}}
        for axis, keys, skey in (("snr", [str(x) for x in SNRS], "snr_summary"),
                                 ("angle", [str(x) for x in ANGLES], "angle_summary")):
            for k in keys:
                def agg(fn):
                    vals = [fn(per_seed[str(s)][skey][k]) for s in SEEDS]
                    return {
                        "across_seed_mean": mean(v["mean"] for v in vals),
                        "per_seed_means": {str(s): v["mean"] for s, v in zip(SEEDS, vals)},
                        "pos_ci_seeds": sum(v["ci95"][0] > 0 for v in vals),
                        "neg_ci_seeds": sum(v["ci95"][1] < 0 for v in vals),
                    }
                arm_out[axis][k] = {
                    "base_latent_auc_mean": mean(per_seed[str(s)][skey][k]["base_latent_calibration"]["auc"] for s in SEEDS),
                    "signed_prob_shift_wall": agg(lambda b: b["latent"]["signed_prob_shift_wall"]),
                    "signed_prob_shift_sham": agg(lambda b: b["latent"]["signed_prob_shift_sham"]),
                    "abs_prob_wall_minus_sham": agg(lambda b: b["latent"]["abs_prob_wall_minus_sham"]),
                    "brier_conflict_minus_agree": agg(lambda b: b["latent"]["brier_conflict_minus_agree"]),
                    "native_mse_center_c_vs_a": agg(lambda b: b["native_forecast"]["native_mse_center"]["conflict_minus_agree"]),
                }
        report["arms"][arm] = arm_out

    (out_dir / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.5, 4.3), layout="constrained")
    colors = {"1729": "#1f77b4", "1730": "#ff7f0e", "1731": "#2ca02c", "1732": "#d62728", "1733": "#9467bd"}

    # Left: SNR sweep (ordered 1.0 -> 0.0 left-to-right as evidence weakens)
    snr_x = list(range(len(SNRS)))
    snr_keys = [str(x) for x in SNRS]
    for s in SEEDS:
        ss = str(s)
        ax.plot(snr_x, [report["arms"]["0.0"]["snr"][k]["signed_prob_shift_wall"]["per_seed_means"][ss] for k in snr_keys],
                "-o", ms=4, lw=1.4, alpha=0.85, color=colors[ss], label=f"Seed {ss} (p=0)")
    ax.plot(snr_x, [report["arms"]["0.0"]["snr"][k]["signed_prob_shift_sham"]["across_seed_mean"] for k in snr_keys],
            "--s", ms=4, lw=1.6, color="#666666", label="Sham mean (p=0)")
    ax.plot(snr_x, [report["arms"]["0.9"]["snr"][k]["signed_prob_shift_wall"]["across_seed_mean"] for k in snr_keys],
            ":^", ms=5, lw=2.0, color="#111111", label="Planted p=0.9 mean")
    ax.axhline(0.0, ls="-", lw=0.8, color="#999999")
    ax.set_xticks(snr_x, [f"{x:.2f}" for x in SNRS])
    ax.set_xlabel("Direct recontact sensor contrast (SNR)")
    ax.set_ylabel("Signed Δp_latent (wall − no-wall)")
    ax.set_title("A. Degrading direct sensor contrast", loc="left")
    ax.spines[["top", "right"]].set_visible(False)

    # Right: Oblique angle sweep (0° -> 60°)
    ang_x = [k * 15 for k in ANGLES]
    ang_keys = [str(k) for k in ANGLES]
    for s in SEEDS:
        ss = str(s)
        bx.plot(ang_x, [report["arms"]["0.0"]["angle"][k]["signed_prob_shift_wall"]["per_seed_means"][ss] for k in ang_keys],
                "-o", ms=4, lw=1.4, alpha=0.85, color=colors[ss])
    bx.plot(ang_x, [report["arms"]["0.0"]["angle"][k]["signed_prob_shift_sham"]["across_seed_mean"] for k in ang_keys],
            "--s", ms=4, lw=1.6, color="#666666")
    bx.plot(ang_x, [report["arms"]["0.9"]["angle"][k]["signed_prob_shift_wall"]["across_seed_mean"] for k in ang_keys],
            ":^", ms=5, lw=2.0, color="#111111")
    bx.axhline(0.0, ls="-", lw=0.8, color="#999999")
    bx.set_xticks(ang_x, [f"{d}°" for d in ang_x])
    bx.set_xlabel("Recontact heading offset from target wall")
    bx.set_ylabel("Signed Δp_latent (wall − no-wall)")
    bx.set_title("B. Increasing recontact viewing offset", loc="left")
    bx.spines[["top", "right"]].set_visible(False)

    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.10), ncol=4, fontsize=9)
    fig.suptitle("Response to recontact evidence strength across 5 GRUs (cohort 1920000, n=100)", fontsize=13.5)
    fig.savefig(out_dir / "evidence_strength.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--persistence", type=float, default=0.0)
    ap.add_argument("--out-runs", type=Path, default=Path("runs/evidence-strength-20261208"))
    ap.add_argument("--out-evidence", type=Path, default=Path("docs/evidence/evidence-strength-20261208"))
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--dev-base", type=int, default=1_920_000)
    ap.add_argument("--worlds", type=int, default=100)
    a = ap.parse_args()

    if any(a.dev_base < start + 400 and a.dev_base + a.worlds > start for start in (2_000_000, 3_000_000)):
        ap.error("Reserved final cohorts are closed")

    if a.seed is not None:
        ckpt = Path(f"runs/replication-20261208/s{a.seed}/sequence/step-003000.pt")
        res = run_seed(ckpt, dev_base=a.dev_base, n_worlds=a.worlds, persistence=a.persistence)
        sdir = a.out_runs / f"s{a.seed}-p{a.persistence:.1f}"
        sdir.mkdir(parents=True, exist_ok=False)
        rows_bytes = json.dumps(res.pop("raw")).encode("utf-8")
        (sdir / "rows.json").write_bytes(rows_bytes)
        res["rows_sha256"] = hashlib.sha256(rows_bytes).hexdigest()
        (sdir / "summary.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        print(f"seed {a.seed} p={a.persistence:.1f} done in {res['seconds']:.1f}s")
    if a.aggregate:
        rep = aggregate_and_plot(a.out_runs, a.out_evidence)
        for arm in ("0.0", "0.9"):
            print(f"=== ARM {arm} ===")
            for k in [str(x) for x in SNRS]:
                v = rep["arms"][arm]["snr"][k]
                print(f"  snr={k:4s} | baseAUC={v['base_latent_auc_mean']:.3f} | sign={v['signed_prob_shift_wall']['across_seed_mean']:+.4f} (+{v['signed_prob_shift_wall']['pos_ci_seeds']}/-{v['signed_prob_shift_wall']['neg_ci_seeds']}) | |w|-|s|={v['abs_prob_wall_minus_sham']['across_seed_mean']:+.4f} ({v['abs_prob_wall_minus_sham']['pos_ci_seeds']}/5) | brier={v['brier_conflict_minus_agree']['across_seed_mean']:+.4f}")
            for k in [str(x) for x in ANGLES]:
                v = rep["arms"][arm]["angle"][k]
                print(f"  ang={int(k)*15:2d}° | baseAUC={v['base_latent_auc_mean']:.3f} | sign={v['signed_prob_shift_wall']['across_seed_mean']:+.4f} (+{v['signed_prob_shift_wall']['pos_ci_seeds']}/-{v['signed_prob_shift_wall']['neg_ci_seeds']}) | |w|-|s|={v['abs_prob_wall_minus_sham']['across_seed_mean']:+.4f} ({v['abs_prob_wall_minus_sham']['pos_ci_seeds']}/5) | brier={v['brier_conflict_minus_agree']['across_seed_mean']:+.4f}")


if __name__ == "__main__":
    main()
