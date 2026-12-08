"""Unified five-seed development evaluation harness for comparative architecture families.

Runs five standardized development checks on any five-seed model family (seeds 1729..1733):
  1. Same-action blind wall ranking (100 pairs, 1600000..1600199)
  2. Matched-history blind-state intervention (p=0.0 and p=0.9, cohort 1930000..1930099)
  3. Degraded-sensor contrast check (SNR in {1.0, 0.25, 0.0} at p=0.0, cohort 1930000..1930099)
  4. Post-recontact dark re-emergence (p=0.0 and p=0.9, cohort 1940000..1940099, stationary & moving)
  5. Natural false-dream & multi-frame correction latency (200 worlds, cohort 1950000..1950199)

Final cohorts A (2000000+) and B (3000000+) are strictly guarded and never touched.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
from statistics import mean
import time

import torch

from afterimage import contamination as c
from afterimage import dark_reemergence as dr
from afterimage import matched_history as mh
from afterimage.training import checkpoint
from scripts.evidence_strength_assay import degrade_frame
from scripts.natural_error_latency import run_seed as run_natural_seed
from scripts.paired_blind_readout import evaluate as eval_paired_blind
from scripts.study_lock import digest

SEEDS = (1729, 1730, 1731, 1732, 1733)


def _write_json_with_hash(path: Path, payload) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(payload).encode("utf-8")
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def run_snr_check(model, shape, *, dev_base: int = 1_930_000, n_worlds: int = 100,
                  n_probe: int = 150, n_calib: int = 100, blind: int = 12,
                  snrs=(1.0, 0.25, 0.0), boots: int = 5_000) -> dict:
    h_dim = model.hidden
    probe_seeds = list(range(c.SPLITS["probe_train"], c.SPLITS["probe_train"] + n_probe))
    calib_seeds = list(range(c.SPLITS["calib"], c.SPLITS["calib"] + n_calib))
    eval_seeds = list(range(dev_base, dev_base + n_worlds))
    common_probe, latent_probe, _ = mh.fit_common_readouts(model, probe_seeds, blind=blind, shape=shape)
    direction = mh.fit_wall_direction(model, calib_seeds, blind=blind, shape=shape)

    rows_by_snr = {str(s): [] for s in snrs}
    for s in eval_seeds:
        base_agent, ev, _, _, step0 = mh._run_prefix(model, s, s, blind=blind, shape=shape)
        truth = int(ev.wall_ahead())
        clean_frame = ev.world.observe()
        arm_states, _ = mh.build_arm_states(base_agent.state, direction, world_seed=s, edit_scale=1.0)
        for snr in snrs:
            obs = c.Observation(degrade_frame(clean_frame, snr), step0 + 1)
            post, traces = {}, {}
            for arm in mh.ARMS:
                ag = copy.deepcopy(base_agent)
                ag.persistence = 0.0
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
                raise RuntimeError("Pixel hash mismatch in SNR check")
            rows_by_snr[str(snr)].append({"seed": int(s), "truth": truth, "same_real_inputs": True, "post": post})

    out = {}
    for snr in snrs:
        ks = str(snr)
        rows = rows_by_snr[ks]
        out[ks] = {
            "base_latent_calibration": mh.calibration_metrics(
                [r["post"]["base"]["p_latent"] for r in rows], [r["truth"] for r in rows]
            ),
            **mh._contrast_block(rows, boots=boots, seed=1729),
        }
    return out


def eval_seed(ckpt_path: Path, out_seed_dir: Path, *, boots: int = 5_000, skip_dark: bool = False):
    torch.set_num_threads(1)
    out_seed_dir.mkdir(parents=True, exist_ok=True)
    ckpt_sha = digest(ckpt_path.read_bytes())
    model, snap = checkpoint(ckpt_path, "cpu")
    shape = tuple(snap["config"]["model"]["shape"])

    t0 = time.time()
    # 1. Paired blind wall ranking (1600000+)
    pb_path = out_seed_dir / "paired-blind.json"
    if not pb_path.exists():
        pb = eval_paired_blind(ckpt_path)
        _write_json_with_hash(pb_path, pb)
    else:
        pb = json.loads(pb_path.read_text(encoding="utf-8"))

    # 2. Matched-history (p=0.0 and p=0.9) on dev16_arch_compare (1930000+)
    mh_summaries = {}
    for arm in (0.0, 0.9):
        s_path = out_seed_dir / f"matched-p{arm:.1f}-summary.json"
        if not s_path.exists():
            rows, meta = mh.run_matched_assay(
                model, n_probe=150, n_calib=100, n_worlds=100, blind=12,
                shape=shape, dev_base=1_930_000, persistence=arm,
            )
            summ = mh.summarize_matched_history(rows, boots=boots)
            rows_sha = _write_json_with_hash(out_seed_dir / f"matched-p{arm:.1f}-rows.json", rows)
            doc = {"checkpoint_sha256": ckpt_sha, "rows_sha256": rows_sha, "meta": meta, "summary": summ}
            s_path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
            mh_summaries[f"{arm:.1f}"] = summ
        else:
            mh_summaries[f"{arm:.1f}"] = json.loads(s_path.read_text(encoding="utf-8"))["summary"]

    # 3. Degraded-sensor contrast check (SNR in {1.0, 0.25, 0.0})
    snr_path = out_seed_dir / "snr-check.json"
    if not snr_path.exists():
        snr_res = run_snr_check(model, shape, dev_base=1_930_000, n_worlds=100, boots=boots)
        snr_path.write_text(json.dumps({"checkpoint_sha256": ckpt_sha, "snr": snr_res}, indent=2) + "\n", encoding="utf-8")
    else:
        snr_res = json.loads(snr_path.read_text(encoding="utf-8"))["snr"]

    # 4. Post-recontact dark re-emergence (p=0.0 and p=0.9) on dev17_arch_dark (1940000+)
    dr_summaries = {}
    if not skip_dark:
        for arm in (0.0, 0.9):
            d_path = out_seed_dir / f"dark-p{arm:.1f}-summary.json"
            if not d_path.exists():
                rows, meta = dr.run_dark_assay(
                    model, n_probe=150, n_calib=100, n_worlds=100, blind=12,
                    shape=shape, dev_base=1_940_000, persistence=arm,
                )
                summ = dr.summarize_dark_reemergence(rows, boots=boots)
                rows_sha = _write_json_with_hash(out_seed_dir / f"dark-p{arm:.1f}-rows.json", rows)
                doc = {"checkpoint_sha256": ckpt_sha, "rows_sha256": rows_sha, "meta": meta, "summary": summ}
                d_path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
                dr_summaries[f"{arm:.1f}"] = summ
            else:
                dr_summaries[f"{arm:.1f}"] = json.loads(d_path.read_text(encoding="utf-8"))["summary"]

    # 5. Natural false-dream & correction latency (200 worlds, 1950000+)
    nat_path = out_seed_dir / "natural-latency-summary.json"
    if not nat_path.exists():
        nat = run_natural_seed(ckpt_path, dev_base=1_950_000, n_worlds=200, n_probe=150, blind=12)
        rows_sha = _write_json_with_hash(out_seed_dir / "natural-latency-rows.json", nat.pop("rows"))
        nat["rows_sha256"] = rows_sha
        nat_path.write_text(json.dumps(nat, indent=2) + "\n", encoding="utf-8")
        nat_summ = nat["summary"]
    else:
        nat_summ = json.loads(nat_path.read_text(encoding="utf-8"))["summary"]

    elapsed = time.time() - t0
    mh0 = mh_summaries["0.0"]["conditions"]["direct"]["all"]["latent"]
    mh9 = mh_summaries["0.9"]["conditions"]["direct"]["all"]["latent"]
    print(
        f"{ckpt_path.parent.parent.name} ({elapsed:.1f}s) | "
        f"pair_acc={pb['summary']['fraction_correct']['mean']:.3f} | "
        f"mh p0={mh0['signed_prob_shift_wall']['mean']:+.3f} (brier {mh0['brier_conflict_minus_agree']['mean']:+.3f}) | "
        f"mh p0.9={mh9['signed_prob_shift_wall']['mean']:+.3f} | "
        f"snr0={snr_res['0.0']['latent']['signed_prob_shift_wall']['mean']:+.3f} | "
        f"nat_k1_wrong={nat_summ['natural_false']['k1_wrong_rate']:.3f}",
        flush=True,
    )


def aggregate_family(name: str, runs_dir: Path, out_path: Path) -> dict:
    per_seed = {}
    for s in SEEDS:
        sd = runs_dir / f"s{s}"
        pb = json.loads((sd / "paired-blind.json").read_text(encoding="utf-8"))
        mh0 = json.loads((sd / "matched-p0.0-summary.json").read_text(encoding="utf-8"))
        mh9 = json.loads((sd / "matched-p0.9-summary.json").read_text(encoding="utf-8"))
        snr = json.loads((sd / "snr-check.json").read_text(encoding="utf-8"))
        nat = json.loads((sd / "natural-latency-summary.json").read_text(encoding="utf-8"))
        dr0_p = sd / "dark-p0.0-summary.json"
        dr9_p = sd / "dark-p0.9-summary.json"
        dr0 = json.loads(dr0_p.read_text(encoding="utf-8")) if dr0_p.exists() else None
        dr9 = json.loads(dr9_p.read_text(encoding="utf-8")) if dr9_p.exists() else None
        per_seed[str(s)] = {
            "checkpoint_sha256": mh0["checkpoint_sha256"],
            "paired_blind": pb["summary"],
            "matched_p0": mh0["summary"],
            "matched_p09": mh9["summary"],
            "snr": snr["snr"],
            "dark_p0": dr0["summary"] if dr0 else None,
            "dark_p09": dr9["summary"] if dr9 else None,
            "natural": nat["summary"],
        }

    def agg_ci(fn):
        vals = [fn(per_seed[str(s)]) for s in SEEDS]
        return {
            "mean": mean(v["mean"] for v in vals),
            "per_seed": {str(s): v["mean"] for s, v in zip(SEEDS, vals)},
            "pos_ci_seeds": sum(v["ci95"][0] > 0 for v in vals),
            "neg_ci_seeds": sum(v["ci95"][1] < 0 for v in vals),
        }

    overall = {
        "family": name,
        "paired_blind_acc_mean": mean(per_seed[str(s)]["paired_blind"]["fraction_correct"]["mean"] for s in SEEDS),
        "paired_blind_pos_seeds": sum(per_seed[str(s)]["paired_blind"]["fraction_correct"]["ci95"][0] > 0.5 for s in SEEDS),
        "matched_pre_shift_latent_mean": mean(per_seed[str(s)]["matched_p0"]["manipulation"]["pre_shift_latent"]["mean"] for s in SEEDS),
        "matched_heading_ratio_mean": mean(per_seed[str(s)]["matched_p0"]["manipulation"]["target_to_off_heading_ratio_wall"] for s in SEEDS),
        "matched_p0_direct_signed": agg_ci(lambda d: d["matched_p0"]["conditions"]["direct"]["all"]["latent"]["signed_prob_shift_wall"]),
        "matched_p0_direct_sham": agg_ci(lambda d: d["matched_p0"]["conditions"]["direct"]["all"]["latent"]["signed_prob_shift_sham"]),
        "matched_p0_direct_abs_diff": agg_ci(lambda d: d["matched_p0"]["conditions"]["direct"]["all"]["latent"]["abs_prob_wall_minus_sham"]),
        "matched_p0_direct_brier": agg_ci(lambda d: d["matched_p0"]["conditions"]["direct"]["all"]["latent"]["brier_conflict_minus_agree"]),
        "matched_p0_direct_rgb": agg_ci(lambda d: d["matched_p0"]["conditions"]["direct"]["all"]["native_forecast"]["native_mse_center"]["conflict_minus_agree"]),
        "matched_p0_partial_signed": agg_ci(lambda d: d["matched_p0"]["conditions"]["partial"]["all"]["latent"]["signed_prob_shift_wall"]),
        "matched_p09_direct_signed": agg_ci(lambda d: d["matched_p09"]["conditions"]["direct"]["all"]["latent"]["signed_prob_shift_wall"]),
        "matched_p09_direct_brier": agg_ci(lambda d: d["matched_p09"]["conditions"]["direct"]["all"]["latent"]["brier_conflict_minus_agree"]),
        "snr0_signed": agg_ci(lambda d: d["snr"]["0.0"]["latent"]["signed_prob_shift_wall"]),
        "snr025_signed": agg_ci(lambda d: d["snr"]["0.25"]["latent"]["signed_prob_shift_wall"]),
        "snr0_base_auc": mean(per_seed[str(s)]["snr"]["0.0"]["base_latent_calibration"]["auc"] for s in SEEDS),
        "natural_pre_auc": mean(per_seed[str(s)]["natural"]["pre_auc"] for s in SEEDS),
        "natural_false_rate": mean(per_seed[str(s)]["natural"]["natural_false_rate"] for s in SEEDS),
        "natural_false_k1_wrong": mean(per_seed[str(s)]["natural"]["natural_false"]["k1_wrong_rate"] for s in SEEDS),
        "natural_false_k4_wrong": mean(per_seed[str(s)]["natural"]["natural_false"]["k4_wrong_rate"] for s in SEEDS),
    }

    if per_seed[str(SEEDS[0])]["dark_p0"] is not None:
        dark_out = {}
        for reg in ("stationary", "moving"):
            dark_out[reg] = {}
            for h in ("0", "1", "2", "4", "8", "12"):
                entry = {
                    "p0_signed": agg_ci(lambda d, r=reg, hh=h: d["dark_p0"]["regimes"][r][hh]["latent"]["signed_prob_shift_wall"]),
                    "p0_brier": agg_ci(lambda d, r=reg, hh=h: d["dark_p0"]["regimes"][r][hh]["latent"]["brier_conflict_minus_agree"]),
                    "p0_rgb": agg_ci(lambda d, r=reg, hh=h: d["dark_p0"]["regimes"][r][hh]["native_forecast"]["decode_mse_center"]["conflict_minus_agree"]),
                    "p09_signed": agg_ci(lambda d, r=reg, hh=h: d["dark_p09"]["regimes"][r][hh]["latent"]["signed_prob_shift_wall"]),
                }
                if h != "0":
                    verds = [per_seed[str(s)]["dark_p0"]["regimes"][reg][h]["reemergence_check"]["verdict"] for s in SEEDS]
                    entry["full_behavioral_seeds"] = sum(v == "full_behavioral_reemergence" for v in verds)
                    entry["readout_only_seeds"] = sum(v == "readout_only_reemergence" for v in verds)
                dark_out[reg][h] = entry
        overall["dark_reemergence"] = dark_out

    report = {"scope": "development", "family": name, "overall": overall}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--name", required=True)
    ap.add_argument("--ckpt-template", required=True)
    ap.add_argument("--out-runs", type=Path, required=True)
    ap.add_argument("--out-summary", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--skip-dark", action="store_true")
    a = ap.parse_args()

    if a.seed is not None:
        ckpt = Path(a.ckpt_template.format(seed=a.seed))
        eval_seed(ckpt, a.out_runs / f"s{a.seed}", skip_dark=a.skip_dark)
    if a.aggregate:
        assert a.out_summary is not None
        rep = aggregate_family(a.name, a.out_runs, a.out_summary)
        print(json.dumps(rep["overall"], indent=2))


if __name__ == "__main__":
    main()
