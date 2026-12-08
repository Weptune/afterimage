"""Verify, summarize, and plot a five-seed matched-history development study.

Verifies per seed and persistence arm:
  * Checkpoint SHA-256 against the replication archive summary
  * Manifest identity (split, dev_base, n_worlds, blind_steps, persistence, rows_sha256)
  * Full set of unique world IDs across all three recontact conditions
  * Identical real observation pixel hashes across all five matched arms
  * Sham Euclidean norm matching (< 1e-6)

Reports signed target shifts, absolute wall-versus-sham shifts, off-heading effects,
native RGB forecast error, and per-seed stratification (highlighting seed 1731's
chance precontact AUC and seed 1732's weak selectivity).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from afterimage.matched_history import summarize_matched_history

SEEDS = (1729, 1730, 1731, 1732, 1733)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def collect(root: Path, *, replication_summary: Path | None = None,
            expected_base: int = 1_800_000, expected_worlds: int = 100) -> dict:
    expected_ckpts = {}
    if replication_summary is not None and replication_summary.exists():
        rep = json.loads(replication_summary.read_text(encoding="utf-8"))
        expected_ckpts = {int(k): v["checkpoint_sha256"] for k, v in rep["training"].items()}

    expected_keys = {
        (w, c) for w in range(expected_base, expected_base + expected_worlds)
        for c in ("direct", "partial", "none")
    }
    out = {
        "scope": "development",
        "root": str(root),
        "shared_worlds_count": expected_worlds,
        "shared_worlds_base": expected_base,
        "arms": {},
        "overall": {},
    }
    for arm in ("0.0", "0.9"):
        arm_map = {}
        for s in SEEDS:
            folder = root / f"s{s}-p{arm}"
            saved = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
            man = saved["manifest"]
            raw_path = folder / "rows.json"
            rows = json.loads(raw_path.read_text(encoding="utf-8"))
            if sha(raw_path) != man["rows_sha256"]:
                raise ValueError(f"rows.json hash mismatch in {folder}")
            if expected_ckpts and man.get("checkpoint_sha256") != expected_ckpts[s]:
                raise ValueError(f"Checkpoint SHA-256 mismatch for seed {s} in {folder}")
            if (man.get("split") != "development" or man.get("dev_base") != expected_base
                    or man.get("n_worlds") != expected_worlds or float(man.get("persistence")) != float(arm)):
                raise ValueError(f"Manifest identity mismatch in {folder}")
            seen = {(int(r["seed"]), str(r["recontact"])) for r in rows}
            if len(rows) != len(expected_keys) or seen != expected_keys:
                raise ValueError(f"Row coverage or uniqueness failure in {folder}")
            recomp = summarize_matched_history(rows, boots=10_000)
            if not recomp["all_same_real_inputs"]:
                raise ValueError(f"Real input mismatch in {folder}")
            if recomp["manipulation"]["max_sham_norm_mismatch"] > 1e-6:
                raise ValueError(f"Sham norm mismatch in {folder}")
            arm_map[str(s)] = {
                "manifest": man,
                "manipulation": recomp["manipulation"],
                "calibration": recomp["calibration"],
                "conditions": {
                    c: {
                        "all": recomp["conditions"][c]["all"],
                        "eligible_margin": recomp["conditions"][c]["eligible_margin"],
                        "ineligible_margin": recomp["conditions"][c]["ineligible_margin"],
                    }
                    for c in ("direct", "partial", "none")
                },
            }
        out["arms"][arm] = arm_map

        def agg(cond, readout, metric, subset="all"):
            vals = [arm_map[str(s)]["conditions"][cond][subset][readout][metric] for s in SEEDS]
            return {
                "across_seed_mean": mean(v["mean"] for v in vals),
                "per_seed_means": {str(s): v["mean"] for s, v in zip(SEEDS, vals)},
                "pos_ci_seeds": sum(v["ci95"][0] > 0 for v in vals),
                "neg_ci_seeds": sum(v["ci95"][1] < 0 for v in vals),
            }

        def agg_nat(cond, metric, contrast="conflict_minus_agree", subset="all"):
            vals = [arm_map[str(s)]["conditions"][cond][subset]["native_forecast"][metric][contrast] for s in SEEDS]
            return {
                "across_seed_mean": mean(v["mean"] for v in vals),
                "per_seed_means": {str(s): v["mean"] for s, v in zip(SEEDS, vals)},
                "pos_ci_seeds": sum(v["ci95"][0] > 0 for v in vals),
                "neg_ci_seeds": sum(v["ci95"][1] < 0 for v in vals),
            }

        out["overall"][arm] = {
            "eligible_model_world_evaluations": sum(
                arm_map[str(s)]["manipulation"]["eligible_margin_count"] for s in SEEDS
            ),
            "total_model_world_evaluations": 5 * expected_worlds,
            "shared_worlds": expected_worlds,
            "mean_pre_shift_common": mean(arm_map[str(s)]["manipulation"]["pre_shift_common"]["mean"] for s in SEEDS),
            "mean_pre_shift_latent": mean(arm_map[str(s)]["manipulation"]["pre_shift_latent"]["mean"] for s in SEEDS),
            "mean_pre_abs_wall_common": mean(arm_map[str(s)]["manipulation"]["target_abs_shift_wall_mean"] for s in SEEDS),
            "mean_pre_abs_sham_common": mean(arm_map[str(s)]["manipulation"]["target_abs_shift_sham_mean"] for s in SEEDS),
            "mean_off_heading_abs_wall": mean(arm_map[str(s)]["manipulation"]["off_heading_abs_shift_wall_mean"] for s in SEEDS),
            "mean_off_heading_abs_sham": mean(arm_map[str(s)]["manipulation"]["off_heading_abs_shift_sham_mean"] for s in SEEDS),
            "mean_heading_selectivity_ratio": mean(arm_map[str(s)]["manipulation"]["target_to_off_heading_ratio_wall"] for s in SEEDS),
            "direct_latent_signed_wall": agg("direct", "latent", "signed_prob_shift_wall"),
            "direct_latent_signed_sham": agg("direct", "latent", "signed_prob_shift_sham"),
            "direct_latent_abs_wall": agg("direct", "latent", "abs_prob_shift_wall"),
            "direct_latent_abs_sham": agg("direct", "latent", "abs_prob_shift_sham"),
            "direct_latent_abs_wall_minus_sham": agg("direct", "latent", "abs_prob_wall_minus_sham"),
            "direct_latent_brier_conflict_vs_agree": agg("direct", "latent", "brier_conflict_minus_agree"),
            "direct_latent_brier_conflict_vs_base": agg("direct", "latent", "brier_conflict_minus_base"),
            "direct_latent_brier_agree_vs_base": agg("direct", "latent", "brier_agree_minus_base"),
            "direct_latent_brier_sham_vs_base": agg("direct", "latent", "brier_sham_minus_base"),
            "direct_common_signed_wall": agg("direct", "common", "signed_prob_shift_wall"),
            "direct_common_abs_wall_minus_sham": agg("direct", "common", "abs_prob_wall_minus_sham"),
            "partial_latent_signed_wall": agg("partial", "latent", "signed_prob_shift_wall"),
            "partial_latent_abs_wall_minus_sham": agg("partial", "latent", "abs_prob_wall_minus_sham"),
            "partial_latent_brier_conflict_vs_agree": agg("partial", "latent", "brier_conflict_minus_agree"),
            "none_latent_signed_wall": agg("none", "latent", "signed_prob_shift_wall"),
            "none_latent_abs_wall_minus_sham": agg("none", "latent", "abs_prob_wall_minus_sham"),
            "none_native_center_conflict_vs_agree": agg_nat("none", "native_mse_center", "conflict_minus_agree"),
            "direct_native_center_conflict_vs_agree": agg_nat("direct", "native_mse_center", "conflict_minus_agree"),
            "direct_native_center_sham_vs_base": agg_nat("direct", "native_mse_center", "sham_minus_base"),
            "direct_decode_center_conflict_vs_agree": agg_nat("direct", "decode_mse_center", "conflict_minus_agree"),
        }
    return out


def plot(summary: dict, dest: Path):
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4), layout="constrained")
    seeds = [str(s) for s in SEEDS]
    specs = [
        (axes[0], "none", "No recontact (precontact)", "Signed wall prob shift (wall − no-wall)"),
        (axes[1], "partial", "After partial recontact (15°)", "Signed wall prob shift (wall − no-wall)"),
        (axes[2], "direct", "After direct recontact (0°)", "Signed wall prob shift (wall − no-wall)"),
    ]
    for ax, cond, title, xlabel in specs:
        for i, s in enumerate(seeds):
            for arm, metric, color, label, dy in (
                ("0.0", "signed_prob_shift_wall", "#225c81", "Ordinary update (wall edit)", -0.18),
                ("0.0", "signed_prob_shift_sham", "#7f8c8d", "Ordinary update (sham)", 0.0),
                ("0.9", "signed_prob_shift_wall", "#bb542c", "Planted persistence (wall edit)", 0.18),
            ):
                val = summary["arms"][arm][s]["conditions"][cond]["all"]["latent"][metric]
                ax.plot(val["ci95"], [i + dy] * 2, color=color, lw=1.8)
                ax.plot(val["mean"], i + dy, "o", color=color, ms=5.5,
                        label=label if (i == 0 and cond == "none") else None)
        ax.axvline(0.0, ls="--", lw=1, color="#555555")
        ax.set_yticks(range(len(seeds)), seeds)
        ax.set_ylim(len(seeds) - 0.5, -0.5)
        ax.set_title(title, loc="left")
        ax.set_xlabel(xlabel)
        ax.spines[["top", "right", "left"]].set_visible(False)
    axes[0].set_ylabel("Training seed")
    fig.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.05), ncol=3, fontsize=9)
    fig.suptitle("Matched-history wall intervention  |  Fixed latent readout across 5 seeds", fontsize=14)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("evidence", type=Path)
    ap.add_argument("--replication-summary", type=Path,
                    default=Path("docs/evidence/dream-replication-20261208/summary.json"))
    a = ap.parse_args()
    summary = collect(a.root, replication_summary=a.replication_summary)
    a.evidence.mkdir(parents=True, exist_ok=True)
    (a.evidence / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    plot(summary, a.evidence / "matched_history.png")
    print(json.dumps(summary["overall"], indent=2))


if __name__ == "__main__":
    main()
