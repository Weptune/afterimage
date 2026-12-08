"""Verify, summarize, and plot a five-seed post-recontact dark re-emergence study."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from afterimage.dark_reemergence import DARK_HORIZONS, REGIMES, summarize_dark_reemergence

SEEDS = (1729, 1730, 1731, 1732, 1733)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def collect(root: Path, *, replication_summary: Path | None = None,
            expected_base: int = 1_900_000, expected_worlds: int = 100) -> dict:
    expected_ckpts = {}
    if replication_summary is not None and replication_summary.exists():
        rep = json.loads(replication_summary.read_text(encoding="utf-8"))
        expected_ckpts = {int(k): v["checkpoint_sha256"] for k, v in rep["training"].items()}

    expected_keys = {
        (w, reg, h)
        for w in range(expected_base, expected_base + expected_worlds)
        for reg in REGIMES
        for h in DARK_HORIZONS
    }

    out = {
        "scope": "development",
        "root": str(root),
        "shared_worlds_base": expected_base,
        "shared_worlds_count": expected_worlds,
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
            seen = {(int(r["seed"]), str(r["regime"]), int(r["horizon"])) for r in rows}
            if len(rows) != len(expected_keys) or seen != expected_keys:
                raise ValueError(f"Row coverage/uniqueness mismatch in {folder}")
            recomp = summarize_dark_reemergence(rows, boots=10_000)
            if not (recomp["validity"]["same_real_inputs"] and recomp["validity"]["sham_norm_ok"]):
                raise ValueError(f"Validity failure in {folder}")
            arm_map[str(s)] = {
                "manifest": man,
                "validity": recomp["validity"],
                "manipulation": recomp["manipulation"],
                "regimes": recomp["regimes"],
            }
        out["arms"][arm] = arm_map

        agg_regimes = {}
        for reg in REGIMES:
            agg_h = {}
            for h in DARK_HORIZONS:
                hs = str(h)
                def agg_lat(metric):
                    vals = [arm_map[str(s)]["regimes"][reg][hs]["latent"][metric] for s in SEEDS]
                    return {
                        "across_seed_mean": mean(v["mean"] for v in vals),
                        "per_seed_means": {str(s): v["mean"] for s, v in zip(SEEDS, vals)},
                        "pos_ci_seeds": sum(v["ci95"][0] > 0 for v in vals),
                        "neg_ci_seeds": sum(v["ci95"][1] < 0 for v in vals),
                    }

                def agg_nat(metric, contrast="conflict_minus_agree"):
                    vals = [arm_map[str(s)]["regimes"][reg][hs]["native_forecast"][metric][contrast] for s in SEEDS]
                    return {
                        "across_seed_mean": mean(v["mean"] for v in vals),
                        "per_seed_means": {str(s): v["mean"] for s, v in zip(SEEDS, vals)},
                        "pos_ci_seeds": sum(v["ci95"][0] > 0 for v in vals),
                        "neg_ci_seeds": sum(v["ci95"][1] < 0 for v in vals),
                    }

                entry = {
                    "base_latent_auc_mean": mean(
                        arm_map[str(s)]["regimes"][reg][hs]["calibration_base"]["latent"]["auc"] for s in SEEDS
                    ),
                    "signed_prob_shift_wall": agg_lat("signed_prob_shift_wall"),
                    "signed_prob_shift_sham": agg_lat("signed_prob_shift_sham"),
                    "rebound_from_h0_wall": agg_lat("rebound_from_h0_wall"),
                    "abs_prob_shift_wall": agg_lat("abs_prob_shift_wall"),
                    "abs_prob_shift_sham": agg_lat("abs_prob_shift_sham"),
                    "abs_prob_wall_minus_sham": agg_lat("abs_prob_wall_minus_sham"),
                    "brier_conflict_minus_agree": agg_lat("brier_conflict_minus_agree"),
                    "brier_rebound_from_h0": agg_lat("brier_rebound_from_h0"),
                    "decode_mse_center_c_vs_a": agg_nat("decode_mse_center", "conflict_minus_agree"),
                    "decode_mse_center_sham_vs_base": agg_nat("decode_mse_center", "sham_minus_base"),
                    "native_mse_center_c_vs_a": agg_nat("native_mse_center", "conflict_minus_agree"),
                }
                if "off_headings" in arm_map[str(SEEDS[0])]["regimes"][reg][hs]:
                    vals_ow = [arm_map[str(s)]["regimes"][reg][hs]["off_headings"]["abs_shift_wall"]["mean"] for s in SEEDS]
                    vals_os = [arm_map[str(s)]["regimes"][reg][hs]["off_headings"]["abs_shift_sham"]["mean"] for s in SEEDS]
                    entry["off_heading_abs_wall_mean"] = mean(vals_ow)
                    entry["off_heading_abs_sham_mean"] = mean(vals_os)
                if h > 0:
                    verdicts = {
                        str(s): arm_map[str(s)]["regimes"][reg][hs]["reemergence_check"]["verdict"]
                        for s in SEEDS
                    }
                    entry["verdicts"] = verdicts
                    entry["full_behavioral_seeds"] = sum(v == "full_behavioral_reemergence" for v in verdicts.values())
                    entry["readout_only_seeds"] = sum(v == "readout_only_reemergence" for v in verdicts.values())
                agg_h[hs] = entry
            agg_regimes[reg] = agg_h
        out["overall"][arm] = agg_regimes
    return out


def plot(summary: dict, dest: Path):
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.6), layout="constrained")
    hs = list(DARK_HORIZONS)
    h_strs = [str(h) for h in hs]
    colors = {"1729": "#1f77b4", "1730": "#ff7f0e", "1731": "#2ca02c", "1732": "#d62728", "1733": "#9467bd"}

    for row_idx, reg in enumerate(REGIMES):
        # Left: signed latent shift (ordinary vs planted mean + per-seed ordinary curves + sham)
        ax = axes[row_idx, 0]
        for s in SEEDS:
            ss = str(s)
            ys = [summary["arms"]["0.0"][ss]["regimes"][reg][h]["latent"]["signed_prob_shift_wall"]["mean"] for h in h_strs]
            ax.plot(hs, ys, "-o", ms=4, lw=1.4, alpha=0.8, color=colors[ss], label=f"Seed {ss} (p=0)" if row_idx == 0 else None)
        sham_m = [summary["overall"]["0.0"][reg][h]["signed_prob_shift_sham"]["across_seed_mean"] for h in h_strs]
        ax.plot(hs, sham_m, "--s", ms=4, lw=1.6, color="#666666", label="Sham mean (p=0)" if row_idx == 0 else None)
        p9_m = [summary["overall"]["0.9"][reg][h]["signed_prob_shift_wall"]["across_seed_mean"] for h in h_strs]
        ax.plot(hs, p9_m, ":^", ms=5, lw=2.0, color="#111111", label="Planted p=0.9 mean" if row_idx == 0 else None)
        ax.axhline(0.0, ls="-", lw=0.8, color="#999999")
        ax.set_title(f"{reg.capitalize()} dark rollout — Signed latent shift (wall − no-wall)", loc="left")
        ax.set_xlabel("Post-recontact dark steps (h)")
        ax.set_ylabel("Signed Δp_latent")
        ax.set_xticks(hs)
        ax.spines[["top", "right"]].set_visible(False)

        # Right: native decoded RGB center-cone MSE (conflict - agree)
        bx = axes[row_idx, 1]
        for s in SEEDS:
            ss = str(s)
            ys = [summary["arms"]["0.0"][ss]["regimes"][reg][h]["native_forecast"]["decode_mse_center"]["conflict_minus_agree"]["mean"] for h in h_strs]
            bx.plot(hs, ys, "-o", ms=4, lw=1.4, alpha=0.8, color=colors[ss])
        sham_rgb = [summary["overall"]["0.0"][reg][h]["decode_mse_center_sham_vs_base"]["across_seed_mean"] for h in h_strs]
        bx.plot(hs, sham_rgb, "--s", ms=4, lw=1.6, color="#666666")
        p9_rgb = [summary["overall"]["0.9"][reg][h]["decode_mse_center_c_vs_a"]["across_seed_mean"] for h in h_strs]
        bx.plot(hs, p9_rgb, ":^", ms=5, lw=2.0, color="#111111")
        bx.axhline(0.0, ls="-", lw=0.8, color="#999999")
        bx.set_title(f"{reg.capitalize()} dark rollout — Native RGB center MSE (conflict − agree)", loc="left")
        bx.set_xlabel("Post-recontact dark steps (h)")
        bx.set_ylabel("Δ RGB MSE (center cone)")
        bx.set_xticks(hs)
        bx.spines[["top", "right"]].set_visible(False)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.08), ncol=4, fontsize=9)
    fig.suptitle("Post-recontact dark re-emergence across 5 seeds (cohort 1900000, n=100 shared worlds)", fontsize=14)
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
    plot(summary, a.evidence / "dark_reemergence.png")
    print(json.dumps(summary["overall"]["0.0"], indent=2))


if __name__ == "__main__":
    main()
