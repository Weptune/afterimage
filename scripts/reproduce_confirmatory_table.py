"""Standalone fresh-checkout reproducer for the confirmatory primary table.

Requires ZERO model weights and ZERO PyTorch imports — reads ONLY ``run_manifest.json``
and raw per-world/per-episode ``.jsonl`` rows, verifies every file's SHA-256 hash,
recomputes every metric, paired contrast, 95% bootstrap CI, and preregistered decision
criterion, and optionally asserts bit-for-bit equality against a saved ``primary_table.json``.
"""

from __future__ import annotations

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np


def _file_sha256(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _boot_ci(vals: np.ndarray, *, boots: int = 2000, seed: int = 0) -> dict:
    arr = np.asarray(vals, dtype=np.float64)
    n = int(arr.shape[0])
    if n == 0:
        return {"mean": 0.0, "ci95": [0.0, 0.0], "n": 0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(boots, n))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"mean": round(float(arr.mean()), 6), "ci95": [round(float(lo), 6), round(float(hi), 6)], "n": n}


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def verify_row_integrity(run_dir: Path) -> dict:
    manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    for rel, expected in manifest["row_sha256"].items():
        p = run_dir / rel
        if not p.exists():
            raise FileNotFoundError(f"Missing raw row file: {p}")
        actual = _file_sha256(p)
        if actual != expected:
            raise RuntimeError(f"Tampered or corrupted raw row file {rel}: expected {expected}, got {actual}")
    return manifest


def _nav_subset_from_rows(rows: list[dict], *, mode: str, opp_only: bool, seed: int) -> dict:
    own = [r for r in rows if r["mode"] == mode and r["condition"] == "own" and ((not opp_only) or r["opp_dream"])]
    don = [r for r in rows if r["mode"] == mode and r["condition"] == "donor" and ((not opp_only) or r["opp_dream"])]
    assert len(own) == len(don)
    if not own:
        return {"n": 0}
    d_coll = np.array([int(d["collision_any"]) - int(o["collision_any"]) for o, d in zip(own, don)], dtype=np.float64)
    d_net = np.array([int(d["net_success"]) - int(o["net_success"]) for o, d in zip(own, don)], dtype=np.float64)
    open_o = [o for o in own if o["truth_0"] == 0]
    open_d = [d for d in don if d["truth_0"] == 0]
    d_open = np.array([int(d["open_corridor_passage"]) - int(o["open_corridor_passage"]) for o, d in zip(open_o, open_d)], dtype=np.float64)
    return {
        "n": len(own),
        "own_collision": round(float(np.mean([o["collision_any"] for o in own])), 6),
        "donor_collision": round(float(np.mean([d["collision_any"] for d in don])), 6),
        "delta_collision": _boot_ci(d_coll, seed=seed + 11),
        "own_open_passage": round(float(np.mean([o["open_corridor_passage"] for o in open_o])), 6) if open_o else 0.0,
        "donor_open_passage": round(float(np.mean([d["open_corridor_passage"] for d in open_d])), 6) if open_d else 0.0,
        "delta_open_passage": _boot_ci(d_open, seed=seed + 12),
        "own_net_success": round(float(np.mean([o["net_success"] for o in own])), 6),
        "donor_net_success": round(float(np.mean([d["net_success"] for d in don])), 6),
        "delta_net_success": _boot_ci(d_net, seed=seed + 13),
        "own_unnecessary_turns": round(float(np.mean([o["unnecessary_turns"] for o in own])), 4),
        "donor_unnecessary_turns": round(float(np.mean([d["unnecessary_turns"] for d in don])), 4),
    }


def compute_cohort_table(run_dir: Path) -> dict:
    """Recompute the entire primary confirmatory table solely from verified raw JSONL files."""
    manifest = verify_row_integrity(run_dir)
    seeds = [int(s) for s in manifest["seeds"]]
    models_out = {}

    for key in manifest["models"]:
        nav_all_ps, nav_opp_ps, nav_pix_ps, rec_ps = {}, {}, {}, {}
        for s in seeds:
            nav_rows = _read_jsonl(run_dir / f"executed_nav/{key}__s{s}.jsonl")
            rec_rows = _read_jsonl(run_dir / f"natural_recurrence/{key}__s{s}.jsonl")
            nav_all_ps[str(s)] = _nav_subset_from_rows(nav_rows, mode="latent", opp_only=False, seed=s)
            nav_opp_ps[str(s)] = _nav_subset_from_rows(nav_rows, mode="latent", opp_only=True, seed=s + 100)
            nav_pix_ps[str(s)] = _nav_subset_from_rows(nav_rows, mode="pixel", opp_only=True, seed=s + 200)

            u_vec = np.array([int(r["recurred_any_h8"]) for r in rec_rows], dtype=np.float64)
            n_err = sum(r["initial_error"] for r in rec_rows)
            n_corr = sum(r["corrected"] for r in rec_rows)
            n_rec8 = sum(r["recurred_any_h8"] for r in rec_rows)
            n_fail = sum(r["recurred_and_exec_fail"] for r in rec_rows)
            rec_ps[str(s)] = {
                "n_tested": len(rec_rows),
                "n_initial_error": n_err,
                "n_corrected": n_corr,
                "n_recurred_h8": n_rec8,
                "n_recurred_and_exec_fail": n_fail,
                "cond_rec_h8": round(n_rec8 / n_corr, 6) if n_corr else 0.0,
                "uncond_rec_h8": _boot_ci(u_vec, seed=s + 300),
                "all_exec_net_success": round(float(np.mean([r["exec_net_success"] for r in rec_rows])), 6),
            }

        na = [nav_all_ps[str(s)] for s in seeds]
        no = [nav_opp_ps[str(s)] for s in seeds]
        rp = [rec_ps[str(s)] for s in seeds]
        models_out[key] = {
            "nav_all": {
                "own_net_mean": round(float(np.mean([x["own_net_success"] for x in na])), 6),
                "donor_net_mean": round(float(np.mean([x["donor_net_success"] for x in na])), 6),
                "delta_net_mean": round(float(np.mean([x["delta_net_success"]["mean"] for x in na])), 6),
                "delta_net_neg_ci": sum(1 for x in na if x["delta_net_success"]["ci95"][1] < 0),
                "delta_net_above_neg5pp": sum(1 for x in na if x["delta_net_success"]["ci95"][0] > -0.05),
                "own_coll_mean": round(float(np.mean([x["own_collision"] for x in na])), 6),
                "donor_coll_mean": round(float(np.mean([x["donor_collision"] for x in na])), 6),
                "per_seed": nav_all_ps,
            },
            "nav_opp": {
                "n_mean": round(float(np.mean([x["n"] for x in no])), 2),
                "own_net_mean": round(float(np.mean([x["own_net_success"] for x in no])), 6),
                "donor_net_mean": round(float(np.mean([x["donor_net_success"] for x in no])), 6),
                "delta_net_mean": round(float(np.mean([x["delta_net_success"]["mean"] for x in no])), 6),
                "delta_net_neg_ci": sum(1 for x in no if x["delta_net_success"]["ci95"][1] < 0),
                "own_coll_mean": round(float(np.mean([x["own_collision"] for x in no])), 6),
                "donor_coll_mean": round(float(np.mean([x["donor_collision"] for x in no])), 6),
                "own_open_mean": round(float(np.mean([x["own_open_passage"] for x in no])), 6),
                "donor_open_mean": round(float(np.mean([x["donor_open_passage"] for x in no])), 6),
                "per_seed": nav_opp_ps,
            },
            "nav_opp_pixel": {"per_seed": nav_pix_ps},
            "natural_recurrence": {
                "n_tested_total": sum(x["n_tested"] for x in rp),
                "n_initial_error_total": sum(x["n_initial_error"] for x in rp),
                "n_corrected_total": sum(x["n_corrected"] for x in rp),
                "n_recurred_h8_total": sum(x["n_recurred_h8"] for x in rp),
                "n_recurred_and_exec_fail_total": sum(x["n_recurred_and_exec_fail"] for x in rp),
                "cond_rec_h8_pooled": round(sum(x["n_recurred_h8"] for x in rp) / max(1, sum(x["n_corrected"] for x in rp)), 6),
                "uncond_rec_h8_mean": round(float(np.mean([x["uncond_rec_h8"]["mean"] for x in rp])), 6),
                "uncond_rec_lo_gt_5pp": sum(1 for x in rp if x["uncond_rec_h8"]["ci95"][0] > 0.05),
                "uncond_rec_hi_lt_10pp": sum(1 for x in rp if x["uncond_rec_h8"]["ci95"][1] < 0.10),
                "per_seed": rec_ps,
            },
        }

    # Primary paired head-to-head: transformer-l0gate minus transformer-tagged-redark (if both present)
    paired = {}
    if "transformer-l0gate" in models_out and "transformer-tagged-redark" in models_out:
        rec_diffs, nav_diffs = {}, {}
        for s in seeds:
            ra = _read_jsonl(run_dir / f"natural_recurrence/transformer-tagged-redark__s{s}.jsonl")
            rb = _read_jsonl(run_dir / f"natural_recurrence/transformer-l0gate__s{s}.jsonl")
            rec_diffs[str(s)] = _boot_ci(
                np.array([int(b["recurred_any_h8"]) - int(a["recurred_any_h8"]) for a, b in zip(ra, rb)], dtype=np.float64),
                seed=s + 400,
            )
            na_rows = _read_jsonl(run_dir / f"executed_nav/transformer-tagged-redark__s{s}.jsonl")
            nb_rows = _read_jsonl(run_dir / f"executed_nav/transformer-l0gate__s{s}.jsonl")
            ao = [r for r in na_rows if r["mode"] == "latent" and r["condition"] == "own"]
            ad = [r for r in na_rows if r["mode"] == "latent" and r["condition"] == "donor"]
            bo = [r for r in nb_rows if r["mode"] == "latent" and r["condition"] == "own"]
            bd = [r for r in nb_rows if r["mode"] == "latent" and r["condition"] == "donor"]
            gain = np.array(
                [(int(d2["net_success"]) - int(o2["net_success"])) - (int(d1["net_success"]) - int(o1["net_success"]))
                 for o1, d1, o2, d2 in zip(ao, ad, bo, bd)],
                dtype=np.float64,
            )
            nav_diffs[str(s)] = _boot_ci(gain, seed=s + 500)

        paired["l0gate_minus_tagged_redark"] = {
            "uncond_rec_delta_mean": round(float(np.mean([rec_diffs[str(s)]["mean"] for s in seeds])), 6),
            "uncond_rec_neg_ci": sum(1 for s in seeds if rec_diffs[str(s)]["ci95"][1] < 0),
            "nav_all_mitigation_gain_mean": round(float(np.mean([nav_diffs[str(s)]["mean"] for s in seeds])), 6),
            "nav_all_mitigation_pos_ci": sum(1 for s in seeds if nav_diffs[str(s)]["ci95"][0] > 0),
            "per_seed_rec_delta": rec_diffs,
            "per_seed_nav_gain": nav_diffs,
        }

    # Formal preregistered decision evaluation (for full 5-seed cohorts)
    decision = {}
    if "transformer-l0gate" in models_out and "transformer-tagged-redark" in models_out:
        req = max(1, len(seeds) - 1) if len(seeds) >= 5 else len(seeds)
        mr = models_out["transformer-tagged-redark"]
        mg = models_out["transformer-l0gate"]
        pr = paired["l0gate_minus_tagged_redark"]
        decision = {
            "seeds_required": req,
            "ep1_baseline_harm_pass": bool(
                mr["natural_recurrence"]["uncond_rec_h8_mean"] >= 0.08
                and mr["natural_recurrence"]["uncond_rec_lo_gt_5pp"] >= req
            ),
            "ep1_gate_mitigation_pass": bool(
                mg["natural_recurrence"]["uncond_rec_h8_mean"] <= 0.08
                and mg["natural_recurrence"]["uncond_rec_hi_lt_10pp"] >= req
                and pr["uncond_rec_delta_mean"] <= -0.05
                and pr["uncond_rec_neg_ci"] >= req
            ),
            "ep2_baseline_harm_pass": bool(
                mr["nav_all"]["delta_net_mean"] <= -0.05
                and mr["nav_all"]["delta_net_neg_ci"] >= req
            ),
            "ep2_gate_mitigation_pass": bool(
                mg["nav_all"]["delta_net_mean"] >= -0.03
                and mg["nav_all"]["delta_net_above_neg5pp"] >= req
                and mg["nav_all"]["own_net_mean"] >= 0.80
                and pr["nav_all_mitigation_gain_mean"] >= 0.04
                and pr["nav_all_mitigation_pos_ci"] >= req
            ),
        }

    return {
        "cohort": manifest["cohort"],
        "seeds": seeds,
        "n_single": manifest["n_single"],
        "n_pairs": manifest["n_pairs"],
        "degenerate_controls": manifest["degenerate_controls"],
        "models": models_out,
        "paired": paired,
        "decision": decision,
    }


def evaluate_two_cohort_agreement(table_a: dict, table_b: dict) -> dict:
    da, db = table_a.get("decision", {}), table_b.get("decision", {})
    keys = ("ep1_baseline_harm_pass", "ep1_gate_mitigation_pass", "ep2_baseline_harm_pass", "ep2_gate_mitigation_pass")
    agreed = {k: bool(da.get(k) and db.get(k)) for k in keys}
    return {
        "cohort_A": da,
        "cohort_B": db,
        "both_cohorts_agreed": agreed,
        "overall_status": "CONFIRMED" if all(agreed.values()) else "UNREPLICATED_OR_INCONCLUSIVE",
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--run-dir-b", type=Path, default=None, help="Optional Cohort B run directory for two-cohort agreement.")
    ap.add_argument("--verify-against", type=Path, default=None, help="Assert exact JSON match against saved primary_table.json.")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    table_a = compute_cohort_table(args.run_dir)
    if args.verify_against is not None:
        saved = json.loads(args.verify_against.read_text(encoding="utf-8"))
        if table_a != saved:
            raise AssertionError(f"Reproduced table differs from {args.verify_against}!")
        print(f"EXACT MATCH verified from raw JSONL rows (zero weights/PyTorch) against {args.verify_against}")

    out_payload = table_a
    if args.run_dir_b is not None:
        table_b = compute_cohort_table(args.run_dir_b)
        out_payload = {
            "cohort_A": table_a,
            "cohort_B": table_b,
            "agreement": evaluate_two_cohort_agreement(table_a, table_b),
        }

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(out_payload, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote reproduced table to {args.out}")
    else:
        print(json.dumps(out_payload["decision"] if "decision" in out_payload else out_payload["agreement"], indent=2))


if __name__ == "__main__":
    main()
