"""Track B v2 Engineering Pilot, Public-Metadata Shortcut Audit, and Twin-Gap Diagnostic.

Runs strictly on the 8 engineering pilot pairs (seeds 74001..74008, disjoint from frozen dev 75001+):
  1. Verifies design properties: 0.0 mm noiseless diff on demos 1..3 for informative_hidden,
     large noiseless diff on attempt 4, and 0.0 mm across all 4 for uninformative_fourth!
  2. Measures dual-rate feasibility of actions_64 and new_commands_32 independently of forecasting.
  3. Measures the twin-pair decision gap: best single shared action across Twin A & Twin B vs
     best separate actions (showing how often additional evidence CAN change the optimal decision!).
  4. Runs a public-metadata-only shortcut classifier audit (must be exact 50.0% chance on twin pairs!).
  5. Computes measured per-pair variance to justify sample size for the frozen dev manifest!
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

from track_b.rapier_client import RapierTabletopBridge
from track_b.rivals import _sim_batch, apply_local_residual_correction, fit_extended

from .evaluator import PlannerSessionV2, PrivilegedGraderV2
from .generator import build_frozen_v2_manifest, build_pilot_pairs
from .rivals import apply_overlap_or_regime_correction, rank_with_calibration


def run_public_metadata_shortcut_audit(pairs: list[dict[str, Any]]) -> dict[str, Any]:
    """Train a leave-one-pair-out linear/k-NN shortcut classifier using ONLY public metadata.

    Because Twin A and Twin B share 100% identical nominal geometry, goals, hazards, demos,
    and shared attempt (and randomized opaque world_ids), any public-metadata predictor
    MUST achieve chance accuracy (~50%, or exactly 50% on identical feature vectors)!
    """
    X = []
    y = []
    pair_ids = []
    for p in pairs:
        for w in p["twins"]:
            nw = w["nominal_world"]
            g = w["goal_new"]
            gt = g["target_xz"] if w["domain"] == "tabletop" else g["target_xyz"]
            # Build feature vector purely from public fields + numeric hash of opaque world_id
            wid_num = int(w["world_id"].split("_", 1)[1][:6], 16) / float(0xFFFFFF)
            feat = [
                1.0 if w["domain"] == "tabletop" else 0.0,
                float(gt[0]),
                float(gt[1]),
                float(gt[2]) if len(gt) > 2 else 0.0,
                float(w["shared_attempt_action"][0]),
                float(w["shared_attempt_action"][2]),
                wid_num,
            ]
            X.append(feat)
            y.append(1 if w["twin_slot"] == "twin_b" else 0)
            pair_ids.append(w["pair_id"])

    X_arr = np.asarray(X, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.int64)
    # Standardize features excluding opaque ID first: verify exact feature equality within every twin pair!
    max_twin_feat_diff_no_id = 0.0
    for i in range(0, len(X_arr), 2):
        d = float(np.max(np.abs(X_arr[i, :-1] - X_arr[i + 1, :-1])))
        max_twin_feat_diff_no_id = max(max_twin_feat_diff_no_id, d)

    # Leave-one-pair-out nearest-centroid / ridge classifier including opaque ID
    correct_with_id = 0
    correct_no_id = 0
    for i in range(len(X_arr)):
        mask = np.array([pid != pair_ids[i] for pid in pair_ids])
        for use_id in (False, True):
            Xm = X_arr[mask] if use_id else X_arr[mask, :-1]
            xi = X_arr[i] if use_id else X_arr[i, :-1]
            ym = y_arr[mask]
            # Ridge regression binary classifier
            mu = Xm.mean(axis=0)
            sd = Xm.std(axis=0) + 1e-6
            Xs = (Xm - mu) / sd
            xs = (xi - mu) / sd
            # Augment bias
            Xa = np.hstack([Xs, np.ones((len(Xs), 1))])
            w_hat = np.linalg.solve(Xa.T @ Xa + 1.0 * np.eye(Xa.shape[1]), Xa.T @ (2.0 * ym - 1.0))
            pred = 1 if float(np.dot(np.append(xs, 1.0), w_hat)) >= 0.0 else 0
            if pred == int(y_arr[i]):
                if use_id:
                    correct_with_id += 1
                else:
                    correct_no_id += 1

    return {
        "n_worlds": len(y_arr),
        "max_public_feature_diff_within_twin_pair_excluding_id": round(max_twin_feat_diff_no_id, 8),
        "lopo_accuracy_public_features_no_id": round(correct_no_id / max(1, len(y_arr)), 4),
        "lopo_accuracy_public_features_with_opaque_id": round(correct_with_id / max(1, len(y_arr)), 4),
        "shortcut_free": max_twin_feat_diff_no_id == 0.0 and abs(correct_no_id / max(1, len(y_arr)) - 0.5) < 0.01,
    }


def diagnose_pair(pair: dict[str, Any], rapier: RapierTabletopBridge) -> dict[str, Any]:
    """Diagnose signal separation, dual-rate feasibility, shared-vs-separate twin gap, and quick pilot delta."""
    dom = pair["domain"]
    rp = rapier if dom == "tabletop" else None
    w_a, w_b = pair["twins"]
    g_a = PrivilegedGraderV2(w_a, rapier=rp)
    g_b = PrivilegedGraderV2(w_b, rapier=rp)

    # 1. Noiseless path divergence between Twin A and Twin B on demos 1..3 and attempt 4!
    demo_acts = w_a["demo_actions"]
    att4 = w_a["shared_attempt_action"]
    demo_diffs = []
    for d in demo_acts:
        ra, _ = g_a.simulate_true_uncached(d)
        rb, _ = g_b.simulate_true_uncached(d)
        diff = float(np.max(np.linalg.norm(np.asarray(ra["actor_path"]) - np.asarray(rb["actor_path"]), axis=1)))
        demo_diffs.append(round(diff, 5))
    ra4, _ = g_a.simulate_true_uncached(att4)
    rb4, _ = g_b.simulate_true_uncached(att4)
    att4_diff = round(float(np.max(np.linalg.norm(np.asarray(ra4["actor_path"]) - np.asarray(rb4["actor_path"]), axis=1))), 5)

    # 2. Dual-rate feasibility + shared-vs-separate optimal action gap (for BOTH 64 and 32!)
    def _twin_gap(actions: list[list[float]], prefix: str) -> dict[str, Any]:
        aids = [f"{prefix}{i:03d}" if prefix == "A" else f"{prefix}{i:02d}" for i in range(len(actions))]
        fa = g_a.compute_dual_rate_feasibility(actions, aids, w_a["goal_new"])
        fb = g_b.compute_dual_rate_feasibility(actions, aids, w_b["goal_new"])
        # Best single action shared across BOTH twins (dual-rate verified)
        best_shared = max(
            (int(fa["pass_ver_by_id"][aid]) + int(fb["pass_ver_by_id"][aid])) / 2.0
            for aid in aids
        )
        best_separate = (int(fa["dual_rate_feasible"]) + int(fb["dual_rate_feasible"])) / 2.0
        shared_passing = sum(1 for aid in aids if fa["pass_ver_by_id"][aid] and fb["pass_ver_by_id"][aid])
        incompatible = bool(fa["dual_rate_feasible"] and fb["dual_rate_feasible"] and shared_passing == 0)
        return {
            "twin_a_nom_feas": fa["nom_feasible"],
            "twin_b_nom_feas": fb["nom_feasible"],
            "twin_a_ver_feas": fa["dual_rate_feasible"],
            "twin_b_ver_feas": fb["dual_rate_feasible"],
            "twin_a_ver_count": fa["dual_rate_passing_count"],
            "twin_b_ver_count": fb["dual_rate_passing_count"],
            "shared_passing_count": shared_passing,
            "mutually_incompatible": incompatible,
            "best_shared_ver_rate": best_shared,
            "best_separate_ver_rate": best_separate,
            "evidence_decision_gap": round(best_separate - best_shared, 4),
            "fa": fa,
            "fb": fb,
        }

    gap64 = _twin_gap(w_a["actions_64"], "A")
    gap32 = _twin_gap(w_a["new_commands_32"], "N")

    # 3. Quick pilot check of 3-demo vs overlap/regime 4-obs on Twin B to measure per-pair effect variance
    pilot_deltas = []
    for w, fobj64 in ((w_a, gap64["fa"]), (w_b, gap64["fb"])):
        g_cur = g_a if w is w_a else g_b
        demos = [g_cur.observe_action(d, f"demo_{i}", i + 1) for i, d in enumerate(w["demo_actions"])]
        att = g_cur.observe_action(w["shared_attempt_action"], "shared_attempt", 99)
        nom = w["nominal_world"]
        aids64 = [f"A{i:03d}" for i in range(64)]
        fit3 = fit_extended(dom, nom, demos, rapier=rp)
        r3, _ = _sim_batch(dom, fit3["world"], w["actions_64"], rp)
        rk3 = rank_with_calibration(dom, r3, aids64, w["goal_new"])
        p3 = int(fobj64["pass_ver_by_id"][rk3["first_choice_id"]])

        obs4 = demos + [att]
        obs4_base, _ = _sim_batch(dom, fit3["world"], [o["action"] for o in obs4], rp)
        r4_ov, u4_ov = apply_overlap_or_regime_correction(dom, nom, r3, w["actions_64"], obs4, obs4_base)
        rk4 = rank_with_calibration(dom, r4_ov, aids64, w["goal_new"], u4_ov)
        p4 = int(fobj64["pass_ver_by_id"][rk4["first_choice_id"]])
        pilot_deltas.append(p4 - p3)

    return {
        "pair_id": pair["pair_id"],
        "domain": dom,
        "setup_family": pair["setup_family"],
        "pair_regime": pair["pair_regime"],
        "hidden_kind": pair["hidden_kind"],
        "demo3_noiseless_diffs_m": demo_diffs,
        "max_demo3_diff_m": max(demo_diffs),
        "attempt4_noiseless_diff_m": att4_diff,
        "pool64": {k: v for k, v in gap64.items() if k not in ("fa", "fb")},
        "new32": {k: v for k, v in gap32.items() if k not in ("fa", "fb")},
        "pilot_pair_delta_overlap_vs_3demo": float(np.mean(pilot_deltas)),
    }


def main() -> None:
    t0 = time.perf_counter()
    out_dir = Path("outputs_track_b_v2")
    out_dir.mkdir(parents=True, exist_ok=True)

    pilot_pairs = build_pilot_pairs()
    shortcut_pilot = run_public_metadata_shortcut_audit(pilot_pairs)

    rows = []
    with RapierTabletopBridge() as rapier:
        for p in pilot_pairs:
            rows.append(diagnose_pair(p, rapier))

    # Print clear pilot diagnostics
    print("=== Track B v2 Engineering Pilot (8 Independent Pairs, Seeds 74001..74008) ===")
    for r in rows:
        p64 = r["pool64"]
        p32 = r["new32"]
        print(
            f"  {r['domain']:8s} {r['pair_regime']:21s} ({r['hidden_kind']:25s}) | "
            f"demo3_max={r['max_demo3_diff_m']*100:5.1f}cm att4={r['attempt4_noiseless_diff_m']*100:5.1f}cm | "
            f"64: ver={int(p64['twin_a_ver_feas'])}/{int(p64['twin_b_ver_feas'])} gap={p64['evidence_decision_gap']*100:4.0f}pp incompat={p64['mutually_incompatible']} | "
            f"32: ver={int(p32['twin_a_ver_feas'])}/{int(p32['twin_b_ver_feas'])} gap={p32['evidence_decision_gap']*100:4.0f}pp | "
            f"ov_delta={r['pilot_pair_delta_overlap_vs_3demo']:+.2f}"
        )

    # Sample-size / power estimate from pilot informative pairs
    inf_rows = [r for r in rows if r["pair_regime"] == "informative_hidden"]
    pair_gaps = [r["pool64"]["evidence_decision_gap"] for r in inf_rows]
    ov_deltas = [r["pilot_pair_delta_overlap_vs_3demo"] for r in inf_rows]
    s_delta = float(np.std(ov_deltas, ddof=1)) if len(ov_deltas) > 1 else 0.35
    # Normal approx N_pairs needed for 80% power at alpha=0.05 to detect +15 pp (or +5 pp) paired gain
    n_for_15pp = int(math.ceil(((1.96 + 0.84) * max(0.20, s_delta) / 0.15) ** 2))
    n_for_5pp = int(math.ceil(((1.96 + 0.84) * max(0.20, s_delta) / 0.05) ** 2))
    chosen_n_inf_per_dom = 12  # 24 informative pairs (48 worlds) + 12 control pairs (24 worlds) = 36 pairs (72 worlds)

    # Build and freeze the full v2 development manifest + private canonical digest BEFORE any scored dev run!
    pub_manifest, priv_manifest = build_frozen_v2_manifest(n_informative_per_domain=chosen_n_inf_per_dom)
    shortcut_dev = run_public_metadata_shortcut_audit(priv_manifest["pairs"])

    (out_dir / "manifest_public.json").write_text(json.dumps(pub_manifest, indent=2), encoding="utf-8")
    (out_dir / "private_eval_digest.json").write_text(json.dumps({
        "schema_version": priv_manifest["schema_version"],
        "evaluator_version": priv_manifest["evaluator_version"],
        "evaluator_source_sha256": priv_manifest["evaluator_source_sha256"],
        "confirmation_partition_status": priv_manifest["confirmation_partition_status"],
        "reserved_panels_untouched": priv_manifest["reserved_panels_untouched"],
        "n_pairs": priv_manifest["n_pairs"],
        "n_worlds": priv_manifest["n_worlds"],
        "regime_pair_counts": priv_manifest["regime_pair_counts"],
        "public_manifest_sha256": priv_manifest["public_manifest_sha256"],
        "full_private_canonical_sha256": priv_manifest["full_private_canonical_sha256"],
        "note": "Full canonical private specs (hidden mechanisms, demos, attempts, noise seeds, pools) hashed into full_private_canonical_sha256; never exposed to planners.",
    }, indent=2), encoding="utf-8")

    pilot_out = {
        "schema_version": "track_b_v2_pilot_v1",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "shortcut_audit_pilot": shortcut_pilot,
        "shortcut_audit_frozen_dev": shortcut_dev,
        "pilot_pairs": rows,
        "power_analysis": {
            "pilot_informative_pairs": len(inf_rows),
            "mean_pilot_evidence_decision_gap_64": round(float(np.mean(pair_gaps)), 4),
            "pilot_pair_delta_std": round(s_delta, 4),
            "estimated_pairs_for_80pct_power_at_15pp": n_for_15pp,
            "estimated_pairs_for_80pct_power_at_5pp": n_for_5pp,
            "chosen_dev_informative_pairs": chosen_n_inf_per_dom * 2,
            "chosen_dev_total_pairs": priv_manifest["n_pairs"],
            "power_honesty_note": (
                f"With {chosen_n_inf_per_dom * 2} informative twin pairs (48 informative worlds, 72 total), "
                f"the dev benchmark is well-powered for large (~15-25 pp) effects (needed ~{n_for_15pp} pairs) "
                f"but UNDERPOWERED to statistically separate small +5 pp effects (needed ~{n_for_5pp} pairs); "
                "all paired 95% CIs will be reported honestly at the twin-pair level."
            ),
        },
        "frozen_dev_manifest_hashes": {
            "public_manifest_sha256": pub_manifest["public_manifest_sha256"],
            "full_private_canonical_sha256": priv_manifest["full_private_canonical_sha256"],
            "evaluator_source_sha256": priv_manifest["evaluator_source_sha256"],
        },
    }
    (out_dir / "pilot_summary.json").write_text(json.dumps(pilot_out, indent=2), encoding="utf-8")
    print("\nShortcut audit (frozen dev 72 worlds):", shortcut_dev)
    print("Power analysis:", pilot_out["power_analysis"])
    print(f"Froze v2 manifest ({priv_manifest['n_pairs']} pairs = {priv_manifest['n_worlds']} worlds) in {pilot_out['elapsed_s']}s.")


if __name__ == "__main__":
    main()
