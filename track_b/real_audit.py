"""Strictly local, anonymized audit of real-world recordings for Track B.

Audits local availability, deduplication, command semantics, earlier-only episode ordering,
starts/timestamps, and prediction-only scores on:
  1. Local handback-28dec SO-100 / SO-101 real articulated arm recordings (read-only from zip)
  2. Local handback-28dec MIT real planar pushing recordings (read-only from zip)
  3. Local sandbox/samples/*.webm single-shot tabletop/physics videos

PRIVACY & HYGIENE:
  - Recording/uploader names are NEVER emitted into outputs, logs, or reports.
  - Setup/episode identifiers are hashed or reported strictly as aggregate counts / stratified summaries.
  - Real and simulated denominators are kept completely separate.
  - Missing matched-alternative real tabletop recordings are explicitly marked UNAVAILABLE with a capture protocol.
"""
from __future__ import annotations

import hashlib
import json
import lzma
import os
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

HANDBACK_ZIP = Path(os.environ.get("AFTERIMAGE_RECORDINGS_ZIP", "outputs/handback-28dec/afterimage-handback-28dec.zip"))
SAMPLES_DIR = Path(__file__).resolve().parents[1] / "sandbox" / "samples"


def _parse_so100_episode_key(ep_str: str) -> tuple[str, int | None, int | None]:
    """Extract (recording_prefix_hash, episode_int, start_frame_int) without exposing any recording name."""
    parts = ep_str.rsplit(" ", 2)
    if len(parts) == 3 and parts[1].isdigit() and parts[2].isdigit():
        pref_h = hashlib.sha256(parts[0].encode("utf-8")).hexdigest()[:10]
        return pref_h, int(parts[1]), int(parts[2])
    parts2 = ep_str.rsplit(" ", 1)
    if len(parts2) == 2 and parts2[1].isdigit():
        pref_h = hashlib.sha256(parts2[0].encode("utf-8")).hexdigest()[:10]
        return pref_h, int(parts2[1]), 0
    return hashlib.sha256(ep_str.encode("utf-8")).hexdigest()[:10], None, None


def _generation_bucket(setup_str: str) -> str:
    prefix = setup_str.split("/", 1)[0].strip().lower() if "/" in setup_str else "unknown"
    if prefix in ("so100", "so-100"):
        return "so100"
    if prefix in ("so101", "so-101"):
        return "so101"
    if prefix in ("?", "", "unknown"):
        return "unlabeled_prefix"
    return f"other_{hashlib.sha256(prefix.encode()).hexdigest()[:6]}"


def is_strictly_earlier_clip(
    demo_pref: str,
    demo_ep: int | None,
    demo_end_frame: int | None,
    query_pref: str,
    query_ep: int | None,
    query_start_frame: int | None,
) -> tuple[bool, str]:
    """Enforce strict chronological ordering: same recording AND demo clip end strictly before query start.

    Returns (passed_strict_causal, category):
      - ('strict_earlier_episode'): same recording, demo_ep < query_ep (end strictly before query start)
      - ('strict_earlier_same_ep'): same recording, demo_ep == query_ep AND known demo_end_frame <= query_start_frame
      - ('same_ep_end_unknown'): same recording, demo_ep == query_ep but clip end frame is unavailable (unsupported)
      - ('non_earlier_same_rec'): same recording, demo starts at or after query
      - ('cross_recording_unverified'): different recording prefix (unsupported chronology; does NOT prove future leakage)
      - ('unorderable'): missing numeric episode index
    """
    if demo_ep is None or query_ep is None:
        return False, "unorderable"
    if demo_pref != query_pref:
        return False, "cross_recording_unverified"
    if demo_ep < query_ep:
        return True, "strict_earlier_episode"
    if demo_ep == query_ep:
        if demo_end_frame is not None and query_start_frame is not None and demo_end_frame <= query_start_frame:
            return True, "strict_earlier_same_ep"
        return False, "same_ep_end_unknown"
    return False, "non_earlier_same_rec"


def _audit_so100(zf: zipfile.ZipFile) -> dict[str, Any]:
    manifest = json.loads(lzma.decompress(zf.read("handback-28dec/results/so100/manifest.json.xz")))
    rows = json.loads(lzma.decompress(zf.read("handback-28dec/results/so100/rows.json.xz")))
    summary = json.loads(zf.read("handback-28dec/results/so100/summary.json"))

    episodes = manifest["episodes"]
    gen_counts = Counter(_generation_bucket(ep["setup"]) for ep in episodes)
    setup_counts = Counter(ep["setup"] for ep in episodes)

    # Deduplication & strict causal chronology audit (demo clip end strictly before query start!)
    seen_queries = set()
    dup_queries = 0
    strictly_earlier_ep_queries: set[tuple[str, str]] = set()
    same_ep_unverified_end_queries: set[tuple[str, str]] = set()
    non_earlier_same_rec_queries: set[tuple[str, str]] = set()
    cross_rec_queries: set[tuple[str, str]] = set()
    unorderable_queries = 0
    same_recording_demo_all = 0
    total_demo_links = 0
    strict_earlier_ep_links = 0

    for ep in episodes:
        qkey = (ep["setup"], ep["query"])
        if qkey in seen_queries:
            dup_queries += 1
        seen_queries.add(qkey)

        q_pref, q_ep, q_fr = _parse_so100_episode_key(ep["query"])
        demos = ep.get("demos", [])[:3]  # 3-shot window
        if q_ep is None or not demos:
            unorderable_queries += 1
            continue
        cats = []
        for d in demos:
            d_pref, d_ep, _d_start_fr = _parse_so100_episode_key(d)
            total_demo_links += 1
            # Manifest stores clip start frame only, NOT clip end frame (demo_end_frame=None)!
            ok, cat = is_strictly_earlier_clip(d_pref, d_ep, None, q_pref, q_ep, q_fr)
            if ok:
                strict_earlier_ep_links += 1
            cats.append(cat)

        if all(c != "cross_recording_unverified" for c in cats):
            same_recording_demo_all += 1

        if all(c in ("strict_earlier_episode", "strict_earlier_same_ep") for c in cats):
            strictly_earlier_ep_queries.add(qkey)
        elif any(c == "cross_recording_unverified" for c in cats):
            cross_rec_queries.add(qkey)
        elif any(c == "non_earlier_same_rec" for c in cats):
            non_earlier_same_rec_queries.add(qkey)
        else:
            same_ep_unverified_end_queries.add(qkey)

    # Re-aggregate prediction-only metrics strictly on strictly-earlier-episode vs unsupported subsets (split='mix')
    # NOTE: Field 10 (r[9]) in original rows.json.xz is predictive spread (NOT planning regret); arm regret is unavailable.
    buckets: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    gen_buckets: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    spread_non_null = 0
    total_mix_rows = 0

    for r in rows:
        split, setup, query, shot, method, end_err, way_err, _sh, _tu, pred_spread = r
        if split != "mix":
            continue
        total_mix_rows += 1
        if pred_spread is not None:
            spread_non_null += 1
        if method not in ("nominal", "fitted", "corrected", "process") or shot not in ("0", "1", "3", "3 other thing"):
            continue
        qkey = (setup, query)
        if qkey in strictly_earlier_ep_queries:
            tag = "strictly_earlier_episode_only"
        elif qkey in same_ep_unverified_end_queries:
            tag = "same_episode_clip_end_unverified"
        else:
            tag = "non_earlier_or_cross_rec"
        buckets[tag][f"{method}@{shot}"].append(float(end_err))
        if tag == "strictly_earlier_episode_only":
            gb = _generation_bucket(setup)
            gen_buckets[gb][f"{method}@{shot}"].append(float(end_err))

    def _agg(d: dict[str, list[float]]) -> dict[str, Any]:
        out = {}
        for k, vals in sorted(d.items()):
            arr = np.asarray(vals, dtype=np.float64)
            out[k] = {
                "n_queries": int(len(arr)),
                "end_median_deg": round(float(np.median(arr)), 4),
                "end_mean_deg": round(float(np.mean(arr)), 4),
            }
        return out

    return {
        "available": True,
        "evaluation_mode": "prediction_only (arm planning regret is unavailable; field 10 in rows.json.xz is predictive spread)",
        "unit": summary.get("unit", "degrees"),
        "manifest_digest": manifest.get("digest"),
        "data_digest": manifest.get("data"),
        "total_setups": len(setup_counts),
        "total_queries": len(episodes),
        "duplicate_queries": dup_queries,
        "generation_stratification_queries": dict(gen_counts),
        "causal_ordering_audit": {
            "strictly_earlier_completed_episode_3shot_queries": len(strictly_earlier_ep_queries),
            "same_episode_unverified_clip_end_queries": len(same_ep_unverified_end_queries),
            "non_earlier_same_recording_queries": len(non_earlier_same_rec_queries),
            "cross_recording_unverified_queries": len(cross_rec_queries),
            "unorderable_queries": unorderable_queries,
            "same_recording_3shot_queries": same_recording_demo_all,
            "strict_earlier_episode_demo_fraction": round(strict_earlier_ep_links / max(1, total_demo_links), 4),
            "field10_predictive_spread_non_null_rows": spread_non_null,
            "arm_planning_regret_available": False,
            "total_mix_rows": total_mix_rows,
            "chronology_note": (
                "Manifest stores clip start frame only, not clip end frame. Only strictly earlier episode indices "
                "(d_ep < q_ep within the same recording) guarantee clip end precedes query start. Same-episode and "
                "cross-recording pairs are kept separate as unsupported for strict chronology (not proof of future leakage)."
            ),
        },
        "command_semantics": "Joint-angle command targets vs observed joint-angle endpoints (degrees); open-loop replay/prediction without counterfactual execution.",
        "prediction_scores_strictly_earlier_episode": _agg(buckets["strictly_earlier_episode_only"]),
        "prediction_scores_same_ep_unverified_end": _agg(buckets["same_episode_clip_end_unverified"]),
        "prediction_scores_non_earlier_or_cross_rec": _agg(buckets["non_earlier_or_cross_rec"]),
        "prediction_scores_strictly_earlier_by_generation": {gb: _agg(v) for gb, v in sorted(gen_buckets.items())},
        "privacy_note": "Zero uploader, setup, or raw recording filenames retained in this audit.",
    }


def _audit_pushing(zf: zipfile.ZipFile) -> dict[str, Any]:
    manifest = json.loads(lzma.decompress(zf.read("handback-28dec/results/pushing/manifest.json.xz")))
    rows = json.loads(lzma.decompress(zf.read("handback-28dec/results/pushing/rows.json.xz")))
    summary = json.loads(zf.read("handback-28dec/results/pushing/summary.json"))

    episodes = manifest["episodes"]
    seen_q = set()
    dup_q = 0
    for ep in episodes:
        qk = (ep["setup"], ep["query"])
        if qk in seen_q:
            dup_q += 1
        seen_q.add(qk)

    # IMPORTANT SCHEMA FIX: Field 10 (r[9]) in original rows.json.xz is predictive spread (mm),
    # NOT planning regret! True offline planning regret comes from summary.json['result']['mix'][shot][method]['regret'].
    scores: dict[str, dict[str, list[float]]] = defaultdict(lambda: {"end": [], "way": [], "pred_spread": []})
    for r in rows:
        split, _setup, _query, shot, method, end_err, way_err, _sh, _tu, pred_spread = r
        if split != "mix":
            continue
        if method not in ("nominal", "fitted", "corrected", "process"):
            continue
        key = f"{method}@{shot}"
        scores[key]["end"].append(float(end_err))
        scores[key]["way"].append(float(way_err))
        if pred_spread is not None:
            scores[key]["pred_spread"].append(float(pred_spread))

    sum_mix = summary.get("result", {}).get("mix", {})
    agg = {}
    for k, vals in sorted(scores.items()):
        method, shot = k.split("@", 1)
        e = np.asarray(vals["end"], dtype=np.float64)
        w = np.asarray(vals["way"], dtype=np.float64)
        sp = np.asarray(vals["pred_spread"], dtype=np.float64)
        true_regret = sum_mix.get(shot, {}).get(method, {}).get("regret")
        agg[k] = {
            "n_trials": int(len(e)),
            "end_median_mm": round(float(np.median(e)), 3),
            "end_mean_mm": round(float(np.mean(e)), 3),
            "way_mean_mm": round(float(np.mean(w)), 3),
            "predicted_spread_mean_mm": round(float(np.mean(sp)), 3) if len(sp) else None,
            "planning_regret_mm": round(float(true_regret), 5) if true_regret is not None else None,
        }

    return {
        "available": True,
        "evaluation_mode": "real_planar_pushing_prediction_and_summary_planning_regret (20 surface/shape setups, 800 trials; MIT planar pushing)",
        "schema_note": "Field 10 of rows.json.xz is predictive spread (mm); true planning regret is read from summary.json['result']['mix'].",
        "unit": summary.get("unit", "mm"),
        "manifest_digest": manifest.get("digest"),
        "data_digest": manifest.get("data"),
        "total_setups": len(manifest.get("setups", [])),
        "total_trials": len(episodes),
        "duplicate_trials": dup_q,
        "command_semantics": "Pre-contact planar pusher sweep (surface, object shape, angle, velocity, offset); offline candidate pool enables planning regret calculation from summary.json.",
        "mix_split_scores": agg,
    }


def _audit_fixed_camera_tabletop() -> dict[str, Any]:
    files = sorted(os.listdir(SAMPLES_DIR)) if SAMPLES_DIR.is_dir() else []
    webm_count = sum(1 for f in files if f.lower().endswith(".webm"))
    return {
        "available": False,
        "status": "UNAVAILABLE_FOR_COUNTERFACTUAL_REVISION",
        "local_single_shot_video_count": webm_count,
        "reason": (
            "Local sandbox/samples contains only single-shot demonstration videos without matched executed "
            "counterfactual alternatives, calibrated camera homography cards, or repeated controlled launches "
            "under identical world geometry."
        ),
        "capture_protocol": {
            "camera_rig": "Rigidly tripod-mounted fixed overhead/oblique 60 fps camera (auto-exposure & EIS locked OFF) viewing a 1.5m x 1.0m tabletop with a printed 4-corner fiducial card of known metric dimensions.",
            "world_variants": "Minimum 8 distinct tabletop worlds (4 ordinary smooth table controls + 4 local anomaly worlds: felt rough patch, concealed bumper, tilted rubber mat, elevated rail).",
            "command_mechanism": "Repeatable mechanical spring/ramp launcher with 8 indexed discrete release notches (launch speed + yaw angle repeatable to <15 mm endpoint spread on ordinary table).",
            "per_world_recordings": "Record 3 fixed demonstration launches (notches D1..D3), 1 shared attempt (notch S1), and at least 8 executed evaluation launches (notches E1..E8 covering 2 world-frame target zones) with synchronized monotonic frame timestamps.",
            "grading_rule": "Score strictly offline after freezing forecasts on D1..D3 and revising on S1; never use E1..E8 trajectories during fitting or refresh gating.",
        },
    }


def run_real_audit() -> dict[str, Any]:
    out: dict[str, Any] = {
        "schema_version": "track_b_real_audit_v1",
        "separate_denominator_notice": "Real recording metrics are strictly separate from simulated Track B benchmarks.",
        "handback_archive_present": HANDBACK_ZIP.is_file(),
    }
    if HANDBACK_ZIP.is_file():
        with zipfile.ZipFile(HANDBACK_ZIP) as zf:
            out["real_arm_so100"] = _audit_so100(zf)
            out["real_planar_pushing"] = _audit_pushing(zf)
    else:
        out["real_arm_so100"] = {"available": False, "reason": "Local handback archive not present."}
        out["real_planar_pushing"] = {"available": False, "reason": "Local handback archive not present."}

    out["real_fixed_camera_tabletop"] = _audit_fixed_camera_tabletop()
    return out


if __name__ == "__main__":
    res = run_real_audit()
    out_path = Path("outputs_track_b_v2/v1_reconciliation/real_audit_v2.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved corrected anonymized real audit to {out_path}")
    so = res["real_arm_so100"]
    if so.get("available"):
        ca = so["causal_ordering_audit"]
        print(f"  SO-100: {so['total_setups']} setups, {so['total_queries']} queries, dups={so['duplicate_queries']}")
        print(f"  SO-100 strict-earlier-episode 3-shot: {ca['strictly_earlier_completed_episode_3shot_queries']} / {so['total_queries']} "
              f"(same_ep_unverified={ca['same_episode_unverified_clip_end_queries']}, non_earlier_same_rec={ca['non_earlier_same_recording_queries']}, cross_rec={ca['cross_recording_unverified_queries']})")
        eo = so["prediction_scores_strictly_earlier_episode"]
        print("  SO-100 strict-earlier corrected@0 vs @3 vs @3_other:",
              eo.get("corrected@0", {}).get("end_median_deg"), "->",
              eo.get("corrected@3", {}).get("end_median_deg"), "vs wrong-world:",
              eo.get("corrected@3 other thing", {}).get("end_median_deg"))
    pu = res["real_planar_pushing"]
    if pu.get("available"):
        print(f"  Pushing: {pu['total_setups']} setups, {pu['total_trials']} trials, dups={pu['duplicate_trials']}")
        ms = pu["mix_split_scores"]
        print("  Pushing corrected@0 vs @3 -> end_median / spread / true_planning_regret:",
              (ms.get("corrected@0", {}).get("end_median_mm"), ms.get("corrected@0", {}).get("predicted_spread_mean_mm"), ms.get("corrected@0", {}).get("planning_regret_mm")),
              "->",
              (ms.get("corrected@3", {}).get("end_median_mm"), ms.get("corrected@3", {}).get("predicted_spread_mean_mm"), ms.get("corrected@3", {}).get("planning_regret_mm")))
    print(f"  Fixed-camera tabletop: {res['real_fixed_camera_tabletop']['status']}")
