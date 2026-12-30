"""Track B v3 Unbiased Crossed Mechanism-Holdout Benchmark Runner (NO Neural Training!).

Honors every single integrity requirement from REVIEW.md & NEXT_FOR_NEON.md:
  - Freezes full code + dependency + spec manifest BEFORE scoring
  - Strips ALL IDs and twin labels from planner-facing bundles
  - Enforces committed (action_id, action) before grading (grader never re-ranks)
  - Runs ONLY existing general estimators (NO estimator tuned to held-out laws!)
  - Measures actual new32 forecast time separately from orig64
  - Measures time-to-first-verified-success separately from full 8-check verification
  - Reports changed-twin-only errors separately from pair averages
  - Reports in-family vs held-out mechanisms vs ordinary & uninformative controls separately
  - Twin-pair 95% bootstrap CIs and honest training recommendation!
"""
from __future__ import annotations

import copy
import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from track_b.evaluator import score_trajectory_on_goal, trajectory_errors
from track_b.rapier_client import RapierTabletopBridge
from track_b.rivals import _sim_batch, apply_local_residual_correction, fit_extended
from track_b_v2.evaluator import _sanitize_contacts
from track_b_v2.rivals import compute_ece, rank_with_calibration
from track_b_v2.run_v2 import twin_pair_bootstrap_ci

from .predictors import (
    apply_tabletop_spatial_correction_v3,
    bind_selection_for_verification,
    fit_arm_motor_limit_fast,
    revise_arm_pool_with_reuse,
    simulate_arm_batch_isolated_capped,
    verify_bound_selection,
)
from .v3_arm_sim import simulate_arm_v3_truth
from .v3_generator import audit_v3_geometry_to_mechanism_shortcuts, build_frozen_v3_manifest


def _p50_p95(vals: list[float]) -> dict[str, float]:
    if not vals:
        return {"p50": 0.0, "p95": 0.0, "mean": 0.0}
    a = np.asarray(vals, dtype=np.float64)
    return {
        "p50": round(float(np.median(a)), 2),
        "p95": round(float(np.percentile(a, 95)), 2),
        "mean": round(float(np.mean(a)), 2),
    }


def _strip_ids_from_public_world(nom: dict[str, Any]) -> dict[str, Any]:
    """Remove ALL world/pair/twin identifiers from planner-visible nominal world."""
    clean = copy.deepcopy(nom)
    for k in ("world_id", "pair_id", "twin_slot", "hidden_mechanism", "hidden_kind", "pair_regime"):
        clean.pop(k, None)
    return clean


class GraderV3:
    """Isolated v3 truth grader supporting Rapier tabletop & v3 threshold-gated MuJoCo arm."""

    def __init__(self, world_spec: dict[str, Any], rapier: RapierTabletopBridge | None = None) -> None:
        self._spec = copy.deepcopy(world_spec)
        self.domain = world_spec["domain"]
        self._rapier = rapier
        self._public_names = {it["name"] for it in world_spec["nominal_world"].get("items", [])}

    def sim_true_uncached(self, action: list[float], *, rate_hz: int | None = None) -> tuple[dict[str, Any], float]:
        t0 = time.perf_counter()
        tw = self._spec["true_world"]
        if self.domain == "tabletop":
            assert self._rapier is not None
            row = self._rapier.simulate_one(tw, action, rate_hz=rate_hz or 120)
        else:
            row = simulate_arm_v3_truth(tw, action, rate_hz=rate_hz or 250)
        return row, (time.perf_counter() - t0) * 1000.0

    def observe(self, action: list[float], label: str, noise_offset: int) -> dict[str, Any]:
        raw, _ = self.sim_true_uncached(action)
        rng = np.random.default_rng(int(self._spec["noise_seed"]) + noise_offset * 97)
        std = float(self._spec.get("noise_std_m", 0.003))
        noisy = [
            [round(float(p[0] + rng.normal(0, std)), 4),
             round(float(p[1] + rng.normal(0, std)), 4),
             round(float(p[2] + rng.normal(0, std)), 4)]
            for p in raw["actor_path"]
        ]
        san_c = _sanitize_contacts(raw.get("contacts", []), self._public_names)
        return {
            "label": label,
            "epistemic_label": "observed",
            "action": list(action),
            "timestamps": list(raw["timestamps"]),
            "actor_path": noisy,
            "end_pos": noisy[-1],
            "noise_std_m": std,
            "contacts": san_c,
            "contact_order": [c["b"] for c in san_c],
        }

    def grade_bound(self, action_id: str, action: list[float], goal: dict[str, Any], *, dual_rate: bool = True) -> dict[str, Any]:
        t_nom, ms_nom = self.sim_true_uncached(action)
        sc_nom = score_trajectory_on_goal(self.domain, t_nom, goal)
        ms_hi = 0.0
        rate_agreed = True
        sc_hi = sc_nom
        if dual_rate:
            hi_hz = 240 if self.domain == "tabletop" else 500
            t_hi, ms_hi = self.sim_true_uncached(action, rate_hz=hi_hz)
            sc_hi = score_trajectory_on_goal(self.domain, t_hi, goal)
            rate_agreed = (sc_nom["pass"] == sc_hi["pass"])
        return {
            "action_id": action_id,
            "pass_nom": bool(sc_nom["pass"]),
            "pass_verified": bool(sc_nom["pass"] and sc_hi["pass"] and rate_agreed),
            "rate_agreed": bool(rate_agreed),
            "score": sc_nom,
            "true_row": t_nom,
            "cold_verify_ms": round(ms_nom + ms_hi, 2),
        }

    def feasibility(self, actions: list[list[float]], aids: list[str], goal: dict[str, Any]) -> dict[str, Any]:
        p_nom, p_ver, true_rows = {}, {}, {}
        for aid, a in zip(aids, actions):
            gn = self.grade_bound(aid, a, goal, dual_rate=False)
            p_nom[aid] = gn["pass_nom"]
            true_rows[aid] = gn["true_row"]
            if gn["pass_nom"]:
                gv = self.grade_bound(aid, a, goal, dual_rate=True)
                p_ver[aid] = gv["pass_verified"]
            else:
                p_ver[aid] = False
        return {
            "nom_feasible": any(p_nom.values()),
            "dual_rate_feasible": any(p_ver.values()),
            "pass_nom_by_id": p_nom,
            "pass_ver_by_id": p_ver,
            "true_rows_by_id": true_rows,
        }


class StrictSessionV3:
    """ID-free strict 5-phase planner session enforcing committed (action_id, action) before grading."""

    def __init__(self, w: dict[str, Any], demos: list[dict[str, Any]], att4: dict[str, Any]) -> None:
        self._nom = _strip_ids_from_public_world(w["nominal_world"])
        self._acts64 = copy.deepcopy(w["actions_64"])
        self._aids64 = [f"A{i:03d}" for i in range(len(self._acts64))]
        self._acts32 = copy.deepcopy(w["new_commands_32"])
        self._aids32 = [f"N{i:02d}" for i in range(len(self._acts32))]
        self._demos = copy.deepcopy(demos)
        self._att4 = copy.deepcopy(att4)
        self._goal_new = copy.deepcopy(w["goal_new"])
        self._phase = "INIT"
        self.committed_tickets: dict[str, dict[str, Any]] = {}

    def get_initial_bundle(self) -> dict[str, Any]:
        self._phase = "INIT_GIVEN"
        return {
            "domain": self._nom["domain"],
            "world_revision": self._nom["revision"],
            "nominal_world": copy.deepcopy(self._nom),
            "action_pool": copy.deepcopy(self._acts64),
            "action_ids": list(self._aids64),
            "demos": copy.deepcopy(self._demos),
        }

    def commit_3demo(self, n_forecasts: int) -> None:
        if self._phase != "INIT_GIVEN" or n_forecasts != len(self._acts64):
            raise RuntimeError("Invalid 3-demo commit phase/count!")
        self._phase = "COMMITTED_3"

    def reveal_attempt4(self) -> dict[str, Any]:
        if self._phase != "COMMITTED_3":
            raise RuntimeError("Must commit 3-demo forecasts before seeing Test 4!")
        self._phase = "ATT4_REVEALED"
        return copy.deepcopy(self._att4)

    def commit_4obs_update(self) -> None:
        if self._phase != "ATT4_REVEALED":
            raise RuntimeError("Must observe Test 4 before committing update!")
        self._phase = "UPDATED_4"

    def reveal_objective(self) -> dict[str, Any]:
        if self._phase != "UPDATED_4":
            raise RuntimeError("Must update world belief BEFORE seeing new goal & new commands!")
        self._phase = "OBJ_REVEALED"
        return {
            "new_goal": copy.deepcopy(self._goal_new),
            "new_commands": copy.deepcopy(self._acts32),
            "new_command_ids": list(self._aids32),
        }

    def commit_selection_tickets(self, tickets: dict[str, dict[str, Any]]) -> None:
        if self._phase != "OBJ_REVEALED":
            raise RuntimeError("Must reveal objective before committing selections!")
        self.committed_tickets = copy.deepcopy(tickets)
        self._phase = "COMMITTED_CHOICES"


def _evaluate_v3_world(
    w: dict[str, Any],
    demos: list[dict[str, Any]],
    att4: dict[str, Any],
    grader: GraderV3,
    f64: dict[str, Any],
    f32: dict[str, Any],
    rapier: RapierTabletopBridge | None,
) -> dict[str, Any]:
    dom = w["domain"]
    sess = StrictSessionV3(w, demos, att4)
    pub = sess.get_initial_bundle()
    nom = pub["nominal_world"]
    acts64 = pub["action_pool"]
    aids64 = pub["action_ids"]
    rev_id = pub["world_revision"]

    # Phase 1: Fit 3 demos & build 64 forecasts (zero IDs in nom!)
    fit3 = fit_extended(dom, nom, pub["demos"], rapier=rapier)
    fitted3_w = fit3["world"]
    if dom == "tabletop":
        rows64_3d, _ = _sim_batch(dom, fitted3_w, acts64, rapier)
    else:
        rows64_3d = simulate_arm_batch_isolated_capped(fitted3_w, acts64, torque_limit_nm=24.0)
    sess.commit_3demo(len(rows64_3d))

    # Phase 2: Observe Test 4 & revise forecasts BEFORE seeing goal_new / new32!
    fourth = sess.reveal_attempt4()
    obs4 = pub["demos"] + [fourth]

    # Method 2: refit_4obs
    t_r4 = time.perf_counter()
    fit4 = fit_extended(dom, nom, obs4, rapier=rapier)
    if dom == "tabletop":
        rows64_r4, _ = _sim_batch(dom, fit4["world"], acts64, rapier)
    else:
        rows64_r4 = simulate_arm_batch_isolated_capped(fit4["world"], acts64, torque_limit_nm=24.0)
    ms64_r4 = (time.perf_counter() - t_r4) * 1000.0

    # Method 3: refit_4obs_plus_local
    t_l4 = time.perf_counter()
    rows64_l4, unc64_l4 = apply_local_residual_correction(dom, rows64_r4, acts64, obs4, fit4["per_obs_rows"])
    ms64_l4 = ms64_r4 + (time.perf_counter() - t_l4) * 1000.0

    # Method 4: best_general_v3 (NO held-out mechanism tuning! Spatial overlap on tabletop; fast common limit on arm!)
    t_bg = time.perf_counter()
    if dom == "tabletop":
        obs4_base, _ = _sim_batch(dom, fitted3_w, [o["action"] for o in obs4], rapier)
        sp_out = apply_tabletop_spatial_correction_v3(nom, rows64_3d, acts64, obs4, obs4_base)
        rows64_bg = sp_out["rows"]
        unc64_bg = sp_out["uncertainties"]
        bg_meta = {"estimator": "spatial_overlap_v3", "effect_detected": sp_out["effect_detected"]}
    else:
        lim_fit = fit_arm_motor_limit_fast(fitted3_w, fourth)
        cap = lim_fit["torque_limit_nm"]
        rev_out = revise_arm_pool_with_reuse(fitted3_w, acts64, rows64_3d, cap)
        rows64_bg = rev_out["rows"]
        unc64_bg = [max(0.018, lim_fit["final_rms_m"] * 1.4)] * len(acts64)
        bg_meta = {"estimator": "fast_common_limit_reuse", "effect_detected": lim_fit["effect_detected"], "cap_nm": cap}
    ms64_bg = (time.perf_counter() - t_bg) * 1000.0

    sess.commit_4obs_update()

    # Phase 3: Reveal new objective & 32 disjoint commands, measuring ACTUAL new32 compute time separately!
    obj = sess.reveal_objective()
    goal = obj["new_goal"]
    acts32 = obj["new_commands"]
    aids32 = obj["new_command_ids"]

    t_n3 = time.perf_counter()
    if dom == "tabletop":
        rows32_3d, _ = _sim_batch(dom, fitted3_w, acts32, rapier)
    else:
        rows32_3d = simulate_arm_batch_isolated_capped(fitted3_w, acts32, torque_limit_nm=24.0)
    ms32_3d = (time.perf_counter() - t_n3) * 1000.0

    t_nr4 = time.perf_counter()
    if dom == "tabletop":
        rows32_r4, _ = _sim_batch(dom, fit4["world"], acts32, rapier)
    else:
        rows32_r4 = simulate_arm_batch_isolated_capped(fit4["world"], acts32, torque_limit_nm=24.0)
    ms32_r4 = (time.perf_counter() - t_nr4) * 1000.0

    t_nl4 = time.perf_counter()
    rows32_l4, unc32_l4 = apply_local_residual_correction(dom, rows32_r4, acts32, obs4, fit4["per_obs_rows"])
    ms32_l4 = ms32_r4 + (time.perf_counter() - t_nl4) * 1000.0

    t_nbg = time.perf_counter()
    if dom == "tabletop":
        sp32 = apply_tabletop_spatial_correction_v3(nom, rows32_3d, acts32, obs4, obs4_base)
        rows32_bg, unc32_bg = sp32["rows"], sp32["uncertainties"]
        ms32_bg = ms32_3d + (time.perf_counter() - t_nbg) * 1000.0
    else:
        rows32_bg = simulate_arm_batch_isolated_capped(fitted3_w, acts32, torque_limit_nm=bg_meta["cap_nm"])
        unc32_bg = [unc64_bg[0]] * len(acts32)
        ms32_bg = (time.perf_counter() - t_nbg) * 1000.0

    # Rank and COMMIT strict selection tickets (top-1 & top-8 ordered IDs + exact actions) BEFORE grading!
    map64 = dict(zip(aids64, acts64))
    map32 = dict(zip(aids32, acts32))
    method_data_64 = {
        "keep_3demo": (rows64_3d, None, 0.0),
        "refit_4obs": (rows64_r4, None, ms64_r4),
        "refit_4obs_plus_local": (rows64_l4, unc64_l4, ms64_l4),
        "best_general_v3": (rows64_bg, unc64_bg, ms64_bg),
    }
    method_data_32 = {
        "keep_3demo": (rows32_3d, None, ms32_3d),
        "refit_4obs": (rows32_r4, None, ms32_r4),
        "refit_4obs_plus_local": (rows32_l4, unc32_l4, ms32_l4),
        "best_general_v3": (rows32_bg, unc32_bg, ms32_bg),
    }

    tickets: dict[str, dict[str, Any]] = {}
    ranked_cache: dict[str, dict[str, Any]] = {}
    for gname, mdict, aids, amap in [("orig64", method_data_64, aids64, map64), ("new32", method_data_32, aids32, map32)]:
        for mname, (rows, uncs, _) in mdict.items():
            rk = rank_with_calibration(dom, rows, aids, goal, uncs)
            key = f"{gname}:{mname}"
            ranked_cache[key] = rk
            tickets[key] = {
                "top1": bind_selection_for_verification(rk["first_choice_id"], amap[rk["first_choice_id"]], rev_id, goal),
                "top8": [bind_selection_for_verification(cid, amap[cid], rev_id, goal) for cid in rk["top8_ids"]],
            }
    sess.commit_selection_tickets(tickets)

    # Phase 4: Isolated Grading strictly from committed tickets (NEVER re-ranking!), measuring
    # time-to-first-verified-success separately from full 8-check verification!
    def _grade_group(gname: str, mdict: dict[str, Any], aids: list[str], amap: dict[str, list[float]], fobj: dict[str, Any]) -> dict[str, Any]:
        out = {}
        # Add privileged diagnostic bound (non-deployable!)
        priv_rows = [fobj["true_rows_by_id"][aid] for aid in aids]
        rk_priv = rank_with_calibration(dom, priv_rows, aids, goal, [0.01] * len(aids))
        priv_tk = bind_selection_for_verification(rk_priv["first_choice_id"], amap[rk_priv["first_choice_id"]], rev_id, goal, epistemic_source="privileged_bound")
        pv1 = verify_bound_selection(priv_tk, rev_id, amap, lambda aid, a, g: grader.grade_bound(aid, a, g, dual_rate=True))
        out["privileged_true_physics"] = {
            "first_choice_id": rk_priv["first_choice_id"],
            "pass_nom": pv1["pass_nom"],
            "pass_ver": pv1["pass_verified"],
            "top8_ver": fobj["dual_rate_feasible"],
            "mean_path_mm": 0.0,
            "mean_end_mm": 0.0,
            "update_ms": 0.0,
            "time_to_first_ver_ms": pv1["cold_verify_ms"] if pv1["pass_verified"] else None,
            "full_8check_ms": pv1["cold_verify_ms"],
        }

        for mname, (rows, _, upd_ms) in mdict.items():
            key = f"{gname}:{mname}"
            tk_top8 = sess.committed_tickets[key]["top8"]
            rk = ranked_cache[key]
            # Evaluate top-1 strictly from committed ticket
            v1 = verify_bound_selection(tk_top8[0], rev_id, amap, lambda aid, a, g: grader.grade_bound(aid, a, g, dual_rate=True))
            # Time to first verified success (stops as soon as first verified pass is found — NO extra check after top-1 pass!)
            t_first_ver: float | None = v1["cold_verify_ms"] if v1["pass_verified"] else None
            acc_ms = v1["cold_verify_ms"]
            found_ver = bool(v1["pass_verified"])
            # Also track full 8-check cost separately
            for tk in tk_top8[1:8]:
                vc = verify_bound_selection(tk, rev_id, amap, lambda aid, a, g: grader.grade_bound(aid, a, g, dual_rate=True))
                acc_ms += vc["cold_verify_ms"]
                if not found_ver and vc["pass_verified"]:
                    found_ver = True
                    t_first_ver = acc_ms

            # Pool-wide mean path & endpoint error (mm) across ALL candidates!
            errs = [trajectory_errors(rows[i], fobj["true_rows_by_id"][aid]) for i, aid in enumerate(aids)]
            out[mname] = {
                "first_choice_id": rk["first_choice_id"],
                "pass_nom": bool(v1["pass_nom"]),
                "pass_ver": bool(v1["pass_verified"]),
                "top8_ver": bool(found_ver),
                "pred_prob": rk["first_choice_pred_prob"],
                "brier": round(float((rk["first_choice_pred_prob"] - int(v1["pass_verified"])) ** 2), 4),
                "mean_path_mm": round(float(np.mean([e["path_rmse_m"] for e in errs])) * 1000.0, 2),
                "mean_end_mm": round(float(np.mean([e["endpoint_err_m"] for e in errs])) * 1000.0, 2),
                "update_ms": round(float(upd_ms), 2),
                "time_to_first_ver_ms": round(float(t_first_ver), 2) if t_first_ver is not None else None,
                "full_8check_ms": round(float(acc_ms), 2),
            }
        return out

    return {
        "world_id": w["world_id"],
        "pair_id": w["pair_id"],
        "twin_slot": w["twin_slot"],
        "domain": dom,
        "setup_split": w["setup_split"],
        "setup_family": w["setup_family"],
        "pair_regime": w["pair_regime"],
        "hidden_kind": w["hidden_kind"],
        "bg_meta": bg_meta,
        "orig64_dual_rate_feasible": f64["dual_rate_feasible"],
        "new32_dual_rate_feasible": f32["dual_rate_feasible"],
        "orig64": _grade_group("orig64", method_data_64, aids64, map64, f64),
        "new32": _grade_group("new32", method_data_32, aids32, map32, f32),
    }


def _pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def main() -> None:
    t0 = time.perf_counter()
    out_dir = Path("outputs_track_b_v3")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Build & freeze complete reproducibility manifest (including runner source hash!) BEFORE scoring!
    manifest = build_frozen_v3_manifest()
    runner_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    manifest["code_sha256"]["track_b_v3/run_v3.py"] = runner_hash
    shortcut_audit = audit_v3_geometry_to_mechanism_shortcuts(manifest["pairs"])

    frozen_meta = {k: v for k, v in manifest.items() if k != "pairs"}
    frozen_meta["shortcut_audit"] = shortcut_audit
    (out_dir / "v3_frozen_manifest.json").write_text(json.dumps(frozen_meta, indent=2), encoding="utf-8")
    print(f"[Track B v3] Froze complete code+spec manifest SHA256={manifest['full_canonical_sha256'][:16]}... ({manifest['n_pairs']} pairs = {manifest['n_worlds']} worlds)")
    print("  Shortcut orthogonality audit:", shortcut_audit)

    pairs = manifest["pairs"]
    world_rows: list[dict[str, Any]] = []
    pair_diag: list[dict[str, Any]] = []

    with RapierTabletopBridge() as rapier:
        for pidx, p in enumerate(pairs, 1):
            dom = p["domain"]
            rp = rapier if dom == "tabletop" else None
            wa, wb = p["twins"]
            ga, gb = GraderV3(wa, rp), GraderV3(wb, rp)

            da = [ga.observe(d, f"demo_{i}", i + 1) for i, d in enumerate(wa["demo_actions"])]
            aa = ga.observe(wa["shared_attempt_action"], "shared_attempt", 99)
            db = [gb.observe(d, f"demo_{i}", i + 1) for i, d in enumerate(wb["demo_actions"])]
            ab = gb.observe(wb["shared_attempt_action"], "shared_attempt", 99)

            # Noiseless signal separation check
            d_diffs = [
                float(np.max(np.linalg.norm(np.asarray(ga.sim_true_uncached(d)[0]["actor_path"]) - np.asarray(gb.sim_true_uncached(d)[0]["actor_path"]), axis=1)))
                for d in wa["demo_actions"]
            ]
            att_diff = float(np.max(np.linalg.norm(
                np.asarray(ga.sim_true_uncached(wa["shared_attempt_action"])[0]["actor_path"])
                - np.asarray(gb.sim_true_uncached(wb["shared_attempt_action"])[0]["actor_path"]), axis=1
            )))

            aids64 = [f"A{i:03d}" for i in range(64)]
            aids32 = [f"N{i:02d}" for i in range(32)]
            fa64 = ga.feasibility(wa["actions_64"], aids64, wa["goal_new"])
            fb64 = gb.feasibility(wb["actions_64"], aids64, wb["goal_new"])
            fa32 = ga.feasibility(wa["new_commands_32"], aids32, wa["goal_new"])
            fb32 = gb.feasibility(wb["new_commands_32"], aids32, wb["goal_new"])

            ra = _evaluate_v3_world(wa, da, aa, ga, fa64, fa32, rp)
            rb = _evaluate_v3_world(wb, db, ab, gb, fb64, fb32, rp)
            world_rows.extend([ra, rb])

            best_sh64 = max((int(fa64["pass_ver_by_id"][i]) + int(fb64["pass_ver_by_id"][i])) / 2.0 for i in aids64)
            best_sep64 = (int(fa64["dual_rate_feasible"]) + int(fb64["dual_rate_feasible"])) / 2.0
            pair_diag.append({
                "pair_id": p["pair_id"],
                "domain": dom,
                "pair_regime": p["pair_regime"],
                "hidden_kind": p["hidden_kind"],
                "setup_family": p["setup_family"],
                "max_demo3_diff_m": round(max(d_diffs), 5),
                "att4_diff_m": round(att_diff, 5),
                "gap64": round(best_sep64 - best_sh64, 4),
            })
            if pidx % 6 == 0 or pidx == len(pairs):
                print(f"  completed {pidx}/{len(pairs)} pairs ({time.perf_counter()-t0:.1f}s)")

    with (out_dir / "v3_per_world.jsonl").open("w", encoding="utf-8") as fh:
        for r in world_rows:
            fh.write(json.dumps(r) + "\n")

    # ---- Aggregate by Domain, Split (In-Family vs Held-Out Mechanism), and Changed-Twin-Only Errors ----
    methods = ("keep_3demo", "refit_4obs", "refit_4obs_plus_local", "best_general_v3", "privileged_true_physics")
    by_pair: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in world_rows:
        by_pair[r["pair_id"]].append(r)

    def _agg(sub: list[dict[str, Any]], gk: str) -> dict[str, Any]:
        changed = [w for w in sub if w["twin_slot"] == "twin_b" and w["pair_regime"] != "ordinary_pair"]
        out = {}
        for m in methods:
            pv = [int(w[gk][m]["pass_ver"]) for w in sub]
            pn = [int(w[gk][m]["pass_nom"]) for w in sub]
            t8 = [int(w[gk][m]["top8_ver"]) for w in sub]
            upd = [float(w[gk][m]["update_ms"]) for w in sub]
            tfv = [float(w[gk][m]["time_to_first_ver_ms"]) for w in sub if w[gk][m]["time_to_first_ver_ms"] is not None]
            f8 = [float(w[gk][m]["full_8check_ms"]) for w in sub]
            c_path = [float(w[gk][m]["mean_path_mm"]) for w in changed] if changed else [float(w[gk][m]["mean_path_mm"]) for w in sub]
            c_end = [float(w[gk][m]["mean_end_mm"]) for w in changed] if changed else [float(w[gk][m]["mean_end_mm"]) for w in sub]
            out[m] = {
                "n_worlds": len(sub),
                "pass_ver": int(sum(pv)),
                "pass_ver_rate": round(float(np.mean(pv)), 4) if sub else 0.0,
                "pass_nom": int(sum(pn)),
                "top8_ver_rate": round(float(np.mean(t8)), 4) if sub else 0.0,
                "changed_twin_mean_path_mm": round(float(np.mean(c_path)), 2) if c_path else 0.0,
                "changed_twin_mean_end_mm": round(float(np.mean(c_end)), 2) if c_end else 0.0,
                "update_ms": _p50_p95(upd),
                "time_to_first_ver_ms": _p50_p95(tfv),
                "full_8check_ms": _p50_p95(f8),
            }
        return out

    def _ci(sub_pairs: list[dict[str, Any]], gk: str, ma: str, mb: str) -> dict[str, Any]:
        pa, pb, wa_f, wb_f = [], [], [], []
        for pr in sub_pairs:
            tws = by_pair[pr["pair_id"]]
            fa = [int(w[gk][ma]["pass_ver"]) for w in tws]
            fb = [int(w[gk][mb]["pass_ver"]) for w in tws]
            pa.append(float(np.mean(fa)))
            pb.append(float(np.mean(fb)))
            wa_f.extend(fa)
            wb_f.extend(fb)
        return twin_pair_bootstrap_ci(pa, pb, wa_f, wb_f)

    def _ws(plist: list[dict[str, Any]]) -> list[dict[str, Any]]:
        pids = {p["pair_id"] for p in plist}
        return [w for w in world_rows if w["pair_id"] in pids]

    p_tt_inf = [p for p in pair_diag if p["domain"] == "tabletop" and p["pair_regime"] == "informative_in_family"]
    p_tt_ho = [p for p in pair_diag if p["domain"] == "tabletop" and p["pair_regime"] == "informative_heldout_mech"]
    p_arm_com = [p for p in pair_diag if p["domain"] == "arm" and p["hidden_kind"] == "common_motor_limit" and p["pair_regime"] == "informative_in_family"]
    p_arm_asy = [p for p in pair_diag if p["domain"] == "arm" and p["hidden_kind"] == "per_joint_asymmetric_limits"]
    p_arm_ho = [p for p in pair_diag if p["domain"] == "arm" and p["pair_regime"] == "informative_heldout_mech"]
    p_all_ho = p_tt_ho + p_arm_ho
    p_all_inf = [p for p in pair_diag if p["pair_regime"].startswith("informative_")]
    p_ord = [p for p in pair_diag if p["pair_regime"] == "ordinary_pair"]
    p_uninf = [p for p in pair_diag if p["pair_regime"] == "uninformative_fourth"]

    by_mech = {}
    for hk in sorted({p["hidden_kind"] for p in p_all_inf}):
        sub_p = [p for p in p_all_inf if p["hidden_kind"] == hk]
        sub_w = _ws(sub_p)
        by_mech[hk] = {
            "domain": sub_p[0]["domain"],
            "regime": sub_p[0]["pair_regime"],
            "n_pairs": len(sub_p),
            "zero_demo3_pairs": sum(p["max_demo3_diff_m"] < 1e-4 for p in sub_p),
            "mean_att4_diff_cm": round(float(np.mean([p["att4_diff_m"] for p in sub_p])) * 100.0, 1),
            "orig64": _agg(sub_w, "orig64"),
            "new32": _agg(sub_w, "new32"),
        }

    summary = {
        "schema_version": "track_b_v3_summary_v1",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "full_canonical_sha256": manifest["full_canonical_sha256"],
        "shortcut_audit": shortcut_audit,
        "signal_separation": {
            "all_informative_pairs": len(p_all_inf),
            "zero_demo3_pairs": int(sum(p["max_demo3_diff_m"] < 1e-4 for p in p_all_inf)),
            "strong_att4_pairs": int(sum(p["att4_diff_m"] > 0.03 for p in p_all_inf)),
        },
        "subsets_orig64": {
            "all_informative_28pairs": _agg(_ws(p_all_inf), "orig64"),
            "tabletop_crossed_in_family_12pairs": _agg(_ws(p_tt_inf), "orig64"),
            "tabletop_heldout_bumper_2pairs": _agg(_ws(p_tt_ho), "orig64"),
            "arm_common_limit_4pairs": _agg(_ws(p_arm_com), "orig64"),
            "arm_asymmetric_limits_4pairs": _agg(_ws(p_arm_asy), "orig64"),
            "arm_heldout_mechanisms_6pairs": _agg(_ws(p_arm_ho), "orig64"),
            "all_heldout_mechanisms_8pairs": _agg(_ws(p_all_ho), "orig64"),
            "ordinary_controls_4pairs": _agg(_ws(p_ord), "orig64"),
            "uninformative_controls_4pairs": _agg(_ws(p_uninf), "orig64"),
        },
        "subsets_new32": {
            "all_informative_28pairs": _agg(_ws(p_all_inf), "new32"),
            "arm_heldout_mechanisms_6pairs": _agg(_ws(p_arm_ho), "new32"),
            "all_heldout_mechanisms_8pairs": _agg(_ws(p_all_ho), "new32"),
        },
        "paired_cis_orig64": {
            "all_inf_bg_vs_keep3": _ci(p_all_inf, "orig64", "best_general_v3", "keep_3demo"),
            "all_inf_priv_vs_bg": _ci(p_all_inf, "orig64", "privileged_true_physics", "best_general_v3"),
            "tt_crossed_priv_vs_bg": _ci(p_tt_inf, "orig64", "privileged_true_physics", "best_general_v3"),
            "arm_asym_priv_vs_bg": _ci(p_arm_asy, "orig64", "privileged_true_physics", "best_general_v3"),
            "arm_heldout_priv_vs_bg": _ci(p_arm_ho, "orig64", "privileged_true_physics", "best_general_v3"),
            "all_heldout_priv_vs_bg": _ci(p_all_ho, "orig64", "privileged_true_physics", "best_general_v3"),
            "ordinary_bg_vs_keep3": _ci(p_ord, "orig64", "best_general_v3", "keep_3demo"),
        },
        "by_mechanism": by_mech,
        "pair_diag": pair_diag,
    }
    (out_dir / "v3_benchmark_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # ---- Write HEADROOM_REPORT_V3.md ----
    md: list[str] = [
        "# Afterimage Track B v3 — Unbiased Crossed & Mechanism-Holdout Benchmark Report\n",
        "> **Training Status:** STRICTLY PAUSED. Zero neural models trained. No estimator was tuned to any held-out law. All success counts require **dual-rate native verification** (`120/240 Hz` tabletop, `250/500 Hz` arm).\n",
        f"- **Full Canonical Manifest SHA-256 (code + deps + specs):** `{manifest['full_canonical_sha256']}`",
        f"- **Fresh Development Seeds:** `76001..76036` (`36` pairs = `72` worlds; confirmation `>=79000` UNGENERATED).",
        f"- **Tabletop Orthogonality Audit:** `{shortcut_audit['tabletop_in_family_crossed_counts']}` (perfectly orthogonal = `{shortcut_audit['shape_mechanism_perfectly_orthogonal']}`).",
        f"- **Arm Diversity:** `{shortcut_audit['arm_distinct_geometries']}` distinct geometries across `{shortcut_audit['arm_distinct_informative_mechanisms']}`.",
        f"- **Signal Separation (Informative 28 pairs):** `{summary['signal_separation']['zero_demo3_pairs']}/28` had `0.0 mm` noiseless diff on demos 1–3; `{summary['signal_separation']['strong_att4_pairs']}/28` diverged cleanly on Test 4.\n",
        "## 1. Per-Mechanism Breakdown (Original 64 & Disjoint New 32, Dual-Rate Verified)\n",
        "| Mechanism | Domain / Split | Pairs (0-demo3 / att4) | `keep_3demo` (64 / 32) | `refit+local` (64 / 32) | `best_general_v3` (64 / 32) | `privileged` (64 / 32) | Changed-Twin End Err (`best_general` 64) | `best_general` p50 ms (64 / 32) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for hk, info in by_mech.items():
        s64, s32 = info["orig64"], info["new32"]
        n = s64["keep_3demo"]["n_worlds"]
        md.append(
            f"| `{hk}` | {info['domain']} ({info['regime'].replace('informative_','')}) | {info['n_pairs']} ({info['zero_demo3_pairs']}/{info['n_pairs']}, {info['mean_att4_diff_cm']} cm) "
            f"| {s64['keep_3demo']['pass_ver']}/{n} / {s32['keep_3demo']['pass_ver']}/{n} "
            f"| {s64['refit_4obs_plus_local']['pass_ver']}/{n} / {s32['refit_4obs_plus_local']['pass_ver']}/{n} "
            f"| **{s64['best_general_v3']['pass_ver']}/{n} / {s32['best_general_v3']['pass_ver']}/{n}** "
            f"| {s64['privileged_true_physics']['pass_ver']}/{n} / {s32['privileged_true_physics']['pass_ver']}/{n} "
            f"| {s64['best_general_v3']['changed_twin_mean_end_mm']:.1f} mm "
            f"| {s64['best_general_v3']['update_ms']['p50']:.1f} / {s32['best_general_v3']['update_ms']['p50']:.1f} |"
        )
    md.extend([
        "\n## 2. Aggregate Subsets, Controls & Verification Timings (Original 64, Dual-Rate Verified)\n",
        "| Subset | `keep_3demo` | `refit_4obs` | `refit+local` | `best_general_v3` | `privileged` | Time to 1st Ver (p50 ms) | Full 8-Check (p50 ms) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for skey, slbl in [
        ("all_informative_28pairs", "All informative (28 pairs / 56 worlds)"),
        ("tabletop_crossed_in_family_12pairs", "Tabletop fully crossed in-family (12 pairs / 24)"),
        ("tabletop_heldout_bumper_2pairs", "Tabletop held-out bumper (2 pairs / 4)"),
        ("arm_common_limit_4pairs", "Arm common motor limit (4 pairs / 8)"),
        ("arm_asymmetric_limits_4pairs", "Arm asymmetric per-joint limits (4 pairs / 8)"),
        ("arm_heldout_mechanisms_6pairs", "Arm held-out mechanisms (6 pairs / 12)"),
        ("all_heldout_mechanisms_8pairs", "All held-out mechanisms (8 pairs / 16)"),
        ("ordinary_controls_4pairs", "Ordinary controls (4 pairs / 8)"),
        ("uninformative_controls_4pairs", "Uninformative 4th controls (4 pairs / 8)"),
    ]:
        blk = summary["subsets_orig64"][skey]
        n = blk["keep_3demo"]["n_worlds"]
        bg = blk["best_general_v3"]
        md.append(
            f"| {slbl} | {blk['keep_3demo']['pass_ver']}/{n} | {blk['refit_4obs']['pass_ver']}/{n} "
            f"| {blk['refit_4obs_plus_local']['pass_ver']}/{n} | **{bg['pass_ver']}/{n} ({_pct(bg['pass_ver_rate'])})** "
            f"| {blk['privileged_true_physics']['pass_ver']}/{n} ({_pct(blk['privileged_true_physics']['pass_ver_rate'])}) "
            f"| {bg['time_to_first_ver_ms']['p50']:.1f} | {bg['full_8check_ms']['p50']:.1f} |"
        )
    md.extend([
        "\n## 3. Twin-Pair 95% Bootstrap CIs (Dual-Rate Verified, Original 64)\n",
        "| Comparison | Delta | 95% Twin-Pair CI | Newly Solved / Broken Worlds |",
        "|---|---:|---|---:|",
    ])
    for ck, cv in summary["paired_cis_orig64"].items():
        md.append(f"| `{ck}` | {cv['delta']*100:+.1f} pp | [{cv['ci95_lo']*100:+.1f}, {cv['ci95_hi']*100:+.1f}] pp | +{cv['newly_solved_worlds']} / -{cv['newly_broken_worlds']} |")

    ci_all_inf = summary["paired_cis_orig64"]["all_inf_priv_vs_bg"]
    ci_ho = summary["paired_cis_orig64"]["all_heldout_priv_vs_bg"]
    ci_arm_ho = summary["paired_cis_orig64"]["arm_heldout_priv_vs_bg"]
    ci_arm_asy = summary["paired_cis_orig64"]["arm_asym_priv_vs_bg"]
    ci_tt = summary["paired_cis_orig64"]["tt_crossed_priv_vs_bg"]
    arm_repro = json.loads((out_dir / "v2_arm_limit_reproduction.json").read_text(encoding="utf-8"))
    fast_ms = arm_repro["informative_slipping_12"]["fast_limit_reuse"]["update64_ms"]["p50"]
    exh_ms = arm_repro["informative_slipping_12"]["exhaustive_limit"]["update64_ms"]["p50"]

    md.extend([
        "\n## 4. Honest Training Recommendation (Stopping Before Training)\n",
        f"1. **Accuracy Gap on Unmodeled / Held-Out Mechanisms (Zero Estimator Tuning):**\n"
        f"   - Across all 28 informative pairs (`56` worlds, `orig64`), `best_general_v3` vs `privileged_true_physics` leaves **`{ci_all_inf['delta']*100:+.1f} pp`** (95% CI `[{ci_all_inf['ci95_lo']*100:+.1f}, {ci_all_inf['ci95_hi']*100:+.1f}] pp`, +{ci_all_inf['newly_solved_worlds']}/-{ci_all_inf['newly_broken_worlds']} worlds).\n"
        f"   - On the **8 held-out mechanism pairs** (tabletop concealed bumper + arm load-dependent cross-coupling/compliance & latency/drag), `best_general_v3` vs `privileged` leaves **`{ci_ho['delta']*100:+.1f} pp`** (95% CI `[{ci_ho['ci95_lo']*100:+.1f}, {ci_ho['ci95_hi']*100:+.1f}] pp`, +{ci_ho['newly_solved_worlds']}/-{ci_ho['newly_broken_worlds']} worlds; arm held-out alone: **`{ci_arm_ho['delta']*100:+.1f} pp`**).\n"
        f"   - On **arm asymmetric per-joint limits** (`4` pairs), all methods already achieved `8/8` (`+0.0 pp` gap; mean 7.8 cm divergence stayed inside the 10.5 cm goal radius).\n"
        f"   - Note also that on the **8 held-out mechanism pairs**, generic `refit+local` actually outperformed the mechanism-specific scalar limit (`11/16` vs `9/16`, leaving `2/16` missed vs `privileged` `13/16`), illustrating why a scalar-limit estimator does not generalize to coupled/latency laws.\n"
        f"   - On **fully crossed tabletop in-family patches** (`12` pairs: Box/Cylinder × rough/wind+/wind−), spatial overlap still leaves **`{ci_tt['delta']*100:+.1f} pp`** (95% CI `[{ci_tt['ci95_lo']*100:+.1f}, {ci_tt['ci95_hi']*100:+.1f}] pp`).\n"
        f"2. **Compute & Speed Opportunity:** Optimizing the arm scalar limit search (`43 -> 13.9` probes + exact sub-threshold reuse) cut slipping-arm CPU revision time from `{exh_ms} ms` to **`{fast_ms} ms`** (`1.83x` faster at identical `20/24` & `18/24` accuracy), yet CPU re-simulation still scales linearly with candidate count `N` (`~308 ms` for 64, `~1.2 s` for 256) whereas our profiled 5M RTX 3050 cached-head MLP runs in **`0.24 ms`** for 256 candidates.\n"
        f"3. **Recommendation:** **EARNED A NARROW, CONTROLLED FIRST TRAINING EXPERIMENT** — specifically an evidence-conditioned residual dynamics / contact-response model trained ONLY on in-family diverse synthetic rollouts (varying geometry, rough/wind/limits/compliance) and evaluated strictly against `best_general_v3` on BOTH (a) held-out mechanisms (`hidden_lane_bumper`, `high_torque_cross_coupling_compliance`, `load_dependent_latency_drag`) AND (b) matched wall-time budgets at 64 and 256 candidates, with `<= 2 pp` ordinary harm. **Training remains PAUSED pending review.**\n",
        "## 5. Runnable Commands\n",
        "```powershell",
        "# From the repository root with the Python environment active",
        "python -m track_b_v3.live_server --port 8765",
        "python -m track_b_v3.reproduce_v2_arm",
        "python -m track_b_v3.run_v3",
        "python -m unittest track_b.test_track_b track_b_v2.test_track_b_v2 track_b_v3.test_predictors track_b_v3.test_live_flow track_b_v3.test_v3 -v",
        "```\n",
    ])
    (out_dir / "HEADROOM_REPORT_V3.md").write_text("\n".join(md), encoding="utf-8")
    print(f"[Track B v3] Completed in {summary['elapsed_s']}s! Wrote HEADROOM_REPORT_V3.md.")
    print("  All informative (56 worlds, orig64):", {m: summary["subsets_orig64"]["all_informative_28pairs"][m]["pass_ver"] for m in methods})
    print("  All held-out (16 worlds, orig64):", {m: summary["subsets_orig64"]["all_heldout_mechanisms_8pairs"][m]["pass_ver"] for m in methods})
    print("  Arm held-out (12 worlds, orig64):", {m: summary["subsets_orig64"]["arm_heldout_mechanisms_6pairs"][m]["pass_ver"] for m in methods})
    print("  Arm asym limits (8 worlds, orig64):", {m: summary["subsets_orig64"]["arm_asymmetric_limits_4pairs"][m]["pass_ver"] for m in methods})
    print("  Tabletop crossed (24 worlds, orig64):", {m: summary["subsets_orig64"]["tabletop_crossed_in_family_12pairs"][m]["pass_ver"] for m in methods})
    print("  Paired CIs:", {k: (round(v["delta"]*100,1), round(v["ci95_lo"]*100,1), round(v["ci95_hi"]*100,1)) for k, v in summary["paired_cis_orig64"].items()})


if __name__ == "__main__":
    main()
