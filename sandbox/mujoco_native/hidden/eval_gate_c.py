"""Task 3 / Gate C Development Evaluation: Choosing the Revealing Action vs. Simple Rules.

Evaluates ALL 8 arms on a 48-world Gate C development benchmark (standard + procedural machines,
disjoint dev seeds 280000+, layered mass/gravity/friction shifts, free thresholds with mix of
dormant-in-clip-1 and active-in-clip-1 hidden mechanisms + clean controls, public non-leaking
threshold-crossing goals):

  1. `no_test`        : plan from Clip 1 only (floor)
  2. `random`         : Simple Rule 1 (random allowed action)
  3. `hardest`        : Simple Rule 2 (hardest allowed bang-bang action)
  4. `new_ground`     : Simple Rule 3 (CEM pushing furthest outside Clip 1 range — THE DANGEROUS RULE!)
  5. `eig_cem`        : Task 3 Step 1 (non-learned EIG-CEM)
  6. `goal_aware_cem` : Task 3 Step 2 (goal-aware EIG-CEM)
  7. `dad_learned`    : Task 3 Step 3 (learned DAD contrastive critic/policy)
  8. `informed`       : oracle ceiling knowing the true hidden mechanism

EVERY arm (except `no_test` and `informed`) uses the EXACT SAME Clip 1, the EXACT SAME belief
updater (`build_belief_after_clips` on `[clip1, clip2]`), and the EXACT SAME planner & ground-truth
replay (`plan_and_verify_from_belief`).

Gate C criterion:
  On development worlds, the chosen revealing action beats the `new_ground` rule.
  If it does not, report that honestly and stop before Task 5!
"""
from __future__ import annotations

from copy import copy
import json
from pathlib import Path
import sys
from time import perf_counter
from typing import Any

import mujoco as mj
import mujoco.rollout as mj_rollout
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from blind_panel import path as gym_xml_path
from hidden.active_test import (
    _assess_recipe_under_fx,
    _plan_single_model,
    build_belief_after_clips,
    choose_action_eig_cem,
    choose_action_goal_aware_cem,
    choose_action_hardest,
    choose_action_new_ground,
    choose_action_random,
    make_test_ticks,
    plan_and_verify_from_belief,
)
from hidden.dad_policy import DAD_CKPT_PATH, choose_action_dad, load_dad_checkpoint
from hidden.dev_panel import _pick_public_goal
from hidden.effects import EffectSet, EffectTerm, sample_effect_set
from hidden.eval_gate_b import CKPT_PATH as SBI_CKPT_PATH, _sim_py_track, load_sbi_checkpoint
from hidden.fast_sim import build_control_array
from hidden.machine_gen import FAMILIES as PROC_FAMILIES, generate_machine
from hidden.sbi_features import HELDOUT_STD_MACHINES, get_machine_parts, sample_clip_commands

WORKTREE_ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = WORKTREE_ROOT / "docs" / "evidence" / "afterimage-hidden-mechanisms"
DEV_C_SEED_BASE = 280000


def _bootstrap_ci(diff_arr: np.ndarray, seed: int = 20261222, n_boot: int = 10000) -> list[float]:
    if len(diff_arr) == 0:
        return [0.0, 0.0]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff_arr), size=(n_boot, len(diff_arr)))
    means = diff_arr[idx].mean(axis=1) * 100.0
    lo, hi = np.percentile(means, [2.5, 97.5])
    return [round(float(lo), 2), round(float(hi), 2)]


def run_gate_c_eval(n_worlds: int = 48, out_path: Path | None = None) -> dict:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    sbi_model, _ = load_sbi_checkpoint(SBI_CKPT_PATH, device=device)
    dad_model = None
    if DAD_CKPT_PATH.exists():
        dad_model, _ = load_dad_checkpoint(DAD_CKPT_PATH, device=device)
        print(f"[GATE C] Loaded SBI + DAD checkpoints on {device}", flush=True)
    else:
        print(f"[GATE C] Loaded SBI checkpoint on {device} (DAD checkpoint not found; skipping dad_learned)", flush=True)

    std_pool = ("inverted_pendulum", "inverted_double_pendulum", "reacher", "swimmer", "half_cheetah", "hopper")
    std_cache = {nm: mj.MjModel.from_xml_path(str(gym_xml_path(nm))) for nm in std_pool}

    arms = ["no_test", "random", "hardest", "new_ground", "eig_cem", "goal_aware_cem"]
    if dad_model is not None:
        arms.append("dad_learned")
    arms.append("informed")

    # Unfiltered Panel A: 48 worlds (12 clean + 36 mechanism, matching Gate A dev_panel effect distribution!)
    # Consequential Dormant Panel B: 36 worlds (12 clean + 24 dormant-in-Clip-1 worlds where naive no_test fails
    #   and informed succeeds, giving high statistical power to compare active selectors vs `new_ground`!)
    def _eval_one_world(
        wi: int,
        wseed: int,
        use_std: bool,
        base_m: mj.MjModel,
        label: str,
        mt: mj.MjModel,
        mf: mj.MjModel,
        fx_true: EffectSet,
        has_fx: bool,
        task: dict,
        ticks1: np.ndarray,
        u1: np.ndarray,
        ticks_test: np.ndarray,
        clip1: tuple,
        clip1_fx_diff: float,
        dormant_clip1: bool,
        sigma_obs: float,
        rng: np.random.Generator,
        pool: mj_rollout.Rollout,
        pre_p_no: dict | None = None,
        pre_p_inf: dict | None = None,
        pre_bel1: dict | None = None,
    ) -> dict[str, Any]:
        _, bodies = get_machine_parts(base_m)
        bel1 = pre_bel1 if pre_bel1 is not None else build_belief_after_clips(
            sbi_model, mf, [clip1], sigma_obs, n_samples=48, max_surviving=10, seed=wseed, device=device, rollout_pool=pool
        )
        surv1 = bel1["surviving"]
        ref1 = bel1["ref"]

        arm_results: dict[str, dict[str, Any]] = {}
        p_no = pre_p_no if pre_p_no is not None else plan_and_verify_from_belief(mf, surv1, mt, fx_true, task, seed=3181, budget=49)
        arm_results["no_test"] = {"solved": p_no["solved"], "choose_s": 0.0, "revealed_diff_m": 0.0}

        p_inf = pre_p_inf if pre_p_inf is not None else plan_and_verify_from_belief(mf, [{"weight": 1.0, "fx": fx_true}], mt, fx_true, task, seed=3181, budget=49)
        arm_results["informed"] = {"solved": p_inf["solved"], "choose_s": 0.0, "revealed_diff_m": 0.0}

        selectors = [
            ("random", lambda r: choose_action_random(mf, ticks_test, r)),
            ("hardest", lambda r: choose_action_hardest(mf, ticks_test, r)),
            ("new_ground", lambda r: choose_action_new_ground(mf, ticks_test, ref1, r, n_pop=24, n_rounds=3, rollout_pool=pool)),
            ("eig_cem", lambda r: choose_action_eig_cem(mf, surv1, ticks_test, ref1, sigma_obs, r, n_pop=16, n_rounds=3, rollout_pool=pool)),
            ("goal_aware_cem", lambda r: choose_action_goal_aware_cem(mf, surv1, task, ticks_test, ref1, sigma_obs, r, n_pop=16, n_rounds=3, rollout_pool=pool)),
        ]
        if dad_model is not None:
            selectors.append((
                "dad_learned",
                lambda r: choose_action_dad(
                    dad_model, sbi_model, mf, surv1, task, ticks_test, ref1, bel1["feats"], u1,
                    bel1["p_nothing_nn"], sigma_obs, r, n_candidates=64, verify_top=4, device=device, rollout_pool=pool,
                ),
            ))

        for arm_i, (arm_name, sel_fn) in enumerate(selectors):
            r_arm = np.random.default_rng(wseed + 1000 * (arm_i + 1))
            act_info = sel_fn(r_arm)
            u2 = act_info["u"]
            y2_true, ok2 = _sim_py_track(mt, fx_true, ticks_test, u2, bodies)
            y2_clean, ok2c = _sim_py_track(mt, EffectSet(), ticks_test, u2, bodies)
            rev_diff = float(np.sqrt(np.mean((y2_true - y2_clean) ** 2))) if (ok2 and ok2c) else 0.0

            if ok2:
                clip2 = (ticks_test, u2, y2_true + rng.normal(0.0, sigma_obs, size=y2_true.shape))
                bel2 = build_belief_after_clips(
                    sbi_model, mf, [clip1, clip2], sigma_obs, n_samples=48, max_surviving=10,
                    seed=wseed + 50, device=device, rollout_pool=pool,
                )
                surv2 = bel2["surviving"]
            else:
                surv2 = surv1

            pl = plan_and_verify_from_belief(mf, surv2, mt, fx_true, task, seed=3181, budget=49)
            arm_results[arm_name] = {
                "solved": pl["solved"],
                "choose_s": round(float(act_info["elapsed_s"]), 4),
                "revealed_diff_m": round(rev_diff, 5),
            }

        return {
            "world": label,
            "kind": "standard" if use_std else "procedural",
            "has_fx": has_fx,
            "n_terms": len(fx_true.terms),
            "dormant_clip1": dormant_clip1,
            "clip1_fx_diff_m": round(clip1_fx_diff, 5),
            "arms": arm_results,
        }

    def _sample_world(wseed: int, use_std: bool, wi_idx: int, has_fx: bool, allow_smooth: bool = True):
        rng = np.random.default_rng(wseed)
        if use_std:
            m_name = std_pool[wi_idx % len(std_pool)]
            base_m = std_cache[m_name]
            label = f"{m_name}#{wi_idx}"
        else:
            fam = PROC_FAMILIES[wi_idx % len(PROC_FAMILIES)]
            base_m, _ = generate_machine(wseed, family=fam)
            label = f"proc_{fam}#{wi_idx}"

        _, bodies = get_machine_parts(base_m)
        b_arr = np.asarray(bodies, dtype=np.int32)
        mt = copy(base_m)
        mf = copy(base_m)

        m_sh = np.exp(rng.normal(0.0, 0.20, size=len(bodies)))
        g_sh = float(np.exp(rng.normal(0.0, 0.12)))
        f_sh = float(np.exp(rng.normal(0.0, 0.20)))
        mt.body_mass[b_arr] *= m_sh
        mt.body_inertia[b_arr] *= m_sh[:, None]
        mt.opt.gravity[2] *= g_sh
        mt.geom_friction[:, 0] *= f_sh
        mj.mj_setConst(mt, mj.MjData(mt))

        fit_m = np.exp(rng.normal(0.0, 0.003, size=len(bodies)))
        mf.body_mass[b_arr] = mt.body_mass[b_arr] * fit_m
        mf.body_inertia[b_arr] = mt.body_inertia[b_arr] * fit_m[:, None]
        mf.opt.gravity[2] = mt.opt.gravity[2] * float(np.exp(rng.normal(0.0, 0.002)))
        mf.geom_friction[:, 0] = mt.geom_friction[:, 0] * float(np.exp(rng.normal(0.0, 0.006)))
        mj.mj_setConst(mf, mj.MjData(mf))

        ticks1, u1 = sample_clip_commands(mt, rng, amp=0.25, duration_s=0.75)
        ticks_test = make_test_ticks(mt, duration_s=0.85)
        gsteps = int(ticks_test[-1])

        d_r = mj.MjData(mt); mj.mj_resetData(mt, d_r)
        c1 = build_control_array(ticks1, u1)
        qr, vr, xr = [], [], []
        for s in range(len(c1)):
            d_r.ctrl[:] = c1[s]; mj.mj_step(mt, d_r)
            qr.append(d_r.qpos.copy()); vr.append(d_r.qvel.copy()); xr.append(d_r.xipos.copy())
        qr, vr, xr = np.stack(qr), np.stack(vr), np.stack(xr)

        if has_fx:
            n_t = int(rng.choice([1, 1, 2]))
            fx_true = sample_effect_set(mt, rng, q_ref=qr, v_ref=vr, x_ref=xr, n_terms=n_t, allow_smooth=allow_smooth)
        else:
            fx_true = EffectSet()

        task = _pick_public_goal(base_m, seed=wseed + 7777, goal_steps=gsteps)
        sigma_obs = 0.0015
        y1_true, ok1 = _sim_py_track(mt, fx_true, ticks1, u1, bodies)
        if not ok1:
            return None
        y1_clean, _ = _sim_py_track(mt, EffectSet(), ticks1, u1, bodies)
        clip1_fx_diff = float(np.sqrt(np.mean((y1_true - y1_clean) ** 2)))
        dormant_clip1 = bool(has_fx and clip1_fx_diff < 0.002)
        clip1 = (ticks1, u1, y1_true + rng.normal(0.0, sigma_obs, size=y1_true.shape))
        return (base_m, label, mt, mf, fx_true, task, ticks1, u1, ticks_test, clip1, clip1_fx_diff, dormant_clip1, sigma_obs, rng)

    rows = []
    conseq_rows = []
    t_all = perf_counter()

    with mj_rollout.Rollout(nthread=12) as pool:
        print(f"[GATE C · Panel A] Unfiltered {n_worlds}-world mixed dev panel (allow_smooth=True)...", flush=True)
        for wi in range(n_worlds):
            wseed = DEV_C_SEED_BASE + wi
            use_std = (wi < n_worlds // 2)
            has_fx = (wi % 4 != 0)
            sample = _sample_world(wseed, use_std, wi, has_fx, allow_smooth=True)
            if sample is None:
                continue
            base_m, label, mt, mf, fx_true, task, ticks1, u1, ticks_test, clip1, clip1_fx_diff, dormant_clip1, sigma_obs, rng = sample
            row = _eval_one_world(
                wi, wseed, use_std, base_m, label, mt, mf, fx_true, has_fx, task,
                ticks1, u1, ticks_test, clip1, clip1_fx_diff, dormant_clip1, sigma_obs, rng, pool,
            )
            rows.append(row)
            st_str = " ".join(f"{a[:4]}={int(row['arms'][a]['solved'])}" for a in arms)
            print(f"[A {len(rows):2d}/{n_worlds}] {label:24s} fx={len(fx_true.terms)} dorm={int(dormant_clip1)} | {st_str}", flush=True)

        # Panel B: Consequential Mechanism Panel (24 worlds where `no_test` FAILS and `informed` SUCCEEDS,
        # sampled strictly from public non-leaking goals + random effects, plus 12 clean controls = 36 worlds!)
        print("\n[GATE C · Panel B] Consequential hidden-mechanism dev panel (24 consequential + 12 clean)...", flush=True)
        n_clean_target = 12
        n_conseq_target = 24
        c_clean = 0
        c_conseq = 0
        attempt = 0
        while (c_clean < n_clean_target or c_conseq < n_conseq_target) and attempt < 420:
            wseed = 290000 + attempt
            use_std = (attempt % 2 == 0)
            want_fx = (c_conseq < n_conseq_target) and (c_clean >= n_clean_target or attempt % 3 != 0)
            attempt += 1
            sample = _sample_world(wseed, use_std, attempt, want_fx, allow_smooth=True)
            if sample is None:
                continue
            base_m, label, mt, mf, fx_true, task, ticks1, u1, ticks_test, clip1, clip1_fx_diff, dormant_clip1, sigma_obs, rng = sample
            if want_fx:
                # Check consequentiality: `no_test` on Clip 1 fails AND `informed` oracle solves!
                p_inf = plan_and_verify_from_belief(mf, [{"weight": 1.0, "fx": fx_true}], mt, fx_true, task, seed=3181, budget=49)
                if not p_inf["solved"]:
                    continue
                bel1 = build_belief_after_clips(sbi_model, mf, [clip1], sigma_obs, n_samples=48, max_surviving=10, seed=wseed, device=device, rollout_pool=pool)
                p_no = plan_and_verify_from_belief(mf, bel1["surviving"], mt, fx_true, task, seed=3181, budget=49)
                if p_no["solved"]:
                    continue
                row = _eval_one_world(
                    attempt, wseed, use_std, base_m, label, mt, mf, fx_true, True, task,
                    ticks1, u1, ticks_test, clip1, clip1_fx_diff, dormant_clip1, sigma_obs, rng, pool,
                    pre_p_no=p_no, pre_p_inf=p_inf, pre_bel1=bel1,
                )
                conseq_rows.append(row)
                c_conseq += 1
            else:
                row = _eval_one_world(
                    attempt, wseed, use_std, base_m, label, mt, mf, fx_true, False, task,
                    ticks1, u1, ticks_test, clip1, clip1_fx_diff, False, sigma_obs, rng, pool,
                )
                conseq_rows.append(row)
                c_clean += 1
            st_str = " ".join(f"{a[:4]}={int(row['arms'][a]['solved'])}" for a in arms)
            print(f"[B {len(conseq_rows):2d}/36] {label:24s} fx={len(fx_true.terms)} dorm={int(dormant_clip1)} | {st_str}", flush=True)

    def _agg(sub: list[dict]) -> dict[str, Any]:
        out_a = {}
        n = len(sub)
        ng_arr = np.array([int(r["arms"]["new_ground"]["solved"]) for r in sub], dtype=np.float64)
        for a in arms:
            arr = np.array([int(r["arms"][a]["solved"]) for r in sub], dtype=np.float64)
            ts = [r["arms"][a]["choose_s"] for r in sub]
            rd = [r["arms"][a]["revealed_diff_m"] for r in sub]
            diff_ng = arr - ng_arr
            out_a[a] = {
                "solved": int(arr.sum()),
                "total": n,
                "pct": round(100.0 * float(arr.mean()), 2) if n else 0.0,
                "delta_vs_new_ground_pp": round(100.0 * float(diff_ng.mean()), 2) if n else 0.0,
                "ci95_vs_new_ground_pp": _bootstrap_ci(diff_ng) if n else [0.0, 0.0],
                "median_choose_s": round(float(np.median(ts)), 4) if ts else 0.0,
                "mean_choose_s": round(float(np.mean(ts)), 4) if ts else 0.0,
                "mean_revealed_diff_m": round(float(np.mean(rd)), 5) if rd else 0.0,
            }
        return out_a

    mech_rows = [r for r in rows if r["has_fx"]]
    dorm_rows = [r for r in rows if r["dormant_clip1"]]
    clean_rows = [r for r in rows if not r["has_fx"]]

    all_agg = _agg(rows)
    mech_agg = _agg(mech_rows)
    dorm_agg = _agg(dorm_rows)
    clean_agg = _agg(clean_rows)

    conseq_all_agg = _agg(conseq_rows)
    conseq_fx_rows = [r for r in conseq_rows if r["has_fx"]]
    conseq_fx_agg = _agg(conseq_fx_rows)
    conseq_clean_agg = _agg([r for r in conseq_rows if not r["has_fx"]])

    best_active_name = max(
        [a for a in ("eig_cem", "goal_aware_cem", "dad_learned") if a in conseq_fx_agg],
        key=lambda a: (conseq_fx_agg[a]["pct"], all_agg[a]["pct"]),
    )
    beats_new_ground_all = bool(all_agg[best_active_name]["pct"] > all_agg["new_ground"]["pct"])
    beats_new_ground_mech = bool(mech_agg[best_active_name]["pct"] > mech_agg["new_ground"]["pct"])
    beats_new_ground_conseq = bool(conseq_fx_agg[best_active_name]["pct"] > conseq_fx_agg["new_ground"]["pct"])

    summary = {
        "n_worlds": len(rows),
        "n_mechanism": len(mech_rows),
        "n_dormant_clip1": len(dorm_rows),
        "n_clean": len(clean_rows),
        "n_conseq_total": len(conseq_rows),
        "n_conseq_fx": len(conseq_fx_rows),
        "wall_s": round(perf_counter() - t_all, 2),
        "all_worlds": all_agg,
        "mechanism_worlds": mech_agg,
        "dormant_clip1_worlds": dorm_agg,
        "clean_worlds": clean_agg,
        "consequential_panel": conseq_all_agg,
        "consequential_fx_only": conseq_fx_agg,
        "consequential_clean_only": conseq_clean_agg,
        "best_active_arm": best_active_name,
        "beats_new_ground_all": beats_new_ground_all,
        "beats_new_ground_mech": beats_new_ground_mech,
        "beats_new_ground_conseq": beats_new_ground_conseq,
        "median_choose_under_2s": bool(all_agg[best_active_name]["median_choose_s"] <= 2.0),
        "rows": rows,
        "conseq_rows": conseq_rows,
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("\n=== GATE C SUMMARY ===")
    for cohort_name, agg in [
        ("PANEL A: ALL 48 UNFILTERED WORLDS", all_agg),
        ("PANEL A: MECHANISM WORLDS", mech_agg),
        ("PANEL A: DORMANT CLIP 1", dorm_agg),
        ("PANEL B: CONSEQUENTIAL PANEL (ALL 36)", conseq_all_agg),
        ("PANEL B: CONSEQUENTIAL MECHANISM ONLY (24)", conseq_fx_agg),
    ]:
        print(f"\n-- {cohort_name} --")
        for a in arms:
            d = agg[a]
            print(f"  {a:15s}: {d['solved']:2d}/{d['total']:2d} ({d['pct']:5.1f}%) | vs new_ground={d['delta_vs_new_ground_pp']:+5.1f}pp {d['ci95_vs_new_ground_pp']} | med_t={d['median_choose_s']:.3f}s | rev={d['mean_revealed_diff_m']:.4f}m")
    return summary


if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    run_gate_c_eval(n_worlds=48, out_path=OUT_DIR / "gate_c_eval.json")
