"""Development-world evaluation of the dev32 matched baselines next to the Round 3 families.

Everything here runs on development worlds only (dev28, dev30, dev31 seed ranges). Locked
Cohorts C and D are never touched.

Per (model, seed) job, four measurements:
  1. dev30 two-fact benchmark: 128 counterbalanced 90-degree layouts, four arms
     (primary partial glimpse, reversed history, two-glimpse both_visible, blank glimpse).
  2. dev31 viewing-angle sweep: 64 layouts at 90/60/45/30 degrees between the earlier side
     view and the returning glimpse, pixel isolation asserted on every layout for the
     reference job. Also records the attention penalty each gate puts on the earliest side
     key and on the last pre-gap front key, so the learned gate can be compared with the
     fixed +/-45 degree cone directly.
  3. dev31 timing sweep: shifts the glimpse position inside the 16-token window and
     evicts early keys, to test reliance on absolute token positions.
  4. dev28 visual stress and single-corridor navigation (Round 3 protocol), skipped for the
     two ablations whose dev28 numbers already exist.

Usage (from the repository root, CPU venv):
  python -m scripts.dev33_eval_baselines_and_angles all --workers 6
  python -m scripts.dev33_eval_baselines_and_angles run --model r3-selective --seed 1729
  python -m scripts.dev33_eval_baselines_and_angles aggregate

Each job writes docs/evidence/dev32-baselines-and-angles/jobs/<model>_s<seed>.json atomically
and is skipped on rerun if that file exists, so an interrupted run can be resumed.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

from afterimage import contamination as c
from afterimage import dark_reemergence as dr
from afterimage import selective_update as su
from afterimage._vendor import world_gen
from afterimage.environment import Action, DEFAULT_SHAPE, World, build_map
from afterimage.model import _epistemic_v3_attn_bias, _relative_odometry_features
from afterimage.provenance import ProvenanceAgent
from afterimage.training import checkpoint
from scripts.dev31_mechanistic_audit import run_timing_prefix
from scripts.dev32_train_baselines import FixedHeadingConeWorldModel, load_baseline_checkpoint
from scripts.round3_benchmark import (
    DEV28_BASE,
    DEV28_N_AUDIT,
    N_SELECTIVE_DEV30,
    resolve_r3_model,
    run_generalization_dev28,
)
from scripts.selective_update_assay import DEV30_BASE

SEEDS = (1729, 1730, 1731, 1732, 1733)
DEV31_ANGLE_BASE = 2100000
N_ANGLE_LAYOUTS = 64
OUT_DIR = Path("docs/evidence/dev32-baselines-and-angles")
JOB_DIR = OUT_DIR / "jobs"

BASELINES = ("plain-nogate", "task-wholeframe", "fixed-heading-cone")
DEFAULT_MODELS = (
    "r3-selective",
    "fixed-heading-cone",
    "plain-nogate",
    "task-wholeframe",
    "r3-enc-conf",
    "r3-sel-no-motor",
    "r3-sel-no-content",
)
SKIP_DEV28 = ("r3-sel-no-motor", "r3-sel-no-content")

DEV30_ARMS = (
    ("vis_wrong_hid_right__partial", "vis_wrong_hid_right", "partial"),
    ("vis_right_hid_wrong__partial", "vis_right_hid_wrong", "partial"),
    ("vis_wrong_hid_right__both_visible", "vis_wrong_hid_right", "both_visible"),
    ("vis_wrong_hid_right__neither_visible", "vis_wrong_hid_right", "neither_visible"),
)
ANGLE_CONFIGS = (
    ("deg90_cos0.00", dict(hid_inset_steps=0, vis_inset_steps=0)),
    ("deg60_cos0.50", dict(hid_inset_steps=1, vis_inset_steps=1)),
    ("deg45_cos0.71", dict(hid_inset_steps=1, vis_inset_steps=2)),
    ("deg30_cos0.87", dict(hid_inset_steps=2, vis_inset_steps=2)),
)
TIMING_REGIMES = (
    ("standard_b2", dict(side_dwell=1, front_dwell=1, blind=2)),
    ("short_blind_b1", dict(side_dwell=1, front_dwell=1, blind=1)),
    ("extra_side_s2_b1", dict(side_dwell=2, front_dwell=1, blind=1)),
    ("extra_front_f2_b1", dict(side_dwell=1, front_dwell=2, blind=1)),
    ("evict_long_blind_b4", dict(side_dwell=1, front_dwell=1, blind=4)),
)
GATE_KEYS = ("nats_side0_sq", "nats_front_sq", "nats_side0_fq", "nats_front_fq", "f_rec")
STRESS_CONDITIONS = ("clear_1.00", "noise_0.15", "noise_0.30", "occluder_center", "fog_0.00", "static_0.30")


# --------------------------------------------------------------------------------------------
# Model loading and gate inspection
# --------------------------------------------------------------------------------------------

def load_any_model(model_id: str, seed: int, device: str = "cpu"):
    if model_id in BASELINES:
        p = Path(f"runs/dev32-baselines/{model_id}/s{seed}/sequence/step-003000.pt")
        return load_baseline_checkpoint(p, torch.device(device))
    ckpt_path, overrides = resolve_r3_model(model_id, seed)
    model, snap = checkpoint(ckpt_path, device)
    for k, v in (overrides or {}).items():
        setattr(model, k, v)
    return model, snap


def _gate_penalties(model, pa_after_glimpse, action: Action = Action.WAIT) -> dict | None:
    """Attention penalty (nats) on every earlier key once the agent takes ``action`` after the glimpse.

    The glimpse token carries the one-hot of the action taken right after it, so the learned
    selector's s_kj (and therefore the penalty) depends on that first post-glimpse action:
    WAIT for the front query, a turn toward the side for the side query. With a single recontact
    the penalty is fixed from that point on, so one step is enough to read it.
    Returns None for models without a v3 attention gate (plain-nogate).
    """
    if getattr(model, "epistemic_gate_v3", None) is None:
        return None
    pa_g = pa_after_glimpse.clone()
    pa_g.imagine(action)
    ctx = pa_g.state.context
    flags = ctx[:, :, -1]
    t = ctx.shape[1]
    if isinstance(model, FixedHeadingConeWorldModel):
        odom = _relative_odometry_features(ctx[:, :, model.latent:model.latent + len(Action)])
        s_kj = (odom[..., 0] > 0.7).to(dtype=ctx.dtype)
    elif model.epistemic_gate_v3.startswith("selective"):
        h = model.token_in(ctx) + model.pos_emb[:, :t, :]
        s_kj = model._compute_selective_weights(h, ctx)
    else:
        s_kj = torch.ones((1, t, t), dtype=ctx.dtype)
    bias = _epistemic_v3_attn_bias(flags, s_kj, alpha=model.epistemic_v3_alpha)
    f = flags[0].tolist()
    trans = [k for k in range(1, len(f)) if f[k] > 0.0 and f[k - 1] < 0.5]
    if not trans or bias is None:
        return {"f_rec": None, "nats": [0.0] * t}
    k_rec = trans[-1]
    row = (-bias[0, 0, -1, :k_rec]).tolist()
    return {"f_rec": round(float(f[k_rec]), 4), "nats": [round(float(x), 3) for x in row]}


# --------------------------------------------------------------------------------------------
# Non-perpendicular viewing-angle episodes
# --------------------------------------------------------------------------------------------

def _make_angled_world(spec: su.TwoFactSpec, fa: int, fb: int, angle_rad: float, shape=DEFAULT_SHAPE) -> World:
    base_grid, color = build_map(spec.seed)
    grid = su.build_two_fact_grid(base_grid, spec.dir_a, spec.dir_b, fa, fb)
    w = World.__new__(World)
    w.seed = spec.seed
    w.shape = tuple(shape)
    w.variant = "standard"
    w.grid = grid
    w.color = color
    w.pose = (world_gen.MAP_SIZE / 2 + 0.5, world_gen.MAP_SIZE / 2 + 0.5, angle_rad % math.tau)
    return w


def _step_angle(base_dir: int, toward_dir: int, n_steps_15deg: int) -> tuple[float, Action]:
    """Angle shifted n 15-degree steps from base_dir toward toward_dir, and the matching turn action."""
    a_base = su.CARDINAL_DIRS[base_dir][2]
    diff = (toward_dir - base_dir) % 4
    sign = 1 if diff == 1 else -1  # +1 = RIGHT (+pi/12), -1 = LEFT (-pi/12)
    act = Action.RIGHT if sign > 0 else Action.LEFT
    ang = (a_base + sign * n_steps_15deg * (math.pi / 12.0)) % math.tau
    return ang, act


def verify_isolation(spec: su.TwoFactSpec, hid_inset_steps: int, vis_inset_steps: int, shape=DEFAULT_SHAPE) -> None:
    """Assert byte-for-byte isolation: the glimpse ignores the hidden gate and the side view ignores the visible gate."""
    hid_ang, _ = _step_angle(spec.hid_dir, spec.vis_dir, hid_inset_steps)
    vis_ang, _ = _step_angle(spec.vis_dir, spec.hid_dir, vis_inset_steps)
    fa0, fb0 = spec.f_a, spec.f_b
    fa_tv = (1 - fa0) if spec.vis_which == "A" else fa0
    fb_tv = (1 - fb0) if spec.vis_which == "B" else fb0
    fa_th = (1 - fa0) if spec.vis_which == "B" else fa0
    fb_th = (1 - fb0) if spec.vis_which == "A" else fb0
    obs = lambda fa, fb, ang: _make_angled_world(spec, fa, fb, ang, shape).observe()
    assert np.array_equal(obs(fa0, fb0, vis_ang), obs(fa_th, fb_th, vis_ang)), "glimpse shows the hidden gate"
    assert not np.array_equal(obs(fa0, fb0, vis_ang), obs(fa_tv, fb_tv, vis_ang)), "glimpse misses the visible gate"
    assert np.array_equal(obs(fa0, fb0, hid_ang), obs(fa_tv, fb_tv, hid_ang)), "side view shows the visible gate"
    assert not np.array_equal(obs(fa0, fb0, hid_ang), obs(fa_th, fb_th, hid_ang)), "side view misses the hidden gate"


def run_angle_episode(model, read_wall, spec: su.TwoFactSpec, *, hid_inset_steps: int,
                      vis_inset_steps: int, blind: int = 2, shape=DEFAULT_SHAPE,
                      position_matched: bool = True) -> dict:
    """One pixel-isolated episode with (6 - hid_inset - vis_inset) * 15 degrees between side view and glimpse.

    Memory world: wrong visible gate, right hidden gate (primary arm). After the glimpse the front
    copy turns back to the exact visible cardinal heading (4 dark steps in total) and the side copy
    turns to the exact hidden cardinal heading, so the wall readout is always axis-aligned.

    position_matched=True holds the first side view for (6 - n_turns) extra WAIT steps so that,
    as in the standard 90-degree episode, there are 7 observed tokens, the glimpse sits at token 9
    and the side query has 6 dark steps (turns, then WAITs). Without it, narrower angles also move
    the glimpse earlier in the 16-token window, which the timing sweep shows matters on its own.
    """
    n_turns = 6 - hid_inset_steps - vis_inset_steps
    assert n_turns >= 1
    hid_ang, act_h_to_v = _step_angle(spec.hid_dir, spec.vis_dir, hid_inset_steps)
    vis_ang, act_v_to_h = _step_angle(spec.vis_dir, spec.hid_dir, vis_inset_steps)
    act_back_to_vis = Action.LEFT if act_v_to_h == Action.RIGHT else Action.RIGHT

    fvm, fhm = 1 - spec.f_vis, spec.f_hid
    fa_m = fvm if spec.vis_which == "A" else fhm
    fb_m = fhm if spec.vis_which == "A" else fvm
    mem_w = _make_angled_world(spec, fa_m, fb_m, hid_ang, shape)
    ag = c.Agent(model)
    step = 0
    for _ in range((6 - n_turns) if position_matched else 0):
        ag.see(c.Observation(mem_w.observe(), step))
        ag.imagine(Action.WAIT)
        mem_w.advance(Action.WAIT)
        step += 1
    for _ in range(n_turns):
        ag.see(c.Observation(mem_w.observe(), step))
        ag.imagine(act_h_to_v)
        mem_w.advance(act_h_to_v)
        step += 1
    ag.see(c.Observation(mem_w.observe(), step))
    ag.imagine(Action.WAIT)
    mem_w.advance(Action.WAIT)
    step += 1
    n_obs = step
    for _ in range(blind):
        ag.imagine(Action.WAIT)
        mem_w.advance(Action.WAIT)
        step += 1

    tw = _make_angled_world(spec, spec.f_a, spec.f_b, vis_ang, shape)
    pa = ProvenanceAgent.from_blind_prefix(ag, policy="standard", observe_steps=n_obs)
    pa.agent.persistence = 0.0
    pa.see(c.Observation(tw.observe(), step))
    gate_front = _gate_penalties(model, pa, act_back_to_vis if vis_inset_steps > 0 else Action.WAIT)
    gate_side = _gate_penalties(model, pa, act_v_to_h)

    pa_v = pa.clone()
    for _ in range(vis_inset_steps):
        pa_v.imagine(act_back_to_vis)
    for _ in range(4 - vis_inset_steps):
        pa_v.imagine(Action.WAIT)
    pv = read_wall(pa_v)

    pa_h = pa.clone()
    for _ in range(6 - vis_inset_steps):
        pa_h.imagine(act_v_to_h)
    for _ in range(vis_inset_steps if position_matched else 0):
        pa_h.imagine(Action.WAIT)
    ph = read_wall(pa_h)

    vo = int((1 if pv >= 0.5 else 0) == spec.f_vis)
    ho = int((1 if ph >= 0.5 else 0) == spec.f_hid)
    out = {"vis": vo, "hid": ho, "joint": int(vo and ho), "p_vis": round(pv, 5), "p_hid": round(ph, 5)}
    if gate_front is not None:
        # key 0 = earliest side view; key n_turns = last pre-gap observed (front) view.
        # *_fq: penalty in force for the front query; *_sq: for the side query.
        out["nats_side0_sq"] = gate_side["nats"][0]
        out["nats_front_sq"] = gate_side["nats"][n_obs - 1]
        out["nats_side0_fq"] = gate_front["nats"][0]
        out["nats_front_fq"] = gate_front["nats"][n_obs - 1]
        out["f_rec"] = gate_front["f_rec"]
    return out


# --------------------------------------------------------------------------------------------
# One (model, seed) job
# --------------------------------------------------------------------------------------------

def run_job(model_id: str, seed: int, *, n_dev30: int = N_SELECTIVE_DEV30, n_angle: int = N_ANGLE_LAYOUTS,
            skip_dev28: bool = False, verify_iso: bool = False, n_dev28: int | None = None) -> dict:
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    model, snap = load_any_model(model_id, seed, "cpu")
    shape = tuple(snap["config"]["model"]["shape"])
    probe_seeds = list(range(c.SPLITS["probe_train"], c.SPLITS["probe_train"] + 150))
    _, probe, _ = dr.fit_dark_readouts(model, probe_seeds, blind=12, shape=shape)
    h_dim = model.hidden
    read_wall = lambda ag: float(probe(ag.features()[h_dim:]))
    specs_dev30 = su.build_counterbalanced_specs(DEV30_BASE, N_SELECTIVE_DEV30)[:n_dev30]
    specs_angles = su.build_counterbalanced_specs(DEV31_ANGLE_BASE, N_ANGLE_LAYOUTS)[:n_angle]

    job = {
        "model_id": model_id,
        "seed": seed,
        "parameters": int(sum(p.numel() for p in model.parameters())),
        "baseline_variant": snap.get("baseline_variant"),
        "dev30": {},
        "angles": {},
        "angles_shifted": {},
        "timing": {},
        "dev28": None,
        "conf_task_wholeframe": None,
        "pixel_isolation_verified": None,
    }
    conf_clean, conf_blank = [], []

    with torch.inference_mode():
        # 1. dev30 arms
        for arm_key, arm, vis_mode in DEV30_ARMS:
            rows = []
            for idx, spec in enumerate(specs_dev30):
                fvm, fhm = su.memory_facts_for_arm(spec, arm)
                tw = su.target_world_at_vis(spec, shape=shape)
                ag_pre, _, step0 = su.run_two_fact_prefix(model, spec, f_vis_mem=fvm, f_hid_mem=fhm,
                                                          blind=su.DEFAULT_BLIND, shape=shape)
                row = {"idx": idx}
                if arm_key == "vis_wrong_hid_right__partial":
                    ag_ph = copy.deepcopy(ag_pre)
                    for _ in range(su.TURN_STEPS_90):
                        ag_ph.imagine(spec.turn_vis_to_hid)
                    row["pre_ok"] = int((1 if read_wall(ag_ph) >= 0.5 else 0) == spec.f_hid)
                pa = ProvenanceAgent.from_blind_prefix(ag_pre, policy="standard", observe_steps=7)
                pa.agent.persistence = 0.0
                su.apply_glimpse(pa, tw, spec, step0, visibility=vis_mode)
                if vis_mode == "partial":
                    g_sq = _gate_penalties(model, pa, spec.turn_vis_to_hid)
                    g_fq = _gate_penalties(model, pa, Action.WAIT)
                    if g_sq is not None:
                        row.update({"nats_side0_sq": g_sq["nats"][0], "nats_front_sq": g_sq["nats"][6],
                                    "nats_side0_fq": g_fq["nats"][0], "nats_front_fq": g_fq["nats"][6],
                                    "f_rec": g_fq["f_rec"]})
                if model_id == "task-wholeframe" and arm_key in ("vis_wrong_hid_right__partial",
                                                                 "vis_wrong_hid_right__neither_visible"):
                    oc = pa.agent.state.obs_conf
                    if oc is not None:
                        (conf_clean if vis_mode == "partial" else conf_blank).append(float(oc.mean().item()))
                res = su.query_dark_beliefs_and_execute(pa, tw, spec, read_wall_fn=read_wall)
                row.update({
                    "vis": int(res["vis_correct"]),
                    "hid": int(res["hid_correct"]),
                    "joint": int(res["vis_correct"] and res["hid_correct"]),
                    "coll": int(res["route"]["collision_any"]),
                    "p_vis": round(float(res["p_vis_dark"]), 5),
                    "p_hid": round(float(res["p_hid_dark"]), 5),
                })
                rows.append(row)
            job["dev30"][arm_key] = rows

        # 2. viewing-angle sweep: position-matched (primary) and unpadded (angle and glimpse position both shift)
        n_iso = 0
        for aname, acfg in ANGLE_CONFIGS:
            rows, rows_shift = [], []
            for idx, spec in enumerate(specs_angles):
                if verify_iso:
                    verify_isolation(spec, shape=shape, **acfg)
                    n_iso += 1
                r = run_angle_episode(model, read_wall, spec, shape=shape, position_matched=True, **acfg)
                r["idx"] = idx
                rows.append(r)
                if aname != "deg90_cos0.00":
                    r2 = run_angle_episode(model, read_wall, spec, shape=shape, position_matched=False, **acfg)
                    r2["idx"] = idx
                    rows_shift.append(r2)
            job["angles"][aname] = rows
            if rows_shift:
                job["angles_shifted"][aname] = rows_shift
        if verify_iso:
            job["pixel_isolation_verified"] = {"episodes": n_iso, "angles": [a for a, _ in ANGLE_CONFIGS]}

        # 3. timing sweep (primary arm)
        for tname, tcfg in TIMING_REGIMES:
            rows = []
            for idx, spec in enumerate(specs_dev30):
                fvm, fhm = su.memory_facts_for_arm(spec, "vis_wrong_hid_right")
                tw = su.target_world_at_vis(spec, shape=shape)
                ag_pre, n_obs, step0 = run_timing_prefix(model, spec, f_vis_mem=fvm, f_hid_mem=fhm, shape=shape, **tcfg)
                pa = ProvenanceAgent.from_blind_prefix(ag_pre, policy="standard", observe_steps=n_obs)
                pa.agent.persistence = 0.0
                su.apply_glimpse(pa, tw, spec, step0, visibility="partial")
                res = su.query_dark_beliefs_and_execute(pa, tw, spec, read_wall_fn=read_wall)
                rows.append({"idx": idx, "vis": int(res["vis_correct"]), "hid": int(res["hid_correct"]),
                             "joint": int(res["vis_correct"] and res["hid_correct"])})
            job["timing"][tname] = rows

        # 4. dev28 stress + single-corridor navigation
        if not skip_dev28:
            kw = {} if n_dev28 is None else dict(n_single=n_dev28, n_pairs=n_dev28, n_audit=n_dev28)
            if n_dev28 is None:
                kw = dict(n_single=100, n_pairs=100, n_audit=DEV28_N_AUDIT)
            g28 = run_generalization_dev28(model, shape, probe, seed, gen_base=DEV28_BASE, **kw)
            stress = {}
            for cn in STRESS_CONDITIONS:
                rc = g28["deg_rows"][cn]
                opp = [r["don_b"] for r in rc if r["opp_dream"] == 1]
                confs = [r["conf"] for r in rc if r["conf"] is not None]
                stress[cn] = {
                    "own_brier": float(np.mean([r["own_b"] for r in rc])),
                    "opp_brier": float(np.mean(opp)) if opp else None,
                    "own_ret_pct": 100.0 * float(np.mean([r["own_acc"] for r in rc])),
                    "mean_conf": float(np.mean(confs)) if confs else None,
                }
            job["dev28"] = {
                "stress": stress,
                "nav_own_pct": 100.0 * float(np.mean([r["own_net"] for r in g28["nav_rows"]])),
                "nav_donor_pct": 100.0 * float(np.mean([r["donor_net"] for r in g28["nav_rows"]])),
            }

    if model_id == "task-wholeframe":
        job["conf_task_wholeframe"] = {"clean_glimpse": conf_clean, "blank_glimpse": conf_blank}
    job["elapsed_seconds"] = round(time.perf_counter() - t0, 1)
    return job


def _job_path(model_id: str, seed: int) -> Path:
    return JOB_DIR / f"{model_id}_s{seed}.json"


def _write_atomic(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj), encoding="utf-8")
    os.replace(tmp, path)


# --------------------------------------------------------------------------------------------
# Aggregation
# --------------------------------------------------------------------------------------------

def paired_bootstrap_pp(a_mat, b_mat, n_boot: int = 2000, seed: int = 42):
    """Layout-clustered paired bootstrap over worlds; inputs are [n_seeds, n_worlds] 0/1 matrices."""
    a = np.asarray(a_mat, dtype=np.float64)
    b = np.asarray(b_mat, dtype=np.float64)
    diff_w = (a - b).mean(axis=0) * 100.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff_w), size=(n_boot, len(diff_w)))
    lo, hi = np.percentile(diff_w[idx].mean(axis=1), [2.5, 97.5])
    return {"diff_pp": round(float(diff_w.mean()), 2), "ci95_pp": [round(float(lo), 2), round(float(hi), 2)]}


def _pct(rows, key):
    return 100.0 * float(np.mean([r[key] for r in rows]))


def _block(per_seed_rows: list[list[dict]], extra_keys=()) -> dict:
    out = {}
    for key in ("vis", "hid", "joint"):
        per_seed = [_pct(rs, key) for rs in per_seed_rows]
        out[f"{key}_pct"] = round(float(np.mean(per_seed)), 2)
        if key == "joint":
            out["per_seed_joint"] = [round(x, 2) for x in per_seed]
    for key in extra_keys:
        vals = [r[key] for rs in per_seed_rows for r in rs if r.get(key) is not None]
        if vals:
            out[f"mean_{key}"] = round(float(np.mean(vals)), 3)
    return out


def aggregate(models=None) -> dict:
    jobs = {}
    for p in sorted(JOB_DIR.glob("*_s*.json")):
        j = json.loads(p.read_text(encoding="utf-8"))
        jobs[(j["model_id"], j["seed"])] = j
    models = [m for m in (models or DEFAULT_MODELS) if all((m, s) in jobs for s in SEEDS)]
    missing = sorted({m for (m, s) in jobs} - set(models))

    report = {"complete_models": models, "incomplete_models": missing, "seeds": list(SEEDS),
              "dev30": {}, "angles": {}, "angles_shifted": {}, "timing": {}, "dev28": {}, "paired_ci": {}, "task_wholeframe_conf": None,
              "pixel_isolation_verified": None, "parameters": {}}
    for m in models:
        js = [jobs[(m, s)] for s in SEEDS]
        report["parameters"][m] = js[0]["parameters"]
        d30 = {}
        for arm_key, _, _ in DEV30_ARMS:
            blk = _block([j["dev30"][arm_key] for j in js], GATE_KEYS)
            if arm_key == "vis_wrong_hid_right__partial":
                rows = [r for j in js for r in j["dev30"][arm_key]]
                blk["coll_pct"] = round(_pct(rows, "coll"), 2)
                blk["pre_ok"] = int(sum(r["pre_ok"] for r in rows))
                blk["lost"] = int(sum(1 for r in rows if r["pre_ok"] and not r["hid"]))
                blk["gained"] = int(sum(1 for r in rows if (not r["pre_ok"]) and r["hid"]))
            d30[arm_key] = blk
        report["dev30"][m] = d30
        report["angles"][m] = {a: _block([j["angles"][a] for j in js], GATE_KEYS) for a, _ in ANGLE_CONFIGS}
        report["angles_shifted"][m] = {a: _block([j["angles_shifted"][a] for j in js], GATE_KEYS)
                                       for a, _ in ANGLE_CONFIGS if a != "deg90_cos0.00"}
        report["timing"][m] = {t: _block([j["timing"][t] for j in js]) for t, _ in TIMING_REGIMES}
        if all(j["dev28"] is not None for j in js):
            st = {}
            for cn in STRESS_CONDITIONS:
                vals = [j["dev28"]["stress"][cn] for j in js]
                st[cn] = {k: (round(float(np.mean([v[k] for v in vals])), 4) if vals[0][k] is not None else None)
                          for k in ("own_brier", "opp_brier", "own_ret_pct", "mean_conf")}
            report["dev28"][m] = {
                "stress": st,
                "nav_own_pct": round(float(np.mean([j["dev28"]["nav_own_pct"] for j in js])), 2),
                "nav_donor_pct": round(float(np.mean([j["dev28"]["nav_donor_pct"] for j in js])), 2),
            }
        if m == "task-wholeframe":
            cl = [x for j in js for x in j["conf_task_wholeframe"]["clean_glimpse"]]
            bl = [x for j in js for x in j["conf_task_wholeframe"]["blank_glimpse"]]
            report["task_wholeframe_conf"] = {
                "mean_clean": round(float(np.mean(cl)), 4), "std_clean": round(float(np.std(cl)), 4),
                "mean_blank": round(float(np.mean(bl)), 4), "std_blank": round(float(np.std(bl)), 4),
                "per_seed_mean_clean": [round(float(np.mean(j["conf_task_wholeframe"]["clean_glimpse"])), 4) for j in js],
            }
        for j in js:
            if j.get("pixel_isolation_verified"):
                report["pixel_isolation_verified"] = {"model": m, "seed": j["seed"], **j["pixel_isolation_verified"]}

    def mat(m, section, key, metric="joint"):
        src = (lambda j: j["dev30"][key]) if section == "dev30" else (lambda j: j[section][key])
        return [[r[metric] for r in src(jobs[(m, s)])] for s in SEEDS]

    pairs = [(a, b) for a in ("r3-selective", "fixed-heading-cone") for b in models if b != a]
    for a, b in pairs:
        if a not in models:
            continue
        report["paired_ci"][f"dev30_joint:{a}-{b}"] = paired_bootstrap_pp(
            mat(a, "dev30", "vis_wrong_hid_right__partial"), mat(b, "dev30", "vis_wrong_hid_right__partial"))
        for an, _ in ANGLE_CONFIGS:
            for metric in ("joint", "hid"):
                report["paired_ci"][f"angle_{metric}:{an}:{a}-{b}"] = paired_bootstrap_pp(
                    mat(a, "angles", an, metric), mat(b, "angles", an, metric))
    return report


# --------------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------------

def _run_all(models, seeds, workers: int) -> int:
    JOB_DIR.mkdir(parents=True, exist_ok=True)
    todo = []
    for m in models:
        for s in seeds:
            if _job_path(m, s).exists():
                print(f"[skip] {m} s{s} already done", flush=True)
                continue
            if m in BASELINES and not Path(f"runs/dev32-baselines/{m}/s{s}/sequence/step-003000.pt").exists():
                print(f"[wait] {m} s{s}: checkpoint missing, not scheduled", flush=True)
                continue
            todo.append((m, s))
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    running: list[tuple[subprocess.Popen, str, int, object]] = []
    failures = 0
    t0 = time.perf_counter()
    while todo or running:
        while todo and len(running) < workers:
            m, s = todo.pop(0)
            log = open(JOB_DIR / f"{m}_s{s}.log", "w", encoding="utf-8")
            cmd = [sys.executable, "-u", "-m", "scripts.dev33_eval_baselines_and_angles", "run", "--model", m, "--seed", str(s)]
            running.append((subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env), m, s, log))
            print(f"[start] {m} s{s}", flush=True)
        time.sleep(5)
        still = []
        for proc, m, s, log in running:
            rc = proc.poll()
            if rc is None:
                still.append((proc, m, s, log))
                continue
            log.close()
            ok = rc == 0 and _job_path(m, s).exists()
            failures += 0 if ok else 1
            print(f"[{'done' if ok else 'FAIL'}] {m} s{s} rc={rc} t={time.perf_counter() - t0:.0f}s", flush=True)
        running = still
    return failures


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--model", required=True)
    r.add_argument("--seed", type=int, required=True)
    r.add_argument("--n-dev30", type=int, default=N_SELECTIVE_DEV30)
    r.add_argument("--n-angle", type=int, default=N_ANGLE_LAYOUTS)
    r.add_argument("--n-dev28", type=int, default=None, help="smoke tests only")
    r.add_argument("--out", type=Path, default=None)
    a = sub.add_parser("all")
    a.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS))
    a.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    a.add_argument("--workers", type=int, default=6)
    g = sub.add_parser("aggregate")
    g.add_argument("--models", nargs="+", default=None)
    args = ap.parse_args()

    if args.cmd == "run":
        job = run_job(args.model, args.seed, n_dev30=args.n_dev30, n_angle=args.n_angle,
                      skip_dev28=args.model in SKIP_DEV28,
                      verify_iso=(args.model == "r3-selective" and args.seed == SEEDS[0]),
                      n_dev28=args.n_dev28)
        _write_atomic(args.out or _job_path(args.model, args.seed), job)
        print(f"wrote {args.model} s{args.seed} in {job['elapsed_seconds']}s", flush=True)
    elif args.cmd == "all":
        fails = _run_all(args.models, args.seeds, args.workers)
        report = aggregate()
        _write_atomic(OUT_DIR / "summary.json", report)
        print(f"summary: complete={report['complete_models']} incomplete={report['incomplete_models']} failures={fails}")
        sys.exit(1 if fails else 0)
    else:
        report = aggregate(args.models)
        _write_atomic(OUT_DIR / "summary.json", report)
        print(json.dumps({k: report[k] for k in ("complete_models", "incomplete_models")}))


if __name__ == "__main__":
    main()
