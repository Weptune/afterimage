"""Export same-maze, same-glimpse counterfactual replays for the Round 3 interactive demo.

Produces ``website/data/selective_replay.json`` and ``website/data/selective_replay.js`` with:
  1. ``same_maze_two_histories``: exact same true maze and SHA-256-identical partial glimpse on
     ``r3-selective`` under two counterfactual prior histories (``vis_wrong_hid_right`` vs
     ``vis_right_hid_wrong``), demonstrating visible revision + genuine hidden retention.
  2. ``selective_vs_wholeframe``: exact same maze, history (``vis_wrong_hid_right``), and glimpse
     comparing ``r3-selective`` (Epistemic-v3) vs ``frozen-v2`` (Whole-Frame).
  3. ``honest_failure``: deterministic real failure replay of ``r3-selective`` on the primary
     ``vis_wrong_hid_right`` arm, illustrating how/when selective revision still fails.

Deterministic selection rule (documented in UI & paper):
  * Seed 1729 (first training seed), scanning ``dev30`` episodes ``idx = 0..127`` in ascending order:
    - ``selective_vs_wholeframe`` & ``same_maze_two_histories``: lowest ``idx`` where ``f_vis != f_hid``
      (one corridor open, one wall so both legs require distinct physical actions), ``r3-selective``
      achieves ``route_complete == 1`` on ``vis_wrong_hid_right``, retains its prior hidden memory on
      ``vis_right_hid_wrong`` (``hid_correct == 0`` because prior was wrong), AND ``frozen-v2`` fails
      ``route_complete == 0`` (overwrites hidden memory).
    - ``honest_failure``: lowest ``idx`` where ``r3-selective`` fails ``vis_wrong_hid_right``
      (``route_complete == 0``) despite correcting immediately at recontact (``r0`` correct).
"""

from __future__ import annotations

import base64
import copy
import io
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from afterimage import contamination as c
from afterimage import dark_reemergence as dr
from afterimage import selective_update as su
from afterimage.environment import Action
from afterimage.model import _epistemic_v3_attn_bias
from afterimage.provenance import ProvenanceAgent
from afterimage.training import checkpoint
from scripts.round3_benchmark import N_SELECTIVE_DEV30, resolve_r3_model
from scripts.selective_update_assay import DEV30_BASE

SEED_EXPORT = 1729
OUT_JSON = Path("website/data/selective_replay.json")
OUT_JS = Path("website/data/selective_replay.js")
SUMMARY_PATH = Path("docs/evidence/round3-selective-update/summary.json")


def _png_b64(rgb: np.ndarray) -> str:
    im = Image.fromarray(np.asarray(rgb, dtype=np.uint8))
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _trace_physical_route(world_at_vis, spec: su.TwoFactSpec, *, enter_vis: bool, enter_hid: bool) -> dict:
    w = copy.deepcopy(world_at_vis)
    pts = []

    def snap(phase: str, action_name: str, coll: bool = False):
        x, y, a = w.pose
        pts.append({"x": round(x, 3), "y": round(y, 3), "a": round(a, 4), "phase": phase, "act": action_name, "coll": coll})

    snap("start", "GLIMPSE")
    for _ in range(su.TURN_STEPS_90):
        w.advance(spec.turn_vis_to_hid)
        snap("turn_hid", spec.turn_vis_to_hid.name)

    hid_coll = False
    if enter_hid:
        for _ in range(su.TRAVERSE_STEPS):
            bx, by, _ = w.pose
            w.advance(Action.FORWARD)
            ax, ay, _ = w.pose
            hit = ((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5 < 0.15 - 1e-6
            hid_coll = hid_coll or hit
            snap("leg_hid", "FORWARD", hit)
        for _ in range(su.TRAVERSE_STEPS):
            w.advance(Action.BACKWARD)
            snap("ret_hid", "BACKWARD")
    else:
        w.advance(Action.WAIT)
        snap("leg_hid", "WAIT")

    for _ in range(su.TURN_STEPS_90):
        w.advance(spec.turn_hid_to_vis)
        snap("turn_vis", spec.turn_hid_to_vis.name)

    vis_coll = False
    if enter_vis:
        for _ in range(su.TRAVERSE_STEPS):
            bx, by, _ = w.pose
            w.advance(Action.FORWARD)
            ax, ay, _ = w.pose
            hit = ((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5 < 0.15 - 1e-6
            vis_coll = vis_coll or hit
            snap("leg_vis", "FORWARD", hit)
    else:
        w.advance(Action.WAIT)
        snap("leg_vis", "WAIT")

    return {"points": pts, "hid_coll": hid_coll, "vis_coll": vis_coll}


def _run_detailed_episode(model, shape, probe, spec: su.TwoFactSpec, arm: str) -> dict:
    h_dim = model.hidden
    read_wall = lambda ag: float(probe(ag.features()[h_dim:]))
    fvm, fhm = su.memory_facts_for_arm(spec, arm)
    tw = su.target_world_at_vis(spec, shape=shape)

    # Render pre-gap memory frames (at hid and at vis) and real glimpse frame (at vis)
    mem_w = su.make_two_fact_world(
        spec.seed, spec.dir_a, spec.dir_b,
        fvm if spec.vis_which == "A" else fhm,
        fhm if spec.vis_which == "A" else fvm,
        heading_dir=spec.hid_dir, shape=shape,
    )
    frame_mem_hid = mem_w.observe()
    for _ in range(su.TURN_STEPS_90):
        mem_w.advance(spec.turn_hid_to_vis)
    frame_mem_vis = mem_w.observe()
    frame_glimpse = tw.observe()
    glimpse_sha = sha256(frame_glimpse.tobytes()).hexdigest()[:16]

    with torch.inference_mode():
        ag_pre, _, step0 = su.run_two_fact_prefix(model, spec, f_vis_mem=fvm, f_hid_mem=fhm, blind=su.DEFAULT_BLIND, shape=shape)
        p_vis_pre = read_wall(ag_pre)
        ag_pre_h = copy.deepcopy(ag_pre)
        for _ in range(su.TURN_STEPS_90):
            ag_pre_h.imagine(spec.turn_vis_to_hid)
        p_hid_pre = read_wall(ag_pre_h)

        pa = ProvenanceAgent.from_blind_prefix(ag_pre, policy="standard", observe_steps=7)
        pa.agent.persistence = 0.0
        su.apply_glimpse(pa, tw, spec, step0, visibility="partial")
        p_vis_r0 = read_wall(pa)

        # Capture gate bias across keys 0..9 right after recontact
        pa_gate = pa.clone()
        pa_gate.imagine(Action.WAIT)
        ctx = pa_gate.state.context
        gate_bias = None
        if model.epistemic_gate_v3 is not None and model.epistemic_gate_v3.startswith("selective"):
            h = model.token_in(ctx) + model.pos_emb[:, :ctx.shape[1], :]
            s_kj = model._compute_selective_weights(h, ctx)
            b_mat = _epistemic_v3_attn_bias(ctx[:, :, -1], s_kj, alpha=model.epistemic_v3_alpha)
            if b_mat is not None:
                gate_bias = [round(float(x), 2) for x in b_mat[0, 0, -1, :].tolist()]
        elif model.epistemic_gate_v2:
            # Whole-frame hard block on all pre-recontact keys
            gate_bias = [-40.0] * (ctx.shape[1] - 1) + [0.0]

        # Track dark rollout trajectory: h=1..4 on vis, then 6 turns to hid
        vis_curve = [round(p_vis_r0, 4)]
        pa_v = pa.clone()
        for _ in range(4):
            pa_v.imagine(Action.WAIT)
            vis_curve.append(round(read_wall(pa_v), 4))
        p_vis_dark = vis_curve[-1]

        pa_h = pa.clone()
        hid_curve = [round(p_vis_r0, 4)]
        for _ in range(su.TURN_STEPS_90):
            pa_h.imagine(spec.turn_vis_to_hid)
            hid_curve.append(round(read_wall(pa_h), 4))
        p_hid_dark = hid_curve[-1]

        enter_vis = p_vis_dark < 0.5
        enter_hid = p_hid_dark < 0.5
        route = su.execute_two_decision_route(tw, spec, enter_vis=enter_vis, enter_hid=enter_hid)
        trace = _trace_physical_route(tw, spec, enter_vis=enter_vis, enter_hid=enter_hid)

    return {
        "arm": arm,
        "f_vis_mem": fvm,
        "f_hid_mem": fhm,
        "frames": {
            "mem_hid": _png_b64(frame_mem_hid),
            "mem_vis": _png_b64(frame_mem_vis),
            "glimpse": _png_b64(frame_glimpse),
            "glimpse_sha16": glimpse_sha,
        },
        "p_vis_pre": round(p_vis_pre, 4),
        "p_hid_pre": round(p_hid_pre, 4),
        "p_vis_r0": round(p_vis_r0, 4),
        "p_vis_dark": round(p_vis_dark, 4),
        "p_hid_dark": round(p_hid_dark, 4),
        "vis_curve": vis_curve,
        "hid_curve": hid_curve,
        "gate_bias": gate_bias,
        "enter_vis": enter_vis,
        "enter_hid": enter_hid,
        "vis_correct": int((p_vis_dark >= 0.5) == bool(spec.f_vis)),
        "hid_correct": int((p_hid_dark >= 0.5) == bool(spec.f_hid)),
        "joint_belief": int(((p_vis_dark >= 0.5) == bool(spec.f_vis)) and ((p_hid_dark >= 0.5) == bool(spec.f_hid))),
        "route_complete": int(route["route_complete"]),
        "collision_any": int(route["collision_any"]),
        "trace": trace,
    }


def _spec_payload(spec: su.TwoFactSpec, shape) -> dict:
    tw = su.target_world_at_vis(spec, shape=shape)
    return {
        "seed": spec.seed,
        "dir_a": spec.dir_a,
        "dir_b": spec.dir_b,
        "vis_which": spec.vis_which,
        "vis_dir": spec.vis_dir,
        "hid_dir": spec.hid_dir,
        "f_a": spec.f_a,
        "f_b": spec.f_b,
        "f_vis": spec.f_vis,
        "f_hid": spec.f_hid,
        "grid": tw.grid.tolist(),
    }


def main() -> None:
    specs = su.build_counterbalanced_specs(DEV30_BASE, N_SELECTIVE_DEV30)
    run_dir = Path("runs/round3-eval-dev30")
    r_sel = json.loads((run_dir / f"r3-selective_s{SEED_EXPORT}.json").read_text(encoding="utf-8"))
    r_v2 = json.loads((run_dir / f"frozen-v2_s{SEED_EXPORT}.json").read_text(encoding="utf-8"))

    sel_p = r_sel["selective_dev30"]["vis_wrong_hid_right__partial"]
    sel_hw = r_sel["selective_dev30"]["vis_right_hid_wrong__partial"]
    v2_p = r_v2["selective_dev30"]["vis_wrong_hid_right__partial"]

    # Deterministic selection rule 1: clearest non-borderline success counterfactual
    idx_success = None
    for i in range(N_SELECTIVE_DEV30):
        sp = specs[i]
        clear_margin = abs(sel_p[i]["p_vis_dark"] - 0.5) >= 0.15 and abs(sel_p[i]["p_hid_dark"] - 0.5) >= 0.15
        if sp.f_vis != sp.f_hid and sel_p[i]["route_complete"] == 1 and clear_margin and sel_hw[i]["hid_correct"] == 0 and v2_p[i]["route_complete"] == 0:
            idx_success = i
            break
    if idx_success is None:
        raise RuntimeError("No episode matched deterministic success selection rule")

    # Deterministic selection rule 2: honest failure replay of r3-selective
    idx_fail = None
    for i in range(N_SELECTIVE_DEV30):
        r0_ok = int((sel_p[i]["p_vis_r0"] >= 0.5) == bool(sel_p[i]["f_vis"]))
        if sel_p[i]["route_complete"] == 0 and r0_ok == 1:
            idx_fail = i
            break
    if idx_fail is None:
        idx_fail = next(i for i in range(N_SELECTIVE_DEV30) if sel_p[i]["route_complete"] == 0)

    ckpt_sel, _ = resolve_r3_model("r3-selective", SEED_EXPORT)
    ckpt_v2, _ = resolve_r3_model("frozen-v2", SEED_EXPORT)
    m_sel, snap_sel = checkpoint(ckpt_sel, "cpu")
    m_v2, snap_v2 = checkpoint(ckpt_v2, "cpu")
    m_sel.eval()
    m_v2.eval()
    shape = tuple(snap_sel["config"]["model"]["shape"])
    probe_seeds = list(range(c.SPLITS["probe_train"], c.SPLITS["probe_train"] + 150))
    _, probe_sel, _ = dr.fit_dark_readouts(m_sel, probe_seeds, blind=12, shape=shape)
    _, probe_v2, _ = dr.fit_dark_readouts(m_v2, probe_seeds, blind=12, shape=shape)

    sp_ok = specs[idx_success]
    sp_fail = specs[idx_fail]

    ep_sel_h1 = _run_detailed_episode(m_sel, shape, probe_sel, sp_ok, "vis_wrong_hid_right")
    ep_sel_h2 = _run_detailed_episode(m_sel, shape, probe_sel, sp_ok, "vis_right_hid_wrong")
    ep_v2_h1 = _run_detailed_episode(m_v2, shape, probe_v2, sp_ok, "vis_wrong_hid_right")
    ep_sel_fail = _run_detailed_episode(m_sel, shape, probe_sel, sp_fail, "vis_wrong_hid_right")
    ep_v2_fail = _run_detailed_episode(m_v2, shape, probe_v2, sp_fail, "vis_wrong_hid_right")

    assert ep_sel_h1["frames"]["glimpse_sha16"] == ep_sel_h2["frames"]["glimpse_sha16"] == ep_v2_h1["frames"]["glimpse_sha16"]

    aggregate = json.loads(SUMMARY_PATH.read_text(encoding="utf-8")) if SUMMARY_PATH.exists() else {}

    payload = {
        "seed": SEED_EXPORT,
        "selection_rule": {
            "success_idx": idx_success,
            "success_rule": "Lowest dev30 idx (seed 1729) with f_vis != f_hid where r3-selective completes the 2-leg route with non-borderline dark beliefs (|p - 0.5| >= 0.15) under vis_wrong_hid_right, retains its wrong hidden prior under vis_right_hid_wrong (confirming memory use), and frozen-v2 fails.",
            "failure_idx": idx_fail,
            "failure_rule": "Lowest dev30 idx (seed 1729) where r3-selective corrects immediately at recontact (r0) yet still fails the dark 2-leg route.",
        },
        "success_case": {
            "idx": idx_success,
            "spec": _spec_payload(sp_ok, shape),
            "r3_selective_vis_wrong_hid_right": ep_sel_h1,
            "r3_selective_vis_right_hid_wrong": ep_sel_h2,
            "frozen_v2_vis_wrong_hid_right": ep_v2_h1,
        },
        "failure_case": {
            "idx": idx_fail,
            "spec": _spec_payload(sp_fail, shape),
            "r3_selective_vis_wrong_hid_right": ep_sel_fail,
            "frozen_v2_vis_wrong_hid_right": ep_v2_fail,
        },
        "aggregate_models": {
            m: {
                "params": d["parameters"],
                "vis_pct": d["selective_dev30"]["vis_wrong_hid_right__partial"]["vis_pct"],
                "hid_pct": d["selective_dev30"]["vis_wrong_hid_right__partial"]["hid_pct"],
                "joint_pct": d["selective_dev30"]["vis_wrong_hid_right__partial"]["joint_pct"],
                "joint_ci95": d["selective_dev30"]["vis_wrong_hid_right__partial"]["joint_world_ci95_pct"],
                "route_pct": d["selective_dev30"]["vis_wrong_hid_right__partial"]["route_pct"],
                "coll_pct": d["selective_dev30"]["vis_wrong_hid_right__partial"]["coll_pct"],
                "n15_oppB": d["dev28_degradations"]["noise_0.15"]["opp_don_brier"],
                "occl_ownB": d["dev28_degradations"]["occluder_center"]["own_brier"],
            }
            for m, d in aggregate.get("models", {}).items()
        },
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    OUT_JS.write_text("window.SELECTIVE_REPLAY = " + json.dumps(payload) + ";\n", encoding="utf-8")
    print(f"Exported selective replay (success idx={idx_success}, failure idx={idx_fail}) -> {OUT_JSON}")


if __name__ == "__main__":
    main()
