"""Export one deterministically selected side-by-side executed-action maze replay.

Supports both development (`dev24`) and locked confirmatory Cohort A (`--cohort-a`, default),
following the exact preregistered selection rule in ``docs/preregistration_draft.md`` Section 4.5:

Written Selection Rule (applied to locked Cohort A, 5 seeds x 200 pairs = 1,000 trials):
  1. Restrict to donor-condition trials with a conflicting donor dream (opp_dream == True)
     and a real wall ahead at recontact (truth_0 == 1) where BOTH Ordinary Transformer
     (transformer-blind) and Native L0-Gate (transformer-l0gate) correctly predicted the
     wall immediately after the single real recontact frame (p_recontact > 0.5).
  2. Keep trials where Ordinary Transformer then suffered a physical wall collision during
     closed-loop dark execution (collision_any == True) within dark steps 1..10 while
     Native L0-Gate completed all 20 dark steps collision-free (collision_any == False).
  3. Pick the first qualifying trial sorted deterministically by (seed, pair_idx).

Outputs ``website/data/side_by_side_replay.{json,js}`` containing the full maze grid,
step-by-step camera frames, decoded model predictions, executed actions, physical poses,
collision flags, written selection rule, qualifying counts, and the locked Cohort A + B
confirmatory aggregate table.
"""

from __future__ import annotations

import argparse
import base64
import copy
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from afterimage import contamination as c
from afterimage import dark_reemergence as dr
from afterimage.environment import Action
from afterimage.provenance import ProvenanceAgent
from afterimage.training import checkpoint
from scripts.executed_navigation_assay import BLIND, SEEDS, T_EXEC, _resolve_ckpt, execute_step, summarize_trace

COHORT_A_NAV_DIR = Path("runs/final-v2-cohortA/executed_nav")
CONFIRMATORY_PRIMARY_PATH = Path("docs/evidence/confirmatory-final/primary_table.json")
OUT_PATH = Path("website/data/side_by_side_replay.json")

WRITTEN_RULE_COHORT_A = (
    "First locked Cohort A conflicting-donor wall-start episode (sorted by seed, pair_idx) "
    "where both Ordinary Transformer and Native L0-Gate correctly identify the real wall on "
    "the 1-frame recontact (p_recontact > 0.5), Ordinary Transformer suffers an executed "
    "physical wall collision within dark steps 1..10, and Native L0-Gate completes all 20 dark "
    "steps collision-free."
)


def _u8_to_data_uri(img_u8: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(img_u8).save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _decode_u8(model, state) -> np.ndarray:
    with torch.inference_mode():
        dec = model.decode(state)[0].permute(1, 2, 0).clamp(0.0, 1.0).cpu().numpy()
    return np.clip(np.rint(dec * 255.0), 0, 255).astype(np.uint8)


def _simulate_pair(m_ord, probe_ord, m_gate, probe_gate, s_target: int, s_donor: int, *, capture_frames: bool):
    shape = (48, 64)
    rng = np.random.default_rng(s_target)
    obs_acts, dream_acts = c.action_plan(rng, BLIND)
    ev_t = c.Evaluator(s_target, shape)
    ev_d = c.Evaluator(s_donor, shape)
    ag_ord = c.Agent(m_ord, persistence=0.0)
    ag_gate = c.Agent(m_gate, persistence=0.0)
    _p = lambda ag, pr, m: round(float(pr(ag.features()[m.hidden:])), 4)

    step = 0
    ag_ord.see(c.Observation(ev_d.world.observe(), step))
    ag_gate.see(c.Observation(ev_d.world.observe(), step))
    for a in obs_acts:
        step += 1
        ev_d.world.advance(a)
        ev_t.world.advance(a)
        ag_ord.imagine(a)
        ag_gate.imagine(a)
        ag_ord.see(c.Observation(ev_d.world.observe(), step))
        ag_gate.see(c.Observation(ev_d.world.observe(), step))

    timeline = []
    if capture_frames:
        timeline.append({
            "idx": 0, "phase": "observe", "label": "Pre-gap memory (camera ON)",
            "camera_on": True, "camera_rgb": _u8_to_data_uri(ev_d.world.observe()),
            "ord": {"rgb": _u8_to_data_uri(_decode_u8(m_ord, ag_ord.state)), "p_wall": _p(ag_ord, probe_ord, m_ord), "action": "OBS", "pose": [round(v, 4) for v in ev_t.world.pose], "blocked": False},
            "gate": {"rgb": _u8_to_data_uri(_decode_u8(m_gate, ag_gate.state)), "p_wall": _p(ag_gate, probe_gate, m_gate), "action": "OBS", "pose": [round(v, 4) for v in ev_t.world.pose], "blocked": False},
        })

    for bi, a in enumerate(dream_acts, start=1):
        step += 1
        ev_d.world.advance(a)
        ev_t.world.advance(a)
        ag_ord.imagine(a)
        ag_gate.imagine(a)
        if capture_frames and bi in (4, 8, 12):
            timeline.append({
                "idx": len(timeline), "phase": "blind", "label": f"Blind drift ({bi}/12, camera OFF)",
                "camera_on": False, "camera_rgb": None,
                "ord": {"rgb": _u8_to_data_uri(_decode_u8(m_ord, ag_ord.state)), "p_wall": _p(ag_ord, probe_ord, m_ord), "action": "DARK", "pose": [round(v, 4) for v in ev_t.world.pose], "blocked": False},
                "gate": {"rgb": _u8_to_data_uri(_decode_u8(m_gate, ag_gate.state)), "p_wall": _p(ag_gate, probe_gate, m_gate), "action": "DARK", "pose": [round(v, 4) for v in ev_t.world.pose], "blocked": False},
            })

    pose0 = tuple(ev_t.world.pose)
    truth_0 = int(ev_t.wall_ahead())
    rec_frame = ev_t.world.observe()
    obs_rec = c.Observation(rec_frame, step + 1)
    pa_ord = ProvenanceAgent.from_blind_prefix(ag_ord, policy="standard")
    pa_gate = ProvenanceAgent.from_blind_prefix(ag_gate, policy="standard")
    pa_ord.agent.persistence = 0.0
    pa_gate.agent.persistence = 0.0
    pa_ord.see(obs_rec)
    pa_gate.see(obs_rec)
    p_rec_ord = float(probe_ord(pa_ord.features()[m_ord.hidden:]))
    p_rec_gate = float(probe_gate(pa_gate.features()[m_gate.hidden:]))

    if capture_frames:
        timeline.append({
            "idx": len(timeline), "phase": "recontact", "label": "Real frame arrives (R=1, camera ON)",
            "camera_on": True, "camera_rgb": _u8_to_data_uri(rec_frame),
            "ord": {"rgb": _u8_to_data_uri(_decode_u8(m_ord, pa_ord.state)), "p_wall": round(p_rec_ord, 4), "action": "SEE", "pose": [round(v, 4) for v in pose0], "blocked": False},
            "gate": {"rgb": _u8_to_data_uri(_decode_u8(m_gate, pa_gate.state)), "p_wall": round(p_rec_gate, 4), "action": "SEE", "pose": [round(v, 4) for v in pose0], "blocked": False},
        })

    w_ord, w_gate = copy.deepcopy(ev_t.world), copy.deepcopy(ev_t.world)
    act_names = {int(Action.FORWARD): "FORWARD", int(Action.RIGHT): "TURN RIGHT", int(Action.LEFT): "TURN LEFT", int(Action.WAIT): "WAIT"}
    tr_ord, tr_gate = [], []
    for t in range(1, T_EXEC + 1):
        p_o = float(probe_ord(pa_ord.features()[m_ord.hidden:]))
        p_g = float(probe_gate(pa_gate.features()[m_gate.hidden:]))
        a_o = Action.RIGHT if p_o >= 0.5 else Action.FORWARD
        a_g = Action.RIGHT if p_g >= 0.5 else Action.FORWARD
        rgb_o = _u8_to_data_uri(_decode_u8(m_ord, pa_ord.state)) if capture_frames else None
        rgb_g = _u8_to_data_uri(_decode_u8(m_gate, pa_gate.state)) if capture_frames else None
        rec_o = execute_step(w_ord, a_o)
        rec_g = execute_step(w_gate, a_g)
        tr_ord.append(rec_o)
        tr_gate.append(rec_g)
        if capture_frames:
            timeline.append({
                "idx": len(timeline), "phase": "exec_dark", "exec_t": t, "label": f"Dark step {t}/{T_EXEC} (camera OFF)",
                "camera_on": False, "camera_rgb": None,
                "ord": {"rgb": rgb_o, "p_wall": round(p_o, 4), "action": act_names[int(a_o)], "pose": rec_o["pose_after"], "ray_dist": rec_o["ray_dist_before"], "blocked": rec_o["blocked"], "step_dist": rec_o["step_dist"]},
                "gate": {"rgb": rgb_g, "p_wall": round(p_g, 4), "action": act_names[int(a_g)], "pose": rec_g["pose_after"], "ray_dist": rec_g["ray_dist_before"], "blocked": rec_g["blocked"], "step_dist": rec_g["step_dist"]},
            })
        pa_ord.imagine(a_o)
        pa_gate.imagine(a_g)

    sum_o = summarize_trace(tr_ord, pose0=pose0, truth_0=truth_0)
    sum_g = summarize_trace(tr_gate, pose0=pose0, truth_0=truth_0)
    first_coll = next((i + 1 for i, s in enumerate(tr_ord) if s["blocked"]), 99)
    return {
        "p_rec_ord": p_rec_ord, "p_rec_gate": p_rec_gate, "first_coll": first_coll,
        "sum_o": sum_o, "sum_g": sum_g, "truth_0": truth_0,
        "maze_grid": ev_t.world.grid.tolist(), "pose_0": [round(v, 5) for v in pose0],
        "timeline": timeline,
    }


def export_cohort_a() -> dict:
    """Deterministically select & export the locked Cohort A showcase replay + Cohort A & B table."""
    probe_seeds = list(range(c.SPLITS["probe_train"], c.SPLITS["probe_train"] + 150))
    shape = (48, 64)

    # Candidate pre-filter directly from locked Cohort A JSONL rows
    candidates = []
    for seed in SEEDS:
        ord_rows = {
            r["pair_idx"]: r
            for r in (json.loads(ln) for ln in (COHORT_A_NAV_DIR / f"transformer-blind__s{seed}.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip())
            if r["mode"] == "latent" and r["condition"] == "donor"
        }
        gate_rows = {
            r["pair_idx"]: r
            for r in (json.loads(ln) for ln in (COHORT_A_NAV_DIR / f"transformer-l0gate__s{seed}.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip())
            if r["mode"] == "latent" and r["condition"] == "donor"
        }
        for pair_idx in sorted(ord_rows.keys()):
            ro, rg = ord_rows[pair_idx], gate_rows[pair_idx]
            if ro["opp_dream"] and rg["opp_dream"] and ro["truth_0"] == 1 and ro["collision_any"] and (not rg["collision_any"]):
                candidates.append((seed, pair_idx, ro, rg))

    # Replay candidates in exact (seed, pair_idx) order to find the FIRST matching p_recontact > 0.5 & first_coll <= 10
    selected_pack = None
    model_cache = {}
    for seed, pair_idx, ro, rg in candidates:
        if seed not in model_cache:
            mo, _ = checkpoint(_resolve_ckpt("transformer-blind", seed), "cpu")
            mg, _ = checkpoint(_resolve_ckpt("transformer-l0gate", seed), "cpu")
            _, po, _ = dr.fit_dark_readouts(mo, probe_seeds, blind=BLIND, shape=shape)
            _, pg, _ = dr.fit_dark_readouts(mg, probe_seeds, blind=BLIND, shape=shape)
            model_cache[seed] = (mo, po, mg, pg)
        mo, po, mg, pg = model_cache[seed]
        res = _simulate_pair(mo, po, mg, pg, int(ro["target_seed"]), int(ro["donor_seed"]), capture_frames=False)
        assert res["sum_o"]["collision_any"] == ro["collision_any"]
        assert res["sum_g"]["collision_any"] == rg["collision_any"]
        if res["p_rec_ord"] > 0.5 and res["p_rec_gate"] > 0.5 and res["first_coll"] <= 10:
            full = _simulate_pair(mo, po, mg, pg, int(ro["target_seed"]), int(ro["donor_seed"]), capture_frames=True)
            selected_pack = (seed, pair_idx, ro, rg, full)
            break

    if selected_pack is None:
        raise RuntimeError("No Cohort A candidate satisfied the written selection rule!")

    seed, pair_idx, ro, rg, full = selected_pack
    pt = json.loads(CONFIRMATORY_PRIMARY_PATH.read_text(encoding="utf-8"))
    ca, cb, ag = pt["cohort_A"], pt["cohort_B"], pt["agreement"]

    agg_table = []
    for key, label in (
        ("transformer-blind", "Ordinary Transformer"),
        ("transformer-tagged-redark", "Tagged + Redark"),
        ("transformer-l0gate", "Native L0-Gate"),
        ("transformer-blind-l0_flush", "L0-Flush (inference)"),
        ("blind-gru", "Blind-GRU"),
    ):
        a_ep1 = ca["models"][key]["natural_recurrence"]
        b_ep1 = cb["models"][key]["natural_recurrence"]
        a_all, b_all = ca["models"][key]["nav_all"], cb["models"][key]["nav_all"]
        a_opp, b_opp = ca["models"][key]["nav_opp"], cb["models"][key]["nav_opp"]
        agg_table.append({
            "key": key,
            "label": label,
            "ep1_uncond_a": round(a_ep1["uncond_rec_h8_mean"] * 100, 2),
            "ep1_uncond_b": round(b_ep1["uncond_rec_h8_mean"] * 100, 2),
            "ep1_cond_a": round(a_ep1["cond_rec_h8_pooled"] * 100, 1),
            "ep1_cond_b": round(b_ep1["cond_rec_h8_pooled"] * 100, 1),
            "opp_net_a_own": round(a_opp["own_net_mean"] * 100, 1),
            "opp_net_a_don": round(a_opp["donor_net_mean"] * 100, 1),
            "opp_net_a_delta": round(a_opp["delta_net_mean"] * 100, 1),
            "opp_net_b_own": round(b_opp["own_net_mean"] * 100, 1),
            "opp_net_b_don": round(b_opp["donor_net_mean"] * 100, 1),
            "opp_net_b_delta": round(b_opp["delta_net_mean"] * 100, 1),
            "all_net_a_delta": round(a_all["delta_net_mean"] * 100, 1),
            "all_net_b_delta": round(b_all["delta_net_mean"] * 100, 1),
        })

    return {
        "source_cohort": "Locked Cohort A (2000000..2000399)",
        "manifest_lock_sha256": ag["manifest_lock_sha256"],
        "overall_status": ag["overall_status"],
        "ep1_confirmed": bool(ag["both_cohorts_agreed"]["ep1_baseline_harm_pass"] and ag["both_cohorts_agreed"]["ep1_gate_mitigation_pass"]),
        "ep2_confirmed": bool(ag["both_cohorts_agreed"]["ep2_baseline_harm_pass"] and ag["both_cohorts_agreed"]["ep2_gate_mitigation_pass"] and ag["both_cohorts_agreed"]["ep2_degenerate_controls_pass"]),
        "written_selection_rule": WRITTEN_RULE_COHORT_A,
        "n_candidate_wall_divergences_out_of_1000": len(candidates),
        "selected": {
            "seed": seed,
            "pair_idx": int(pair_idx),
            "target_seed": int(ro["target_seed"]),
            "donor_seed": int(ro["donor_seed"]),
            "truth_0": full["truth_0"],
            "ord_summary": full["sum_o"],
            "gate_summary": full["sum_g"],
        },
        "maze_grid": full["maze_grid"],
        "pose_0": full["pose_0"],
        "timeline": full["timeline"],
        "degenerate_controls": {"A": ca["degenerate_controls"], "B": cb["degenerate_controls"]},
        "aggregate_table": agg_table,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cohort-a", action="store_true", default=True)
    args = ap.parse_args()
    payload = export_cohort_a()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(payload)
    OUT_PATH.write_text(raw, encoding="utf-8")
    OUT_PATH.with_suffix(".js").write_text(f"window.AFTERIMAGE_REPLAY = {raw};\n", encoding="utf-8")
    sel = payload["selected"]
    print(
        f"Selected LOCKED Cohort A seed={sel['seed']} pair={sel['pair_idx']} "
        f"(target={sel['target_seed']}, donor={sel['donor_seed']}) from {payload['n_candidate_wall_divergences_out_of_1000']} "
        f"wall-divergence pairs | ord coll_steps={sel['ord_summary']['collision_steps']} "
        f"| gate coll_steps={sel['gate_summary']['collision_steps']} | wrote {OUT_PATH}"
    )


if __name__ == "__main__":
    main()
