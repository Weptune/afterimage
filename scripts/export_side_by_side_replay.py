"""Export one deterministically selected side-by-side executed-action maze replay.

Written Selection Rule (applied to dev24_executed_nav, 5 seeds x 100 pairs = 500 trials):
  1. Restrict to donor-condition trials with a conflicting donor dream (opp_dream == True)
     and a real wall ahead at recontact (truth_0 == 1) where BOTH Ordinary Transformer
     (transformer-blind) and Native L0-Gate (transformer-l0gate) correctly predicted the
     wall immediately after the single real recontact frame (p_recontact > 0.5).
  2. Keep trials where Ordinary Transformer then suffered a physical wall collision during
     closed-loop dark execution (collision_any == True) while Native L0-Gate avoided the
     wall with zero collisions (collision_any == False).
  3. Among qualifying trials, pick the first by (seed, pair_idx) where the ordinary
     model's first physical collision occurs early (step <= 10) so the divergence is clear
     within a short replay. (Fallback: first qualifying trial by (seed, pair_idx).)

Outputs ``website/data/side_by_side_replay.json`` containing the full maze grid, step-by-step
camera frames, decoded model predictions, executed actions, physical poses, collision flags,
the exact written selection rule, qualifying counts, and the 5-seed aggregate dev24 table.
"""

from __future__ import annotations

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
from afterimage import matched_history as mh
from afterimage._vendor import world_gen
from afterimage.environment import Action
from afterimage.provenance import ProvenanceAgent
from afterimage.training import checkpoint
from scripts.executed_navigation_assay import BLIND, SEEDS, T_EXEC, _resolve_ckpt, execute_step, summarize_trace

RUNS_DIR = Path("runs/executed-nav-20261209")
SUMMARY_PATH = Path("docs/evidence/executed-nav-20261209/summary.json")
OUT_PATH = Path("website/data/side_by_side_replay.json")

WRITTEN_RULE = (
    "First dev24 conflicting-donor wall-start episode (sorted by seed, pair_idx) where both "
    "Ordinary Transformer and Native L0-Gate correctly identify the real wall on the 1-frame "
    "recontact (p_recontact > 0.5), Ordinary Transformer suffers an executed physical wall "
    "collision within dark steps 1..10, and Native L0-Gate completes all 20 dark steps collision-free."
)


def _u8_to_data_uri(img_u8: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(img_u8).save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _decode_u8(model, state) -> np.ndarray:
    with torch.inference_mode():
        dec = model.decode(state)[0].permute(1, 2, 0).clamp(0.0, 1.0).cpu().numpy()
    return np.clip(np.rint(dec * 255.0), 0, 255).astype(np.uint8)


def select_episode() -> tuple[dict, dict, int, int]:
    """Apply the written selection rule over saved dev24 episodes.jsonl files."""
    qualifying = []
    early_qualifying = []
    for seed in SEEDS:
        ord_rows = {
            (r["pair_idx"], r["condition"]): r
            for r in (json.loads(ln) for ln in (RUNS_DIR / "transformer-blind" / f"s{seed}" / "episodes.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip())
        }
        gate_rows = {
            (r["pair_idx"], r["condition"]): r
            for r in (json.loads(ln) for ln in (RUNS_DIR / "transformer-l0gate" / f"s{seed}" / "episodes.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip())
        }
        for pair_idx in range(100):
            ro = ord_rows[(pair_idx, "donor")]
            rg = gate_rows[(pair_idx, "donor")]
            if not (ro["opp_dream"] and rg["opp_dream"] and ro["truth_0"] == 1):
                continue
            if not (ro["p_recontact"] > 0.5 and rg["p_recontact"] > 0.5):
                continue
            if ro["collision_any"] and (not rg["collision_any"]):
                first_coll = next((s["t"] for s in ro["trace"] if s["blocked"]), 99)
                item = (seed, pair_idx, first_coll, ro, rg)
                qualifying.append(item)
                if first_coll <= 10:
                    early_qualifying.append(item)
    pool = early_qualifying if early_qualifying else qualifying
    if not pool:
        raise RuntimeError("No episode matched the written selection rule!")
    seed, pair_idx, first_coll, ro, rg = pool[0]
    return ro, rg, seed, len(qualifying)


def build_replay(seed: int, ro: dict, rg: dict, n_qualifying: int) -> dict:
    s_target = int(ro["target_seed"])
    s_donor = int(ro["donor_seed"])
    shape = (48, 64)
    probe_seeds = list(range(c.SPLITS["probe_train"], c.SPLITS["probe_train"] + 150))

    m_ord, _ = checkpoint(_resolve_ckpt("transformer-blind", seed), "cpu")
    m_gate, _ = checkpoint(_resolve_ckpt("transformer-l0gate", seed), "cpu")
    _, probe_ord, _ = dr.fit_dark_readouts(m_ord, probe_seeds, blind=BLIND, shape=shape)
    _, probe_gate, _ = dr.fit_dark_readouts(m_gate, probe_seeds, blind=BLIND, shape=shape)

    # Reconstruct donor prefix and target environment step-by-step
    rng = np.random.default_rng(s_target)
    obs_acts, dream_acts = c.action_plan(rng, BLIND)

    ev_t = c.Evaluator(s_target, shape)
    ev_d = c.Evaluator(s_donor, shape)
    ag_ord = c.Agent(m_ord, persistence=0.0)
    ag_gate = c.Agent(m_gate, persistence=0.0)

    def _p(ag, probe, m):
        return round(float(probe(ag.features()[m.hidden:])), 4)

    timeline = []
    # Phase 1: Observe (t = -16 .. -12, 5 frames / 4 actions on donor prefix; then blind drift)
    # Show target world's true pre-recontact pose AND donor dream frames cleanly:
    step = 0
    d_frame0 = ev_d.world.observe()
    t_frame0 = ev_t.world.observe()
    ag_ord.see(c.Observation(d_frame0, step))
    ag_gate.see(c.Observation(d_frame0, step))

    for i, a in enumerate(obs_acts):
        step += 1
        ev_d.world.advance(a)
        ev_t.world.advance(a)
        ag_ord.imagine(a)
        ag_gate.imagine(a)
        ag_ord.see(c.Observation(ev_d.world.observe(), step))
        ag_gate.see(c.Observation(ev_d.world.observe(), step))

    # Capture end of initial camera-on phase
    timeline.append({
        "idx": 0,
        "phase": "observe",
        "label": "Pre-gap memory (camera ON)",
        "camera_on": True,
        "camera_rgb": _u8_to_data_uri(ev_d.world.observe()),
        "ord": {"rgb": _u8_to_data_uri(_decode_u8(m_ord, ag_ord.state)), "p_wall": _p(ag_ord, probe_ord, m_ord), "action": "OBS", "pose": [round(v, 4) for v in ev_t.world.pose], "blocked": False},
        "gate": {"rgb": _u8_to_data_uri(_decode_u8(m_gate, ag_gate.state)), "p_wall": _p(ag_gate, probe_gate, m_gate), "action": "OBS", "pose": [round(v, 4) for v in ev_t.world.pose], "blocked": False},
    })

    # Phase 2: Blind drift (12 steps camera OFF) — sample steps 4, 8, 12 for crisp compact playback
    for bi, a in enumerate(dream_acts, start=1):
        step += 1
        ev_d.world.advance(a)
        ev_t.world.advance(a)
        ag_ord.imagine(a)
        ag_gate.imagine(a)
        if bi in (4, 8, 12):
            timeline.append({
                "idx": len(timeline),
                "phase": "blind",
                "label": f"Blind drift ({bi}/12, camera OFF)",
                "camera_on": False,
                "camera_rgb": None,
                "ord": {"rgb": _u8_to_data_uri(_decode_u8(m_ord, ag_ord.state)), "p_wall": _p(ag_ord, probe_ord, m_ord), "action": "DARK", "pose": [round(v, 4) for v in ev_t.world.pose], "blocked": False},
                "gate": {"rgb": _u8_to_data_uri(_decode_u8(m_gate, ag_gate.state)), "p_wall": _p(ag_gate, probe_gate, m_gate), "action": "DARK", "pose": [round(v, 4) for v in ev_t.world.pose], "blocked": False},
            })

    # Phase 3: Direct Recontact (R=1 real frame from target maze!)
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

    timeline.append({
        "idx": len(timeline),
        "phase": "recontact",
        "label": "Real frame arrives (R=1, camera ON)",
        "camera_on": True,
        "camera_rgb": _u8_to_data_uri(rec_frame),
        "ord": {"rgb": _u8_to_data_uri(_decode_u8(m_ord, pa_ord.state)), "p_wall": _p(pa_ord, probe_ord, m_ord), "action": "SEE", "pose": [round(v, 4) for v in pose0], "blocked": False},
        "gate": {"rgb": _u8_to_data_uri(_decode_u8(m_gate, pa_gate.state)), "p_wall": _p(pa_gate, probe_gate, m_gate), "action": "SEE", "pose": [round(v, 4) for v in pose0], "blocked": False},
    })

    # Phase 4: Camera OFF again -> Closed-loop executed simulator navigation (T_exec = 20)
    w_ord = copy.deepcopy(ev_t.world)
    w_gate = copy.deepcopy(ev_t.world)
    act_names = {int(Action.FORWARD): "FORWARD", int(Action.RIGHT): "TURN RIGHT", int(Action.LEFT): "TURN LEFT", int(Action.WAIT): "WAIT"}
    tr_ord, tr_gate = [], []
    for t in range(1, T_EXEC + 1):
        p_o = float(probe_ord(pa_ord.features()[m_ord.hidden:]))
        p_g = float(probe_gate(pa_gate.features()[m_gate.hidden:]))
        a_o = Action.RIGHT if p_o >= 0.5 else Action.FORWARD
        a_g = Action.RIGHT if p_g >= 0.5 else Action.FORWARD
        rgb_o = _u8_to_data_uri(_decode_u8(m_ord, pa_ord.state))
        rgb_g = _u8_to_data_uri(_decode_u8(m_gate, pa_gate.state))
        rec_o = execute_step(w_ord, a_o)
        rec_g = execute_step(w_gate, a_g)
        tr_ord.append(rec_o)
        tr_gate.append(rec_g)
        timeline.append({
            "idx": len(timeline),
            "phase": "exec_dark",
            "exec_t": t,
            "label": f"Dark step {t}/{T_EXEC} (camera OFF)",
            "camera_on": False,
            "camera_rgb": None,
            "ord": {
                "rgb": rgb_o,
                "p_wall": round(p_o, 4),
                "action": act_names[int(a_o)],
                "pose": rec_o["pose_after"],
                "ray_dist": rec_o["ray_dist_before"],
                "blocked": rec_o["blocked"],
                "step_dist": rec_o["step_dist"],
            },
            "gate": {
                "rgb": rgb_g,
                "p_wall": round(p_g, 4),
                "action": act_names[int(a_g)],
                "pose": rec_g["pose_after"],
                "ray_dist": rec_g["ray_dist_before"],
                "blocked": rec_g["blocked"],
                "step_dist": rec_g["step_dist"],
            },
        })
        pa_ord.imagine(a_o)
        pa_gate.imagine(a_g)

    sum_o = summarize_trace(tr_ord, pose0=pose0, truth_0=truth_0)
    sum_g = summarize_trace(tr_gate, pose0=pose0, truth_0=truth_0)
    assert sum_o["collision_any"] == ro["collision_any"]
    assert sum_g["collision_any"] == rg["collision_any"]
    assert [s["action"] for s in tr_ord] == [s["action"] for s in ro["trace"]]
    assert [s["action"] for s in tr_gate] == [s["action"] for s in rg["trace"]]

    agg = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    agg_table = []
    for key, label in (
        ("transformer-blind", "Ordinary Transformer"),
        ("transformer-tagged-redark", "Tagged + Redark"),
        ("transformer-l0gate", "Native L0-Gate"),
        ("transformer-blind-l0_flush", "L0-Flush (inference)"),
        ("blind-gru", "Blind-GRU"),
    ):
        a = agg["models"][key]["modes"]["latent"]["all"]
        o = agg["models"][key]["modes"]["latent"]["opp_dream"]
        agg_table.append({
            "key": key,
            "label": label,
            "opp_n_mean": round(o["n_mean"], 1),
            "opp_coll_own": round(o["own_collision_rate"] * 100, 1),
            "opp_coll_donor": round(o["donor_collision_rate"] * 100, 1),
            "opp_coll_pos_ci": o["delta_collision_pos_ci"],
            "opp_open_own": round(o["own_open_passage_rate"] * 100, 1),
            "opp_open_donor": round(o["donor_open_passage_rate"] * 100, 1),
            "opp_open_neg_ci": o["delta_open_passage_neg_ci"],
            "opp_net_own": round(o["own_net_success"] * 100, 1),
            "opp_net_donor": round(o["donor_net_success"] * 100, 1),
            "opp_net_delta": round(o["delta_net_success_mean"] * 100, 1),
            "opp_net_neg_ci": o["delta_net_success_neg_ci"],
            "all_net_own": round(a["own_net_success"] * 100, 1),
            "all_net_donor": round(a["donor_net_success"] * 100, 1),
            "all_net_neg_ci": a["delta_net_success_neg_ci"],
        })

    return {
        "written_selection_rule": WRITTEN_RULE,
        "n_qualifying_episodes_out_of_500": n_qualifying,
        "selected": {
            "seed": seed,
            "pair_idx": int(ro["pair_idx"]),
            "target_seed": s_target,
            "donor_seed": s_donor,
            "truth_0": truth_0,
            "ray_dist_0": float(ro["ray_dist_0"]),
            "ord_summary": sum_o,
            "gate_summary": sum_g,
        },
        "maze_grid": ev_t.world.grid.tolist(),
        "pose_0": [round(v, 5) for v in pose0],
        "timeline": timeline,
        "degenerate_controls": agg["degenerate_controls"],
        "aggregate_table": agg_table,
    }


def main() -> None:
    ro, rg, seed, n_qual = select_episode()
    payload = build_replay(seed, ro, rg, n_qual)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(payload)
    OUT_PATH.write_text(raw, encoding="utf-8")
    OUT_PATH.with_suffix(".js").write_text(f"window.AFTERIMAGE_REPLAY = {raw};\n", encoding="utf-8")
    sel = payload["selected"]
    print(
        f"Selected seed={sel['seed']} pair={sel['pair_idx']} (target={sel['target_seed']}, donor={sel['donor_seed']}) "
        f"from {n_qual} qualifying trials | ord coll_steps={sel['ord_summary']['collision_steps']} "
        f"| gate coll_steps={sel['gate_summary']['collision_steps']} | wrote {OUT_PATH}"
    )


if __name__ == "__main__":
    main()
