"""Zero-retrain mechanistic diagnostics for Afterimage (strictly development worlds + archived row audit).

Measures four reviewer-requested diagnostics without touching locked Cohorts C/D inference or any manifest file:
  1. Agreeing vs. contradicted front-view gate suppression (vis_wrong_hid_right vs. vis_right_hid_wrong / both_right)
     across all 128 dev30 layouts x 5 seeds, plus full key-by-key heatmap trace on Replay 10 (s1729, idx 10).
  2. Diagnosis of wrong-to-right hidden readout flips (e.g. 41/123 on C, 23/98 on D) from archived Cohort C/D rows,
     testing whether pre-glimpse front belief (f_vis_mem) bleeds into the side readout when f_vis_mem != f_hid.
  3. Timing & positional-shortcut probe on dev30 (varied blind gap & extra pre-gap frames) comparing
     r3-selective, r3-sel-no-motor, and r3-sel-no-content, plus context-window eviction (blind=4).
"""
from __future__ import annotations

import copy
import json
import zipfile
from pathlib import Path

import numpy as np
import torch

from afterimage import contamination as c
from afterimage import dark_reemergence as dr
from afterimage import selective_update as su
from afterimage.environment import Action, DEFAULT_SHAPE
from afterimage.model import _epistemic_v3_attn_bias
from afterimage.provenance import ProvenanceAgent
from afterimage.training import checkpoint
from scripts.round3_benchmark import N_SELECTIVE_DEV30, resolve_r3_model
from scripts.selective_update_assay import DEV30_BASE

SEEDS = (1729, 1730, 1731, 1732, 1733)
OUT_DIR = Path("docs/evidence/dev31-mechanistic-audit")


def audit_wrong_to_right_flips_cd() -> dict:
    """Audit archived Cohort C & D rows to explain wrong-to-right hidden readout flips."""
    out = {}
    with zipfile.ZipFile("paper/afterimage-cd-rows.zip") as z:
        for coh in ("C", "D"):
            coh_res = {}
            for m in ("r3-selective", "r3-enc-conf", "r3-sel-no-motor", "r3-sel-no-content"):
                stats = {
                    "same_truth_fvis_eq_fhid": {"pre_wrong": 0, "gained": 0, "pre_right": 0, "lost": 0, "p_hid_pre_sum": 0.0, "n": 0},
                    "diff_truth_fvis_ne_fhid": {"pre_wrong": 0, "gained": 0, "pre_right": 0, "lost": 0, "p_hid_pre_sum": 0.0, "n": 0},
                }
                # Check bias of p_hid_pre toward f_vis_mem (the pre-glimpse front wall)
                bleed = {"f_vis_mem_0": [], "f_vis_mem_1": []}
                post_bleed = {"f_vis_0": [], "f_vis_1": []}
                for s in SEEDS:
                    d = json.loads(z.read(f"runs/final-r3-cohort{coh}/{m}_s{s}.json").decode())
                    for r in d["selective_dev30"]["vis_wrong_hid_right__partial"]:
                        f_vis = int(r["f_vis"])
                        f_hid = int(r["f_hid"])
                        f_vis_mem = 1 - f_vis
                        p_pre = float(r["p_hid_pre"])
                        p_dark = float(r["p_hid_dark"])
                        ok_pre = (1 if p_pre >= 0.5 else 0) == f_hid
                        ok_post = int(r["hid_correct"]) == 1
                        # Note: on primary arm, f_vis_mem = 1 - f_vis.
                        # So f_vis == f_hid <=> f_vis_mem != f_hid (pre-glimpse front disagrees with side, post-glimpse front AGREES with side!)
                        # And f_vis != f_hid <=> f_vis_mem == f_hid (pre-glimpse front agrees with side, post-glimpse front DISAGREES with side!)
                        key = "same_truth_fvis_eq_fhid" if f_vis == f_hid else "diff_truth_fvis_ne_fhid"
                        b = stats[key]
                        b["n"] += 1
                        b["p_hid_pre_sum"] += p_pre
                        if ok_pre:
                            b["pre_right"] += 1
                            if not ok_post:
                                b["lost"] += 1
                        else:
                            b["pre_wrong"] += 1
                            if ok_post:
                                b["gained"] += 1
                        bleed[f"f_vis_mem_{f_vis_mem}"].append((p_pre, f_hid))
                        post_bleed[f"f_vis_{f_vis}"].append((p_dark, f_hid))
                # Mean p_hid_pre when f_hid=0 vs f_hid=1 stratified by f_vis_mem
                bleed_summary = {}
                for fh in (0, 1):
                    v0 = [p for p, h in bleed["f_vis_mem_0"] if h == fh]
                    v1 = [p for p, h in bleed["f_vis_mem_1"] if h == fh]
                    d0 = [p for p, h in post_bleed["f_vis_0"] if h == fh]
                    d1 = [p for p, h in post_bleed["f_vis_1"] if h == fh]
                    bleed_summary[f"f_hid_{fh}"] = {
                        "mean_p_hid_pre_when_f_vis_mem_0": round(float(np.mean(v0)), 4),
                        "mean_p_hid_pre_when_f_vis_mem_1": round(float(np.mean(v1)), 4),
                        "pre_bleed_diff": round(float(np.mean(v1) - np.mean(v0)), 4),
                        "mean_p_hid_dark_when_f_vis_0": round(float(np.mean(d0)), 4),
                        "mean_p_hid_dark_when_f_vis_1": round(float(np.mean(d1)), 4),
                        "post_bleed_diff": round(float(np.mean(d1) - np.mean(d0)), 4),
                    }
                coh_res[m] = {"by_corridor_agreement": stats, "front_to_side_bleed": bleed_summary}
            out[coh] = coh_res
    return out


def _extract_gate_profile(model, pa_after_glimpse):
    """Return (f_rec, s_kj_row, attn_bias_nats_row) at the first dark step after glimpse."""
    pa_g = pa_after_glimpse.clone()
    pa_g.imagine(Action.WAIT)
    ctx = pa_g.state.context  # (1, T, D)
    h = model.token_in(ctx) + model.pos_emb[:, :ctx.shape[1], :]
    flags = ctx[:, :, -1]
    if model.epistemic_gate_v3 is not None and model.epistemic_gate_v3.startswith("selective"):
        s_kj = model._compute_selective_weights(h, ctx)  # (1, T, T)
    else:
        s_kj = torch.ones((1, ctx.shape[1], ctx.shape[1]), device=ctx.device, dtype=ctx.dtype)
    b_mat = _epistemic_v3_attn_bias(flags, s_kj, alpha=model.epistemic_v3_alpha)
    k_rec = ctx.shape[1] - 1  # Wait: after imagine(WAIT), recontact token is at -1! Let's verify flags!
    f_list = flags[0].detach().cpu().tolist()
    # Find last transition k where f[k] > 0 and f[k-1] < 0.5
    k_idx = max(k for k in range(1, len(f_list)) if f_list[k] > 0.0 and f_list[k - 1] < 0.5)
    s_row = s_kj[0, k_idx, :k_idx + 1].detach().cpu().tolist()
    b_row = b_mat[0, 0, -1, :k_idx + 1].detach().cpu().tolist() if b_mat is not None else [0.0] * (k_idx + 1)
    return float(f_list[k_idx]), s_row, b_row


def audit_agreeing_vs_contradicted(device: torch.device) -> dict:
    """Measure selective gate suppression on contradicted vs agreeing front views across all 128 dev30 layouts."""
    specs = su.build_counterbalanced_specs(DEV30_BASE, N_SELECTIVE_DEV30)
    arms = ("vis_wrong_hid_right", "vis_right_hid_wrong", "both_right")
    out = {"per_seed": {}, "aggregate": {}, "replay10_heatmap": {}}

    agg_s = {a: [] for a in arms}
    agg_b = {a: [] for a in arms}
    agg_f = {a: [] for a in arms}

    for seed in SEEDS:
        ckpt_path, _ = resolve_r3_model("r3-selective", seed)
        model, snap = checkpoint(ckpt_path, device)
        shape = tuple(snap["config"]["model"]["shape"])
        seed_res = {}
        with torch.inference_mode():
            for arm in arms:
                s_rows, b_rows, f_vals = [], [], []
                for idx, spec in enumerate(specs):
                    fvm, fhm = su.memory_facts_for_arm(spec, arm)
                    tw = su.target_world_at_vis(spec, shape=shape)
                    ag_pre, _, step0 = su.run_two_fact_prefix(
                        model, spec, f_vis_mem=fvm, f_hid_mem=fhm, blind=su.DEFAULT_BLIND, shape=shape
                    )
                    pa = ProvenanceAgent.from_blind_prefix(ag_pre, policy="standard", observe_steps=7)
                    pa.agent.persistence = 0.0
                    su.apply_glimpse(pa, tw, spec, step0, visibility="partial")
                    f_rec, s_row, b_row = _extract_gate_profile(model, pa)
                    f_vals.append(f_rec)
                    s_rows.append(s_row)
                    b_rows.append(b_row)
                    if seed == 1729 and idx == 10 and arm in ("vis_wrong_hid_right", "vis_right_hid_wrong"):
                        out["replay10_heatmap"][f"selective_{arm}"] = {
                            "f_rec": round(f_rec, 4),
                            "s_kj": [round(x, 4) for x in s_row],
                            "penalty_nats": [round(-x, 3) for x in b_row],
                        }
                s_arr = np.asarray(s_rows)
                b_arr = -np.asarray(b_rows)  # positive magnitude in nats
                agg_s[arm].append(s_arr)
                agg_b[arm].append(b_arr)
                agg_f[arm].extend(f_vals)
                seed_res[arm] = {
                    "mean_f_rec": round(float(np.mean(f_vals)), 4),
                    "mean_s_by_key": [round(float(x), 4) for x in s_arr.mean(axis=0)],
                    "mean_penalty_nats_by_key": [round(float(x), 2) for x in b_arr.mean(axis=0)],
                    "side_key0_nats": round(float(b_arr[:, 0].mean()), 2),
                    "front_key6_nats": round(float(b_arr[:, 6].mean()), 2),
                    "blind_keys7_8_nats": round(float(b_arr[:, 7:9].mean()), 2),
                }
        out["per_seed"][str(seed)] = seed_res

    # Also grab matched whole-frame on Replay 10 for heatmap comparison
    wf_ckpt, _ = resolve_r3_model("r3-enc-conf", 1729)
    wf_model, wf_snap = checkpoint(wf_ckpt, device)
    wf_shape = tuple(wf_snap["config"]["model"]["shape"])
    with torch.inference_mode():
        spec10 = specs[10]
        fvm, fhm = su.memory_facts_for_arm(spec10, "vis_wrong_hid_right")
        tw = su.target_world_at_vis(spec10, shape=wf_shape)
        ag_pre, _, step0 = su.run_two_fact_prefix(wf_model, spec10, f_vis_mem=fvm, f_hid_mem=fhm, blind=su.DEFAULT_BLIND, shape=wf_shape)
        pa = ProvenanceAgent.from_blind_prefix(ag_pre, policy="standard", observe_steps=7)
        pa.agent.persistence = 0.0
        su.apply_glimpse(pa, tw, spec10, step0, visibility="partial")
        f_rec, s_row, b_row = _extract_gate_profile(wf_model, pa)
        out["replay10_heatmap"]["wholeframe_vis_wrong_hid_right"] = {
            "f_rec": round(f_rec, 4),
            "s_kj": [round(x, 4) for x in s_row],
            "penalty_nats": [round(-x, 3) for x in b_row],
        }

    for arm in arms:
        s_all = np.concatenate(agg_s[arm], axis=0)
        b_all = np.concatenate(agg_b[arm], axis=0)
        out["aggregate"][arm] = {
            "n_trials": int(s_all.shape[0]),
            "mean_f_rec": round(float(np.mean(agg_f[arm])), 4),
            "mean_s_by_key": [round(float(x), 4) for x in s_all.mean(axis=0)],
            "mean_penalty_nats_by_key": [round(float(x), 2) for x in b_all.mean(axis=0)],
            "std_penalty_nats_by_key": [round(float(x), 2) for x in b_all.std(axis=0)],
            "side_key0_nats": round(float(b_all[:, 0].mean()), 2),
            "front_key6_nats": round(float(b_all[:, 6].mean()), 2),
            "blind_keys7_8_nats": round(float(b_all[:, 7:9].mean()), 2),
        }
    return out


def run_timing_prefix(model, spec: su.TwoFactSpec, *, f_vis_mem: int, f_hid_mem: int,
                      side_dwell: int, front_dwell: int, blind: int, shape=DEFAULT_SHAPE):
    """Custom timing prefix: side_dwell frames at hid -> 6 turns -> front_dwell frames at vis -> blind waits."""
    fa = f_vis_mem if spec.vis_which == "A" else f_hid_mem
    fb = f_hid_mem if spec.vis_which == "A" else f_vis_mem
    w = su.make_two_fact_world(spec.seed, spec.dir_a, spec.dir_b, fa, fb, heading_dir=spec.hid_dir, shape=shape)
    ag = c.Agent(model)
    step = 0
    for _ in range(side_dwell - 1):
        ag.see(c.Observation(w.observe(), step))
        ag.imagine(Action.WAIT)
        w.advance(Action.WAIT)
        step += 1
    turn_act = spec.turn_hid_to_vis
    for _ in range(su.TURN_STEPS_90):
        ag.see(c.Observation(w.observe(), step))
        ag.imagine(turn_act)
        w.advance(turn_act)
        step += 1
    for _ in range(front_dwell):
        ag.see(c.Observation(w.observe(), step))
        ag.imagine(Action.WAIT)
        w.advance(Action.WAIT)
        step += 1
    n_obs = step
    for _ in range(blind):
        ag.imagine(Action.WAIT)
        w.advance(Action.WAIT)
        step += 1
    return ag, n_obs, step


def audit_timing_shortcut(device: torch.device) -> dict:
    """Test positional-embedding shortcut & context-window eviction by varying episode timing on dev30."""
    specs = su.build_counterbalanced_specs(DEV30_BASE, N_SELECTIVE_DEV30)
    # Four timing regimes (standard has 1 side + 6 turns + 1 front = 7 obs; blind=2 -> total 9 pre-glimpse tokens;
    # at dark side query (+1 glimpse + 6 dark turns = +7 tokens) total length = pre_glimpse + 7 <= 16 when pre_glimpse <= 9!
    # Wait: let's track exact total length at side query so we distinguish position shift inside W=16 vs eviction!
    # Standard: side_dwell=1, front_dwell=1, blind=2 -> obs=7 (j_side=0, j_front=6), k_rec=9, side_query_len=16 (no eviction).
    # Shorter blind (inside W=16, shifts k_rec 9->8): side_dwell=1, front_dwell=1, blind=1 -> obs=7, k_rec=8, side_query_len=15.
    # Extra side dwell (shifts j_front 6->7 & k_rec 9->9, keeps j_side=1 inside W=16!): side_dwell=2, front_dwell=1, blind=1 -> obs=8 (j_side=0,1; j_front=7), k_rec=9, side_query_len=16.
    # Extra front dwell (shifts k_rec 9->9? With blind=1, front_dwell=2 -> obs=8 (j_side=0, j_front=6,7), k_rec=9, side_query_len=16).
    # Longer blind (window eviction test!): side_dwell=1, front_dwell=1, blind=4 -> obs=7, k_rec=11, side_query_len=18 (evicts j=0,1!).
    regimes = [
        ("standard_b2",        dict(side_dwell=1, front_dwell=1, blind=2)),
        ("short_blind_b1",     dict(side_dwell=1, front_dwell=1, blind=1)),
        ("extra_side_s2_b1",   dict(side_dwell=2, front_dwell=1, blind=1)),
        ("extra_front_f2_b1",  dict(side_dwell=1, front_dwell=2, blind=1)),
        ("evict_long_blind_b4", dict(side_dwell=1, front_dwell=1, blind=4)),
    ]
    models = ("r3-selective", "r3-sel-no-motor", "r3-sel-no-content")
    out = {}

    for m_id in models:
        m_res = {rname: {"vis": [], "hid": [], "joint": []} for rname, _ in regimes}
        for seed in SEEDS:
            ckpt_path, _ = resolve_r3_model(m_id, seed)
            torch.set_num_threads(4)
            model, snap = checkpoint(ckpt_path, "cpu")
            shape = tuple(snap["config"]["model"]["shape"])
            probe_seeds = list(range(c.SPLITS["probe_train"], c.SPLITS["probe_train"] + 150))
            _, probe, _ = dr.fit_dark_readouts(model, probe_seeds, blind=12, shape=shape)
            h_dim = model.hidden
            read_wall = lambda ag: float(probe(ag.features()[h_dim:]))

            with torch.inference_mode():
                for rname, cfg in regimes:
                    v_ok = h_ok = j_ok = 0
                    for spec in specs:
                        fvm, fhm = su.memory_facts_for_arm(spec, "vis_wrong_hid_right")
                        tw = su.target_world_at_vis(spec, shape=shape)
                        ag_pre, n_obs, step0 = run_timing_prefix(model, spec, f_vis_mem=fvm, f_hid_mem=fhm, shape=shape, **cfg)
                        pa = ProvenanceAgent.from_blind_prefix(ag_pre, policy="standard", observe_steps=n_obs)
                        pa.agent.persistence = 0.0
                        su.apply_glimpse(pa, tw, spec, step0, visibility="partial")
                        # Front query: 4 dark WAITs
                        pa_v = pa.clone()
                        for _ in range(4):
                            pa_v.imagine(Action.WAIT)
                        pv = read_wall(pa_v)
                        # Side query: 6 dark turns toward hid
                        pa_h = pa.clone()
                        for _ in range(su.TURN_STEPS_90):
                            pa_h.imagine(spec.turn_vis_to_hid)
                        ph = read_wall(pa_h)
                        vo = int((1 if pv >= 0.5 else 0) == spec.f_vis)
                        ho = int((1 if ph >= 0.5 else 0) == spec.f_hid)
                        v_ok += vo
                        h_ok += ho
                        j_ok += int(vo and ho)
                    n = len(specs)
                    m_res[rname]["vis"].append(100.0 * v_ok / n)
                    m_res[rname]["hid"].append(100.0 * h_ok / n)
                    m_res[rname]["joint"].append(100.0 * j_ok / n)
        out[m_id] = {
            rname: {
                "vis_pct": round(float(np.mean(vals["vis"])), 2),
                "hid_pct": round(float(np.mean(vals["hid"])), 2),
                "joint_pct": round(float(np.mean(vals["joint"])), 2),
                "per_seed_joint": [round(float(x), 2) for x in vals["joint"]],
            }
            for rname, vals in m_res.items()
        }
    return out


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Running dev31 mechanistic audit on {device}...")

    if not (OUT_DIR / "wrong_to_right_flips_cd.json").exists():
        flips = audit_wrong_to_right_flips_cd()
        (OUT_DIR / "wrong_to_right_flips_cd.json").write_text(json.dumps(flips, indent=2), encoding="utf-8")
    if not (OUT_DIR / "agreeing_vs_contradicted_dev30.json").exists():
        agree = audit_agreeing_vs_contradicted(device)
        (OUT_DIR / "agreeing_vs_contradicted_dev30.json").write_text(json.dumps(agree, indent=2), encoding="utf-8")

    timing = audit_timing_shortcut(device)
    (OUT_DIR / "timing_shortcut_dev30.json").write_text(json.dumps(timing, indent=2), encoding="utf-8")
    print("\n=== 3. TIMING / POSITIONAL-SHORTCUT & WINDOW-EVICTION PROBE (dev30, 5 seeds x 128) ===")
    for m_id, rdict in timing.items():
        print(f"  Model: {m_id}")
        for rname, v in rdict.items():
            print(f"    {rname:22s}: vis={v['vis_pct']:5.1f}%  hid={v['hid_pct']:5.1f}%  joint={v['joint_pct']:5.1f}%  seeds={v['per_seed_joint']}")

    print(f"\nSaved all audit artifacts to {OUT_DIR}")


if __name__ == "__main__":
    main()
