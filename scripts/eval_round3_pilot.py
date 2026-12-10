"""Milestone 3 One-Seed Pilot Diagnostic Evaluator (seed 1729).

Compares all Round 3 candidates head-to-head on:
  1. dev29 Selective-Update Two-Fact Assay (64 counterbalanced episodes, H4+6T + 2-leg route)
  2. Degradation & Generalization Sweep on dev28 (100 pairs):
     - Clear (SNR=1.0), Blank Fog (SNR=0.0), Moderate Fog (SNR=0.5),
     - Moderate Gaussian Noise (sigma=0.15), Pure TV Static (0.30),
     - HELD-OUT CORRUPTION (never seen in training): Localized Center Occluder (50% center box).
  3. Mechanistic Gate Readout: exact learned conf(code) across corruptions and selective
     supersession weight s(k, j) on same-heading stale tokens vs 90-deg hidden observed tokens.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import torch

from afterimage import contamination as c
from afterimage import dark_reemergence as dr
from afterimage import matched_history as mh
from afterimage import selective_update as su
from afterimage.environment import Action
from afterimage.model import observation_tensor
from afterimage.provenance import ProvenanceAgent
from afterimage.training import checkpoint
from scripts.audit_native_l0gate import fog_frame
from scripts.round2_benchmark import DEV28_BASE, noise_frame, resolve_ckpt_r2
from scripts.selective_update_assay import DEV29_BASE, eval_model_selective


def center_occluder_frame(frame_u8: np.ndarray, frac: float = 0.55) -> np.ndarray:
    """Held-out localized spatial occluder: opaque neutral gray patch covering the center cone."""
    out = frame_u8.copy()
    h, w = out.shape[:2]
    dh, dw = int(round(h * frac)), int(round(w * frac))
    y0, x0 = (h - dh) // 2, (w - dw) // 2
    out[y0:y0 + dh, x0:x0 + dw] = 128
    return out


def eval_degradations(model, shape, seed: int = 1729, n_pairs: int = 100) -> dict:
    probe_seeds = list(range(c.SPLITS["probe_train"], c.SPLITS["probe_train"] + 150))
    _, latent_probe, _ = dr.fit_dark_readouts(model, probe_seeds, blind=12, shape=shape)
    h_dim = model.hidden
    rng = np.random.default_rng(20_000 + seed)

    cases = [
        ("clear_1.00", lambda f: f.copy()),
        ("fog_0.00", lambda f: fog_frame(f, 0.0)),
        ("fog_0.50", lambda f: fog_frame(f, 0.5)),
        ("noise_0.15", lambda f: noise_frame(f, 0.15, pure_static=False, rng=rng)),
        ("static_0.30", lambda f: noise_frame(f, 0.30, pure_static=True, rng=rng)),
        ("occluder_center", lambda f: center_occluder_frame(f, 0.55)),
    ]
    buckets = {name: {"own_b": [], "opp_don_b": [], "ret": [], "conf": []} for name, _ in cases}

    for pi in range(n_pairs):
        s_t = DEV28_BASE + 2 * pi
        s_d = DEV28_BASE + 2 * pi + 1
        ag_own, ev_t, _, _, step0 = mh._run_prefix(model, s_t, s_t, blind=12, shape=shape)
        ag_don, _, _, _, _ = mh._run_prefix(model, s_d, s_t, blind=12, shape=shape)
        truth = int(ev_t.wall_ahead())
        p_own_pre = float(latent_probe(ag_own.features()[h_dim:]))
        p_don_pre = float(latent_probe(ag_don.features()[h_dim:]))
        own_pre_ok = int(int(p_own_pre >= 0.5) == truth)
        opp = int(int(p_don_pre >= 0.5) != truth)
        raw_frame = ev_t.world.observe()

        for cname, cfn in cases:
            fr = cfn(raw_frame)
            obs = c.Observation(fr, step0 + 1)
            # Measure model's intrinsic conf on this frame
            if model.epistemic_gate_v3 is not None or model.epistemic_gate_v2:
                with torch.inference_mode():
                    st_tmp = model.condition(observation_tensor(fr[None], "cpu"), ag_own.state)
                if st_tmp.obs_conf is not None:
                    buckets[cname]["conf"].append(float(st_tmp.obs_conf.item()))
            for tag, src in (("own", ag_own), ("don", ag_don)):
                pa = ProvenanceAgent.from_blind_prefix(ag_own, policy="standard")
                pa.state = copy.deepcopy(src.state)
                pa.agent.persistence = 0.0
                pa.see(obs)
                for _ in range(4):
                    pa.imagine(Action.WAIT)
                p4 = float(latent_probe(pa.features()[h_dim:]))
                b4 = (p4 - float(truth)) ** 2
                if tag == "own":
                    buckets[cname]["own_b"].append(b4)
                    if own_pre_ok:
                        buckets[cname]["ret"].append(int(int(p4 >= 0.5) == truth))
                elif opp:
                    buckets[cname]["opp_don_b"].append(b4)

    out = {}
    for cname, b in buckets.items():
        out[cname] = {
            "own_brier": round(float(np.mean(b["own_b"])), 4),
            "opp_don_brier": round(float(np.mean(b["opp_don_b"])), 4),
            "ret_pct": round(float(np.mean(b["ret"])) * 100.0, 1),
            "mean_conf": round(float(np.mean(b["conf"])), 3) if b["conf"] else None,
        }
    return out


def inspect_selective_weights(model, shape) -> dict | None:
    if not (model.epistemic_gate_v3 and model.epistemic_gate_v3.startswith("selective")):
        return None
    specs = su.build_counterbalanced_specs(DEV29_BASE, 16)
    s_hid_obs, s_vis_obs, s_blind = [], [], []
    for sp in specs:
        tw = su.target_world_at_vis(sp, shape=shape)
        fvm, fhm = su.memory_facts_for_arm(sp, "vis_wrong_hid_right")
        ag_pre, _, step0 = su.run_two_fact_prefix(model, sp, f_vis_mem=fvm, f_hid_mem=fhm, blind=2, shape=shape)
        pa = ProvenanceAgent.from_blind_prefix(ag_pre, policy="standard", observe_steps=7)
        pa.see(c.Observation(tw.observe(), step0))
        pa.imagine(Action.WAIT)
        ctx = pa.state.context  # length 10: 0..1=hid_obs, 6=vis_obs, 7..8=blind, 9=recontact
        with torch.inference_mode():
            h = model.token_in(ctx) + model.pos_emb[:, :ctx.shape[1], :]
            s_kj = model._compute_selective_weights(h, ctx)[0]  # (10, 10)
        # k=9 is recontact
        s_hid_obs.append(float(s_kj[9, 0].item()))
        s_vis_obs.append(float(s_kj[9, 6].item()))
        s_blind.append(float(s_kj[9, 7:9].mean().item()))
    return {
        "s_on_hid_90deg_obs_key0": round(float(np.mean(s_hid_obs)), 4),
        "s_on_vis_0deg_obs_key6": round(float(np.mean(s_vis_obs)), 4),
        "s_on_stale_blind_keys7_8": round(float(np.mean(s_blind)), 4),
    }


def main() -> None:
    torch.set_num_threads(1)
    specs = su.build_counterbalanced_specs(DEV29_BASE, 64)
    v2_ckpt = resolve_ckpt_r2("transformer-epistemic-v2", 1729)

    candidates = [
        ("frozen-v2", v2_ckpt, None),
        ("v2-recal", v2_ckpt, {"precision_c_lo": 0.055, "precision_c_hi": 0.095, "precision_coh_power": 0.35}),
        ("r3-v2-seq16-aug", Path("runs/r3-mixed-v2-seq16-aug/s1729/sequence/step-003000.pt"), None),
        ("r3-v3-enc-conf", Path("runs/r3-mixed-v3-enc-conf/s1729/sequence/step-003000.pt"), None),
        ("r3-v3-selective", Path("runs/r3-mixed-v3-selective/s1729/sequence/step-003000.pt"), None),
    ]

    report = {}
    for name, ckpt, attr_ov in candidates:
        if not ckpt.exists():
            print(f"SKIP {name} (missing {ckpt})")
            continue
        model, snap = checkpoint(ckpt, "cpu")
        shape = tuple(snap["config"]["model"]["shape"])
        if attr_ov:
            for k, v in attr_ov.items():
                setattr(model, k, v)
        # Run selective assay directly with in-memory model if attr_ov else ckpt
        if attr_ov:
            # Save temporary recal checkpoint? Even cleaner: patch checkpoint loader or run directly
            probe_seeds = list(range(c.SPLITS["probe_train"], c.SPLITS["probe_train"] + 150))
            _, lp, _ = dr.fit_dark_readouts(model, probe_seeds, blind=12, shape=shape)
            read_w = lambda ag: float(lp(ag.features()[model.hidden:]))
            prim = []
            for sp in specs:
                tw = su.target_world_at_vis(sp, shape=shape)
                fvm, fhm = su.memory_facts_for_arm(sp, "vis_wrong_hid_right")
                ag_pre, _, step0 = su.run_two_fact_prefix(model, sp, f_vis_mem=fvm, f_hid_mem=fhm, blind=2, shape=shape)
                pa = ProvenanceAgent.from_blind_prefix(ag_pre, policy="standard", observe_steps=7)
                pa.agent.persistence = 0.0
                su.apply_glimpse(pa, tw, sp, step0, visibility="partial")
                r = su.query_dark_beliefs_and_execute(pa, tw, sp, read_wall_fn=read_w)
                prim.append(r)
            sel_sm = {
                "vis_wrong_hid_right__partial": {
                    "vis_correct_pct": round(100 * float(np.mean([r["vis_correct"] for r in prim])), 2),
                    "hid_correct_pct": round(100 * float(np.mean([r["hid_correct"] for r in prim])), 2),
                    "joint_belief_pct": round(100 * float(np.mean([r["joint_belief"] for r in prim])), 2),
                    "route_complete_pct": round(100 * float(np.mean([r["route"]["route_complete"] for r in prim])), 2),
                    "hid_overwrite_pct": round(100 * (1.0 - float(np.mean([r["hid_correct"] for r in prim]))), 2),
                }
            }
        else:
            sel_sm = eval_model_selective(ckpt, specs)["summaries"]

        deg = eval_degradations(model, shape, seed=1729, n_pairs=100)
        sw = inspect_selective_weights(model, shape)
        report[name] = {"params": sum(p.numel() for p in model.parameters()), "selective": sel_sm, "degradations": deg, "selective_weights": sw}

        p = sel_sm["vis_wrong_hid_right__partial"]
        print(
            f"\n[{name}] params={report[name]['params']:,}\n"
            f"  SELECTIVE (vw_hr, partial): vis={p['vis_correct_pct']:5.1f}%  hid={p['hid_correct_pct']:5.1f}%  "
            f"JOINT={p['joint_belief_pct']:5.1f}%  route={p['route_complete_pct']:5.1f}%  ovw={p['hid_overwrite_pct']:4.1f}%\n"
            f"  DEGRAD (ownB / oppDonB / ret% / conf): "
            f"clear={deg['clear_1.00']['own_brier']:.3f}/{deg['clear_1.00']['opp_don_brier']:.3f}({deg['clear_1.00']['mean_conf']}) | "
            f"fog0={deg['fog_0.00']['own_brier']:.3f}({deg['fog_0.00']['ret_pct']:.0f}%,c={deg['fog_0.00']['mean_conf']}) | "
            f"fog.5={deg['fog_0.50']['own_brier']:.3f}/{deg['fog_0.50']['opp_don_brier']:.3f}(c={deg['fog_0.50']['mean_conf']}) | "
            f"n.15={deg['noise_0.15']['own_brier']:.3f}/{deg['noise_0.15']['opp_don_brier']:.3f}(c={deg['noise_0.15']['mean_conf']}) | "
            f"stat={deg['static_0.30']['own_brier']:.3f}({deg['static_0.30']['ret_pct']:.0f}%,c={deg['static_0.30']['mean_conf']}) | "
            f"occl={deg['occluder_center']['own_brier']:.3f}/{deg['occluder_center']['opp_don_brier']:.3f}({deg['occluder_center']['ret_pct']:.0f}%,c={deg['occluder_center']['mean_conf']})",
            flush=True,
        )
        if sw:
            print(f"  LEARNED s(k,j): hid_90deg_obs={sw['s_on_hid_90deg_obs_key0']:.3f} | vis_0deg_obs={sw['s_on_vis_0deg_obs_key6']:.3f} | stale_blind={sw['s_on_stale_blind_keys7_8']:.3f}", flush=True)

    out = Path("runs/round3-pilot-s1729/pilot_report.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved {out}", flush=True)


if __name__ == "__main__":
    main()
