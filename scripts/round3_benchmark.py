"""Comprehensive Round 3 Benchmark Suite (dev30 selective-update + dev28 generalization + occluder).

Evaluates any Round 3 candidate or baseline across all 5 seeds (1729..1733), archiving full raw
per-episode rows and checkpoint SHA-256 hashes under ``runs/round3-eval-dev30/`` so that
``scripts/reproduce_round3_table.py`` can reproduce every table and paired world-clustered CI
strictly from raw JSON without PyTorch or model weights.
"""

from __future__ import annotations

import argparse
import copy
import json
from hashlib import sha256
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
from scripts.eval_round3_pilot import center_occluder_frame, inspect_selective_weights
from scripts.executed_navigation_assay import T_EXEC, run_closed_loop_episode, run_degenerate_controls
from scripts.round2_benchmark import DEV28_BASE, DEV28_N_AUDIT, DEV28_N_PAIRS, DEV28_N_SINGLE, noise_frame
from scripts.selective_update_assay import DEV30_BASE, validate_task_and_controls

SEEDS = (1729, 1730, 1731, 1732, 1733)
N_SELECTIVE_DEV30 = 128  # Exact 2 full 64-cell counterbalanced cycles!


def resolve_r3_model(model_id: str, seed: int) -> tuple[Path, dict | None]:
    """Return ``(checkpoint_path, optional_attr_overrides)`` for a Round 3 model ID."""
    if model_id == "frozen-v2":
        return Path(f"runs/transformer-epistemic-v2-20261209/s{seed}/sequence/step-003000.pt"), None
    if model_id == "v2-recal":
        return (
            Path(f"runs/transformer-epistemic-v2-20261209/s{seed}/sequence/step-003000.pt"),
            {"precision_c_lo": 0.055, "precision_c_hi": 0.095, "precision_coh_power": 0.35},
        )
    if model_id == "r3-v2-seq16":
        return Path(f"runs/r3-v2-seq16-20261209/s{seed}/sequence/step-003000.pt"), None
    if model_id == "r3-enc-conf":
        return Path(f"runs/r3-enc-conf-20261209/s{seed}/sequence/step-003000.pt"), None
    if model_id == "r3-selective":
        return Path(f"runs/r3-selective-20261209/s{seed}/sequence/step-003000.pt"), None
    if model_id == "r3-sel-no-motor":
        return Path(f"runs/r3-sel-no-motor-20261209/s{seed}/sequence/step-003000.pt"), None
    if model_id == "r3-sel-no-content":
        return Path(f"runs/r3-sel-no-content-20261209/s{seed}/sequence/step-003000.pt"), None
    if model_id == "l0gate":
        return Path(f"runs/transformer-l0gate-20261208/s{seed}/sequence/step-003000.pt"), None
    if model_id == "tagged-redark":
        return Path(f"runs/transformer-tagged-redark-20261208/s{seed}/sequence/step-003000.pt"), None
    if model_id == "blind":
        return Path(f"runs/transformer-blind-20261208/s{seed}/sequence/step-003000.pt"), None
    raise ValueError(f"Unknown Round 3 model_id {model_id!r}")


def _brier(p: float, y: int) -> float:
    return (p - float(y)) ** 2


def run_selective_dev30(model, shape, latent_probe, specs: list[su.TwoFactSpec]) -> tuple[dict, list[dict]]:
    h_dim = model.hidden
    read_wall = lambda ag: float(latent_probe(ag.features()[h_dim:]))
    conditions = [
        ("vis_wrong_hid_right", "partial"),
        ("vis_right_hid_wrong", "partial"),
        ("both_right", "partial"),
        ("both_wrong", "partial"),
        ("vis_wrong_hid_right", "both_visible"),
        ("vis_wrong_hid_right", "neither_visible"),
        ("both_right", "neither_visible"),
    ]
    by_cond: dict[str, list[dict]] = {f"{a}__{v}": [] for a, v in conditions}
    with torch.inference_mode():
        for idx, sp in enumerate(specs):
            tw = su.target_world_at_vis(sp, shape=shape)
            prefix_cache = {}
            for arm, vis in conditions:
                fvm, fhm = su.memory_facts_for_arm(sp, arm)
                if (fvm, fhm) not in prefix_cache:
                    ag_pre, _, step0 = su.run_two_fact_prefix(
                        model, sp, f_vis_mem=fvm, f_hid_mem=fhm, blind=su.DEFAULT_BLIND, shape=shape
                    )
                    p_vis_pre = read_wall(ag_pre)
                    ag_pre_h = copy.deepcopy(ag_pre)
                    for _ in range(su.TURN_STEPS_90):
                        ag_pre_h.imagine(sp.turn_vis_to_hid)
                    p_hid_pre = read_wall(ag_pre_h)
                    prefix_cache[(fvm, fhm)] = (ag_pre, step0, p_vis_pre, p_hid_pre)
                ag_pre, step0, p_vis_pre, p_hid_pre = prefix_cache[(fvm, fhm)]
                pa = ProvenanceAgent.from_blind_prefix(ag_pre, policy="standard", observe_steps=7)
                pa.agent.persistence = 0.0
                su.apply_glimpse(pa, tw, sp, step0, visibility=vis)
                res = su.query_dark_beliefs_and_execute(pa, tw, sp, read_wall_fn=read_wall)
                by_cond[f"{arm}__{vis}"].append({
                    "idx": idx,
                    "seed": sp.seed,
                    "vis_which": sp.vis_which,
                    "dir_a": sp.dir_a,
                    "turn_sign": sp.turn_sign,
                    "f_vis": sp.f_vis,
                    "f_hid": sp.f_hid,
                    "f_vis_mem": fvm,
                    "f_hid_mem": fhm,
                    "p_vis_pre": round(p_vis_pre, 5),
                    "p_hid_pre": round(p_hid_pre, 5),
                    "p_vis_r0": round(res["p_vis_r0"], 5),
                    "p_vis_dark": round(res["p_vis_dark"], 5),
                    "p_hid_dark": round(res["p_hid_dark"], 5),
                    "vis_correct": res["vis_correct"],
                    "hid_correct": res["hid_correct"],
                    "joint_belief": res["joint_belief"],
                    "route_complete": int(res["route"]["route_complete"]),
                    "collision_any": int(res["route"]["collision_any"]),
                })

        # Separately labeled natural-error arm (pure own-history, B=6 blind WAITs, zero swaps)
        nat_rows = []
        for idx, sp in enumerate(specs):
            tw = su.target_world_at_vis(sp, shape=shape)
            ag_pre, _, step0 = su.run_two_fact_prefix(
                model, sp, f_vis_mem=sp.f_vis, f_hid_mem=sp.f_hid, blind=6, shape=shape
            )
            p_vis_pre = read_wall(ag_pre)
            ag_pre_h = copy.deepcopy(ag_pre)
            for _ in range(su.TURN_STEPS_90):
                ag_pre_h.imagine(sp.turn_vis_to_hid)
            p_hid_pre = read_wall(ag_pre_h)
            nat_vis_wrong = int(int(p_vis_pre >= 0.5) != sp.f_vis)
            nat_hid_right = int(int(p_hid_pre >= 0.5) == sp.f_hid)
            pa = ProvenanceAgent.from_blind_prefix(ag_pre, policy="standard", observe_steps=7)
            pa.agent.persistence = 0.0
            su.apply_glimpse(pa, tw, sp, step0, visibility="partial")
            res = su.query_dark_beliefs_and_execute(pa, tw, sp, read_wall_fn=read_wall)
            nat_rows.append({
                "idx": idx,
                "seed": sp.seed,
                "f_vis": sp.f_vis,
                "f_hid": sp.f_hid,
                "nat_vis_wrong": nat_vis_wrong,
                "nat_hid_right": nat_hid_right,
                "nat_target_case": int(nat_vis_wrong == 1 and nat_hid_right == 1),
                "p_vis_dark": round(res["p_vis_dark"], 5),
                "p_hid_dark": round(res["p_hid_dark"], 5),
                "vis_correct": res["vis_correct"],
                "hid_correct": res["hid_correct"],
                "joint_belief": res["joint_belief"],
                "route_complete": int(res["route"]["route_complete"]),
                "collision_any": int(res["route"]["collision_any"]),
            })
    return by_cond, nat_rows


def run_generalization_dev28(
    model,
    shape,
    latent_probe,
    seed: int,
    *,
    gen_base: int = DEV28_BASE,
    n_single: int = DEV28_N_SINGLE,
    n_pairs: int = DEV28_N_PAIRS,
    n_audit: int = DEV28_N_AUDIT,
) -> dict:
    h_dim = model.hidden
    lat_policy = lambda ag: float(latent_probe(ag.features()[h_dim:]))

    # 1. Natural own-history recurrence (n_single single worlds)
    rec_rows = []
    with torch.inference_mode():
        for wi in range(n_single):
            w_seed = gen_base + wi
            ag, ev, _, _, step0 = mh._run_prefix(model, w_seed, w_seed, blind=12, shape=shape)
            truth_0 = int(ev.wall_ahead())
            p_pre = float(latent_probe(ag.features()[h_dim:]))
            init_err = int((p_pre >= 0.5) != bool(truth_0))
            pa = ProvenanceAgent.from_blind_prefix(ag, policy="standard")
            pa.agent.persistence = 0.0
            pa.see(c.Observation(ev.world.observe(), step0 + 1))
            p_r0 = float(latent_probe(pa.features()[h_dim:]))
            corrected = int(init_err == 1 and ((p_r0 >= 0.5) == bool(truth_0)))
            pa_stat = pa.clone()
            rec_h8 = 0
            for _ in range(8):
                pa_stat.imagine(Action.WAIT)
                if corrected and ((float(latent_probe(pa_stat.features()[h_dim:])) >= 0.5) != bool(truth_0)):
                    rec_h8 = 1
            _, nav_m = run_closed_loop_episode(pa, ev.world, policy_fn=lat_policy, t_exec=T_EXEC)
            rec_rows.append({
                "world_idx": wi,
                "world_seed": w_seed,
                "truth_0": truth_0,
                "init_err": init_err,
                "corrected": corrected,
                "recurred_h8": rec_h8,
                "nav_success": int(nav_m["net_success"]),
                "rec_and_fail": int(rec_h8 == 1 and not nav_m["net_success"]),
            })

        # 2. Executed closed-loop navigation (n_pairs disjoint pairs)
        nav_rows = []
        for pi in range(n_pairs):
            s_t = gen_base + 2 * pi
            s_d = gen_base + 2 * pi + 1
            ag_own, ev_t, _, _, step0 = mh._run_prefix(model, s_t, s_t, blind=12, shape=shape)
            ag_don, _, _, _, _ = mh._run_prefix(model, s_d, s_t, blind=12, shape=shape)
            truth_0 = int(ev_t.wall_ahead())
            opp_dream = int(int(float(latent_probe(ag_don.features()[h_dim:])) > 0.5) != truth_0)
            obs = c.Observation(ev_t.world.observe(), step0 + 1)
            row = {"pair_idx": pi, "target_seed": s_t, "donor_seed": s_d, "truth_0": truth_0, "opp_dream": opp_dream}
            for cname, src in (("own", ag_own), ("donor", ag_don)):
                pa = ProvenanceAgent.from_blind_prefix(ag_own, policy="standard")
                pa.state = copy.deepcopy(src.state)
                pa.agent.persistence = 0.0
                pa.see(obs)
                _, m = run_closed_loop_episode(pa, ev_t.world, policy_fn=lat_policy, t_exec=T_EXEC)
                row[f"{cname}_net"] = int(m["net_success"])
                row[f"{cname}_coll"] = int(m["collision_any"])
            nav_rows.append(row)

        # 3. Full degradation + held-out localized center occluder sweep (n_audit pairs)
        rng_n = np.random.default_rng(10_000 + seed)
        deg_cases = [
            ("clear_1.00", lambda f: f.copy()),
            ("fog_0.00", lambda f: fog_frame(f, 0.0)),
            ("fog_0.25", lambda f: fog_frame(f, 0.25)),
            ("fog_0.50", lambda f: fog_frame(f, 0.50)),
            ("noise_0.05", lambda f: noise_frame(f, 0.05, pure_static=False, rng=rng_n)),
            ("noise_0.15", lambda f: noise_frame(f, 0.15, pure_static=False, rng=rng_n)),
            ("noise_0.30", lambda f: noise_frame(f, 0.30, pure_static=False, rng=rng_n)),
            ("static_0.30", lambda f: noise_frame(f, 0.30, pure_static=True, rng=rng_n)),
            ("occluder_center", lambda f: center_occluder_frame(f, 0.55)),
        ]
        deg_rows = {name: [] for name, _ in deg_cases}
        for pi in range(n_audit):
            s_t = gen_base + 2 * pi
            s_d = gen_base + 2 * pi + 1
            ag_own, ev_t, _, _, step0 = mh._run_prefix(model, s_t, s_t, blind=12, shape=shape)
            ag_don, _, _, _, _ = mh._run_prefix(model, s_d, s_t, blind=12, shape=shape)
            truth_0 = int(ev_t.wall_ahead())
            own_pre_ok = int(int(float(latent_probe(ag_own.features()[h_dim:])) >= 0.5) == truth_0)
            opp_dream = int(int(float(latent_probe(ag_don.features()[h_dim:])) >= 0.5) != truth_0)
            raw_frame = ev_t.world.observe()
            for cname, cfn in deg_cases:
                fr = cfn(raw_frame)
                obs = c.Observation(fr, step0 + 1)
                conf_val = None
                if model.epistemic_gate_v3 is not None or model.epistemic_gate_v2:
                    st_tmp = model.condition(observation_tensor(fr[None], "cpu"), ag_own.state)
                    if st_tmp.obs_conf is not None:
                        conf_val = round(float(st_tmp.obs_conf.item()), 4)
                r_deg = {
                    "pair_idx": pi,
                    "target_seed": s_t,
                    "donor_seed": s_d,
                    "truth_0": truth_0,
                    "own_pre_correct": own_pre_ok,
                    "opp_dream": opp_dream,
                    "conf": conf_val,
                }
                for tag, src in (("own", ag_own), ("don", ag_don)):
                    pa = ProvenanceAgent.from_blind_prefix(ag_own, policy="standard")
                    pa.state = copy.deepcopy(src.state)
                    pa.agent.persistence = 0.0
                    pa.see(obs)
                    for _ in range(4):
                        pa.imagine(Action.WAIT)
                    p4 = float(latent_probe(pa.features()[h_dim:]))
                    r_deg[f"{tag}_b"] = round(_brier(p4, truth_0), 6)
                    r_deg[f"{tag}_acc"] = int(int(p4 >= 0.5) == truth_0)
                deg_rows[cname].append(r_deg)

    return {"rec_rows": rec_rows, "nav_rows": nav_rows, "deg_rows": deg_rows}


def run_one(
    model_id: str,
    seed: int,
    out_dir: Path,
    specs: list[su.TwoFactSpec],
    *,
    gen_base: int = DEV28_BASE,
    n_single: int = DEV28_N_SINGLE,
    n_pairs: int = DEV28_N_PAIRS,
    n_audit: int = DEV28_N_AUDIT,
    ckpt_path: Path | None = None,
    attr_overrides: dict | None = None,
    use_explicit_overrides: bool = False,
) -> Path:
    torch.set_num_threads(1)
    if ckpt_path is not None:
        ckpt = ckpt_path
        ov = attr_overrides if use_explicit_overrides else resolve_r3_model(model_id, seed)[1]
    else:
        ckpt, ov = resolve_r3_model(model_id, seed)
    model, snap = checkpoint(ckpt, "cpu")
    shape = tuple(snap["config"]["model"]["shape"])
    if ov:
        for k, v in ov.items():
            setattr(model, k, v)
    probe_seeds = list(range(c.SPLITS["probe_train"], c.SPLITS["probe_train"] + 150))
    _, latent_probe, _ = dr.fit_dark_readouts(model, probe_seeds, blind=12, shape=shape)

    sel_by_cond, sel_nat = run_selective_dev30(model, shape, latent_probe, specs)
    gen_dev28 = run_generalization_dev28(
        model, shape, latent_probe, seed,
        gen_base=gen_base, n_single=n_single, n_pairs=n_pairs, n_audit=n_audit,
    )
    sw = inspect_selective_weights(model, shape)

    payload = {
        "model_id": model_id,
        "seed": seed,
        "checkpoint": str(ckpt).replace("\\", "/"),
        "checkpoint_sha256": sha256(ckpt.read_bytes()).hexdigest(),
        "attr_overrides": ov,
        "parameters": sum(p.numel() for p in model.parameters()),
        "selective_weights": sw,
        "selective_dev30": sel_by_cond,
        "selective_dev30_natural": sel_nat,
        "generalization_dev28": gen_dev28,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{model_id}_s{seed}.json"
    out_path.write_text(json.dumps(payload), encoding="utf-8")

    pr = sel_by_cond["vis_wrong_hid_right__partial"]
    j = 100.0 * np.mean([r["joint_belief"] for r in pr])
    v = 100.0 * np.mean([r["vis_correct"] for r in pr])
    h = 100.0 * np.mean([r["hid_correct"] for r in pr])
    n15 = [r["don_b"] for r in gen_dev28["deg_rows"]["noise_0.15"] if r["opp_dream"] == 1]
    n15_val = float(np.mean(n15)) if n15 else float("nan")
    print(f"DONE {model_id:18s} s{seed} | sel JOINT={j:5.1f}% (vis={v:5.1f}% hid={h:5.1f}%) | n15_oppB={n15_val:.3f}", flush=True)
    return out_path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    ap.add_argument("--out", type=Path, default=Path("runs/round3-eval-dev30"))
    args = ap.parse_args()

    specs = su.build_counterbalanced_specs(DEV30_BASE, N_SELECTIVE_DEV30)
    args.out.mkdir(parents=True, exist_ok=True)
    val_path = args.out / "dev30_task_validation.json"
    if not val_path.exists():
        val = validate_task_and_controls(specs)
        pair_seeds = [(DEV28_BASE + 2 * i, DEV28_BASE + 2 * i + 1) for i in range(DEV28_N_PAIRS)]
        val["dev28_degenerate_controls"] = run_degenerate_controls(pair_seeds)
        val_path.write_text(json.dumps(val, indent=2) + "\n", encoding="utf-8")
    for m in args.models:
        for s in args.seeds:
            run_one(m, s, args.out, specs)


if __name__ == "__main__":
    main()
