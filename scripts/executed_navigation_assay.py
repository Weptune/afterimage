"""Executed-Action Closed-Loop Dark Navigation Assay (dev24_executed_nav).

Executes every chosen action in the actual raycaster simulator after direct sensory
recontact (B=12 blind steps -> R=1 real frame -> T_exec=20 dark closed-loop steps).

Actual collision is defined strictly from simulator geometry / blocked motion:
an executed Action.FORWARD whose actual Euclidean displacement in world_gen.apply_action
is strictly less than MOVE_SPEED - 1e-6 (blocked by a wall cell in world.grid).

Also scores:
  - unnecessary_turns: turns executed while true forward raycast is open (wall_ahead == 0)
  - forward_progress: net displacement projected onto the initial heading (cells)
  - total_distance: sum of unblocked step displacements (cells)
  - open_corridor_passage: on open-corridor starts (truth_0 == 0), forward_progress >= 1.5
    cells with zero collisions
  - net_success: collision-free on wall starts (truth_0 == 1) AND open_corridor_passage on
    open starts (truth_0 == 0)

Evaluates both own-memory and donor-memory conditions across all 100 paired worlds
(dev24 = 1992000..1992199, zero donor reuse) and the conflicting-donor subset, plus
degenerate always_turn and always_forward controls, and saves full step-by-step replay logs.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from afterimage import contamination as c
from afterimage import dark_reemergence as dr
from afterimage import matched_history as mh
from afterimage._vendor import world_gen
from afterimage.environment import Action, build_map, fingerprint
from afterimage.provenance import ProvenanceAgent
from afterimage.training import checkpoint
from scripts.dark_navigation_assay import _center_rgb_features, _decode_rgb, _fit_real_pixel_wall_classifier

SEEDS = (1729, 1730, 1731, 1732, 1733)
DEV_BASE = 1_992_000
N_PAIRS = 100
BLIND = 12
T_EXEC = 20          # 20 * 0.15 = 3.00 cells == c.NEAR
PASSAGE_MIN = 1.5    # half of NEAR (10 forward steps) along initial corridor heading


def execute_step(world, action: Action) -> dict:
    """Execute one action in the simulator and measure exact blocked-motion collision."""
    px0, py0, a0 = world.pose
    ray0, _ = world_gen.cast_ray(world.grid, px0, py0, a0)
    wall0 = int(c.wall_ahead(world))
    world.advance(action)
    px1, py1, a1 = world.pose
    dist = math.hypot(px1 - px0, py1 - py0)
    blocked = bool(action == Action.FORWARD and dist < world_gen.MOVE_SPEED - 1e-6)
    unnecessary_turn = bool(action in (Action.LEFT, Action.RIGHT) and wall0 == 0)
    return {
        "action": int(action),
        "pose_before": [round(px0, 5), round(py0, 5), round(a0, 5)],
        "pose_after": [round(px1, 5), round(py1, 5), round(a1, 5)],
        "ray_dist_before": round(float(ray0), 4),
        "wall_ahead_before": wall0,
        "step_dist": round(float(dist), 5),
        "blocked": blocked,
        "unnecessary_turn": unnecessary_turn,
    }


def summarize_trace(trace: list[dict], *, pose0: tuple[float, float, float], truth_0: int) -> dict:
    px0, py0, a0 = pose0
    px_end, py_end, _ = trace[-1]["pose_after"]
    fwd_proj = (px_end - px0) * math.cos(a0) + (py_end - py0) * math.sin(a0)
    total_dist = sum(s["step_dist"] for s in trace)
    coll_steps = sum(1 for s in trace if s["blocked"])
    coll_any = coll_steps > 0
    unnec_turns = sum(1 for s in trace if s["unnecessary_turn"])
    total_turns = sum(1 for s in trace if s["action"] in (int(Action.LEFT), int(Action.RIGHT)))
    total_fwds = sum(1 for s in trace if s["action"] == int(Action.FORWARD))
    open_passage = bool(truth_0 == 0 and (not coll_any) and fwd_proj >= PASSAGE_MIN)
    net_success = bool(open_passage if truth_0 == 0 else (not coll_any))
    return {
        "collision_any": coll_any,
        "collision_steps": coll_steps,
        "unnecessary_turns": unnec_turns,
        "total_turns": total_turns,
        "total_forwards": total_fwds,
        "forward_progress": round(float(fwd_proj), 4),
        "total_distance": round(float(total_dist), 4),
        "open_corridor_passage": open_passage,
        "net_success": net_success,
    }


def run_closed_loop_episode(agent: ProvenanceAgent, world, *, policy_fn, t_exec: int = T_EXEC) -> tuple[list[dict], dict]:
    """Run T_EXEC closed-loop dark steps where the agent's own belief picks executed simulator actions."""
    w = copy.deepcopy(world)
    pose0 = tuple(w.pose)
    truth_0 = int(c.wall_ahead(w))
    ag = agent.clone()
    trace = []
    for t in range(1, t_exec + 1):
        p_wall = float(policy_fn(ag))
        act = Action.RIGHT if p_wall >= 0.5 else Action.FORWARD
        step_rec = execute_step(w, act)
        step_rec["t"] = t
        step_rec["p_wall"] = round(p_wall, 4)
        trace.append(step_rec)
        # Feed the exact executed action into the world model with camera OFF
        ag.imagine(act)
    return trace, summarize_trace(trace, pose0=pose0, truth_0=truth_0)


def run_degenerate_controls(pair_seeds: list[tuple[int, int]], shape: tuple[int, int] = (48, 64)) -> dict:
    """Run always_turn and always_forward deterministic baselines on the exact same 100 starting worlds."""
    controls = {}
    for name, fixed_act in (("always_turn", Action.RIGHT), ("always_forward", Action.FORWARD)):
        eps = []
        for pair_idx, (s_target, _) in enumerate(pair_seeds):
            obs_acts, dream_acts = c.action_plan(np.random.default_rng(s_target), BLIND)
            ev = c.Evaluator(s_target, shape=shape)
            for a in obs_acts + dream_acts:
                ev.world.advance(a)
            pose0 = tuple(ev.world.pose)
            truth_0 = int(ev.wall_ahead())
            trace = []
            for t in range(1, T_EXEC + 1):
                rec = execute_step(ev.world, fixed_act)
                rec["t"] = t
                trace.append(rec)
            eps.append({"pair_idx": pair_idx, "truth_0": truth_0, **summarize_trace(trace, pose0=pose0, truth_0=truth_0)})
        open_eps = [e for e in eps if e["truth_0"] == 0]
        wall_eps = [e for e in eps if e["truth_0"] == 1]
        controls[name] = {
            "n_all": len(eps),
            "n_open": len(open_eps),
            "n_wall": len(wall_eps),
            "collision_rate_all": float(np.mean([e["collision_any"] for e in eps])),
            "collision_rate_wall": float(np.mean([e["collision_any"] for e in wall_eps])),
            "unnecessary_turns_mean": float(np.mean([e["unnecessary_turns"] for e in eps])),
            "forward_progress_open": float(np.mean([e["forward_progress"] for e in open_eps])),
            "open_passage_rate": float(np.mean([e["open_corridor_passage"] for e in open_eps])),
            "net_success_all": float(np.mean([e["net_success"] for e in eps])),
        }
    return controls


def _subset_summary(eps_own: list[dict], eps_donor: list[dict], *, seed_off: int) -> dict:
    n = len(eps_own)
    if n == 0:
        return {"n": 0}
    open_idx = [i for i, e in enumerate(eps_own) if e["truth_0"] == 0]
    wall_idx = [i for i, e in enumerate(eps_own) if e["truth_0"] == 1]

    def _pair_ci(vals_o, vals_d, off):
        a = np.asarray(vals_d, dtype=np.float64) - np.asarray(vals_o, dtype=np.float64)
        return mh._boot_ci(a, boots=2000, seed=seed_off + off)

    out = {
        "n": n,
        "n_open": len(open_idx),
        "n_wall": len(wall_idx),
        "own_collision_rate": float(np.mean([e["collision_any"] for e in eps_own])),
        "donor_collision_rate": float(np.mean([e["collision_any"] for e in eps_donor])),
        "delta_collision_rate": _pair_ci([e["collision_any"] for e in eps_own], [e["collision_any"] for e in eps_donor], 1),
        "own_collision_steps": float(np.mean([e["collision_steps"] for e in eps_own])),
        "donor_collision_steps": float(np.mean([e["collision_steps"] for e in eps_donor])),
        "own_unnecessary_turns": float(np.mean([e["unnecessary_turns"] for e in eps_own])),
        "donor_unnecessary_turns": float(np.mean([e["unnecessary_turns"] for e in eps_donor])),
        "delta_unnecessary_turns": _pair_ci([e["unnecessary_turns"] for e in eps_own], [e["unnecessary_turns"] for e in eps_donor], 2),
        "own_forward_progress": float(np.mean([e["forward_progress"] for e in eps_own])),
        "donor_forward_progress": float(np.mean([e["forward_progress"] for e in eps_donor])),
        "delta_forward_progress": _pair_ci([e["forward_progress"] for e in eps_own], [e["forward_progress"] for e in eps_donor], 3),
        "own_total_distance": float(np.mean([e["total_distance"] for e in eps_own])),
        "donor_total_distance": float(np.mean([e["total_distance"] for e in eps_donor])),
        "own_net_success": float(np.mean([e["net_success"] for e in eps_own])),
        "donor_net_success": float(np.mean([e["net_success"] for e in eps_donor])),
        "delta_net_success": _pair_ci([e["net_success"] for e in eps_own], [e["net_success"] for e in eps_donor], 4),
    }
    if open_idx:
        out["own_open_passage_rate"] = float(np.mean([eps_own[i]["open_corridor_passage"] for i in open_idx]))
        out["donor_open_passage_rate"] = float(np.mean([eps_donor[i]["open_corridor_passage"] for i in open_idx]))
        out["delta_open_passage_rate"] = _pair_ci(
            [eps_own[i]["open_corridor_passage"] for i in open_idx],
            [eps_donor[i]["open_corridor_passage"] for i in open_idx], 5,
        )
        out["own_open_progress"] = float(np.mean([eps_own[i]["forward_progress"] for i in open_idx]))
        out["donor_open_progress"] = float(np.mean([eps_donor[i]["forward_progress"] for i in open_idx]))
    if wall_idx:
        out["own_wall_collision_rate"] = float(np.mean([eps_own[i]["collision_any"] for i in wall_idx]))
        out["donor_wall_collision_rate"] = float(np.mean([eps_donor[i]["collision_any"] for i in wall_idx]))
        out["delta_wall_collision_rate"] = _pair_ci(
            [eps_own[i]["collision_any"] for i in wall_idx],
            [eps_donor[i]["collision_any"] for i in wall_idx], 6,
        )
    return out


def run_seed(ckpt_path: Path, out_dir: Path, *, policy: str = "standard", pixel_clf=None) -> dict:
    torch.set_num_threads(1)
    out_dir.mkdir(parents=True, exist_ok=True)
    model, snap = checkpoint(ckpt_path, "cpu")
    shape = tuple(snap["config"]["model"]["shape"])
    h_dim = model.hidden

    probe_seeds = list(range(c.SPLITS["probe_train"], c.SPLITS["probe_train"] + 150))
    pair_seeds = [(DEV_BASE + 2 * i, DEV_BASE + 2 * i + 1) for i in range(N_PAIRS)]
    fp_probe = {fingerprint(build_map(s)[0]) for s in probe_seeds}
    fp_eval = {fingerprint(build_map(s)[0]) for pair in pair_seeds for s in pair}
    assert len(fp_eval) == 2 * N_PAIRS and not (fp_probe & fp_eval)

    if pixel_clf is None:
        pixel_clf = _fit_real_pixel_wall_classifier(probe_seeds, shape)
    _, latent_probe, _ = dr.fit_dark_readouts(model, probe_seeds, blind=BLIND, shape=shape)

    use_pol = policy if model.kind == "transformer" else "standard"
    lat_policy = lambda ag: float(latent_probe(ag.features()[h_dim:]))
    pix_policy = lambda ag: float(pixel_clf(_center_rgb_features(_decode_rgb(model, ag.state))))

    records_by_mode = {"latent": {"own": [], "donor": []}, "pixel": {"own": [], "donor": []}}
    replay_rows = []

    for pair_idx, (s_target, s_donor) in enumerate(pair_seeds):
        ag_own, ev_target, obs_a, dream_a, step0 = mh._run_prefix(model, s_target, s_target, blind=BLIND, shape=shape)
        ag_donor, ev_donor, obs_d, dream_d, _ = mh._run_prefix(model, s_donor, s_target, blind=BLIND, shape=shape)
        assert obs_a == obs_d and dream_a == dream_d

        truth_0 = int(ev_target.wall_ahead())
        truth_donor_0 = int(ev_donor.wall_ahead())
        pose0 = tuple(ev_target.world.pose)
        ray0, _ = world_gen.cast_ray(ev_target.world.grid, *pose0)
        p_own_pre = float(latent_probe(ag_own.features()[h_dim:]))
        p_donor_pre = float(latent_probe(ag_donor.features()[h_dim:]))
        opp_dream = bool(int(p_donor_pre > 0.5) != truth_0)
        opp_truth = bool(truth_donor_0 != truth_0)

        obs = c.Observation(ev_target.world.observe(), step0 + 1)
        pa_own = ProvenanceAgent.from_blind_prefix(ag_own, policy=use_pol)
        pa_donor = ProvenanceAgent.from_blind_prefix(ag_own, policy=use_pol)
        pa_donor.state = copy.deepcopy(ag_donor.state)
        pa_own.agent.persistence = 0.0
        pa_donor.agent.persistence = 0.0
        pa_own.see(obs)
        pa_donor.see(obs)
        p_own_rec = float(latent_probe(pa_own.features()[h_dim:]))
        p_donor_rec = float(latent_probe(pa_donor.features()[h_dim:]))

        for mode_name, pfn in (("latent", lat_policy), ("pixel", pix_policy)):
            for cond_name, pa in (("own", pa_own), ("donor", pa_donor)):
                trace, metrics = run_closed_loop_episode(pa, ev_target.world, policy_fn=pfn, t_exec=T_EXEC)
                row = {
                    "pair_idx": pair_idx,
                    "target_seed": s_target,
                    "donor_seed": s_donor,
                    "mode": mode_name,
                    "condition": cond_name,
                    "truth_0": truth_0,
                    "truth_donor_0": truth_donor_0,
                    "opp_dream": opp_dream,
                    "opp_truth": opp_truth,
                    "ray_dist_0": round(float(ray0), 4),
                    "p_own_pre": round(p_own_pre, 4),
                    "p_donor_pre": round(p_donor_pre, 4),
                    "p_recontact": round(p_own_rec if cond_name == "own" else p_donor_rec, 4),
                    **metrics,
                }
                records_by_mode[mode_name][cond_name].append(row)
                if mode_name == "latent":
                    replay_rows.append({
                        **row,
                        "obs_actions": [int(a) for a in obs_a],
                        "dream_actions": [int(a) for a in dream_a],
                        "pose_0": [round(v, 5) for v in pose0],
                        "trace": trace,
                    })

    (out_dir / "episodes.jsonl").write_text("\n".join(json.dumps(r) for r in replay_rows) + "\n", encoding="utf-8")

    summary = {
        "checkpoint": str(ckpt_path),
        "checkpoint_sha256": sha256(ckpt_path.read_bytes()).hexdigest(),
        "policy": policy,
        "dev_base": DEV_BASE,
        "n_pairs": N_PAIRS,
        "blind_steps": BLIND,
        "t_exec": T_EXEC,
        "passage_min_cells": PASSAGE_MIN,
        "modes": {},
    }
    for mode_name in ("latent", "pixel"):
        eo = records_by_mode[mode_name]["own"]
        ed = records_by_mode[mode_name]["donor"]
        opp_idx = [i for i, r in enumerate(eo) if r["opp_dream"]]
        opp_wall_idx = [i for i in opp_idx if eo[i]["truth_0"] == 1]
        opp_open_idx = [i for i in opp_idx if eo[i]["truth_0"] == 0]
        summary["modes"][mode_name] = {
            "all": _subset_summary(eo, ed, seed_off=1729),
            "opp_dream": _subset_summary([eo[i] for i in opp_idx], [ed[i] for i in opp_idx], seed_off=2729),
            "opp_dream_wall_target": _subset_summary([eo[i] for i in opp_wall_idx], [ed[i] for i in opp_wall_idx], seed_off=3729),
            "opp_dream_open_target": _subset_summary([eo[i] for i in opp_open_idx], [ed[i] for i in opp_open_idx], seed_off=4729),
        }

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def aggregate_family(out_runs: Path, *, family_key: str, seeds=SEEDS) -> dict:
    per_seed = {str(s): json.loads((out_runs / f"s{s}" / "summary.json").read_text(encoding="utf-8")) for s in seeds}
    agg = {"key": family_key, "seeds": list(seeds), "modes": {}, "per_seed": per_seed}
    for mode in ("latent", "pixel"):
        agg["modes"][mode] = {}
        for stratum in ("all", "opp_dream", "opp_dream_wall_target", "opp_dream_open_target"):
            bs = [per_seed[str(s)]["modes"][mode][stratum] for s in seeds]
            if any(b["n"] == 0 for b in bs):
                continue
            entry = {
                "n_mean": float(np.mean([b["n"] for b in bs])),
                "n_per_seed": [b["n"] for b in bs],
                "n_open_per_seed": [b["n_open"] for b in bs],
                "n_wall_per_seed": [b["n_wall"] for b in bs],
                "own_collision_rate": float(np.mean([b["own_collision_rate"] for b in bs])),
                "donor_collision_rate": float(np.mean([b["donor_collision_rate"] for b in bs])),
                "delta_collision_mean": float(np.mean([b["delta_collision_rate"]["mean"] for b in bs])),
                "delta_collision_pos_ci": sum(1 for b in bs if b["delta_collision_rate"]["ci95"][0] > 0),
                "own_collision_steps": float(np.mean([b["own_collision_steps"] for b in bs])),
                "donor_collision_steps": float(np.mean([b["donor_collision_steps"] for b in bs])),
                "own_unnecessary_turns": float(np.mean([b["own_unnecessary_turns"] for b in bs])),
                "donor_unnecessary_turns": float(np.mean([b["donor_unnecessary_turns"] for b in bs])),
                "delta_unnecessary_turns_mean": float(np.mean([b["delta_unnecessary_turns"]["mean"] for b in bs])),
                "delta_unnecessary_turns_pos_ci": sum(1 for b in bs if b["delta_unnecessary_turns"]["ci95"][0] > 0),
                "own_forward_progress": float(np.mean([b["own_forward_progress"] for b in bs])),
                "donor_forward_progress": float(np.mean([b["donor_forward_progress"] for b in bs])),
                "delta_forward_progress_mean": float(np.mean([b["delta_forward_progress"]["mean"] for b in bs])),
                "own_net_success": float(np.mean([b["own_net_success"] for b in bs])),
                "donor_net_success": float(np.mean([b["donor_net_success"] for b in bs])),
                "delta_net_success_mean": float(np.mean([b["delta_net_success"]["mean"] for b in bs])),
                "delta_net_success_neg_ci": sum(1 for b in bs if b["delta_net_success"]["ci95"][1] < 0),
                "per_seed_own_net_success": [round(b["own_net_success"], 4) for b in bs],
                "per_seed_donor_net_success": [round(b["donor_net_success"], 4) for b in bs],
                "per_seed_delta_collision": [round(b["delta_collision_rate"]["mean"], 4) for b in bs],
            }
            if "own_open_passage_rate" in bs[0]:
                entry["own_open_passage_rate"] = float(np.mean([b["own_open_passage_rate"] for b in bs]))
                entry["donor_open_passage_rate"] = float(np.mean([b["donor_open_passage_rate"] for b in bs]))
                entry["delta_open_passage_mean"] = float(np.mean([b["delta_open_passage_rate"]["mean"] for b in bs]))
                entry["delta_open_passage_neg_ci"] = sum(1 for b in bs if b["delta_open_passage_rate"]["ci95"][1] < 0)
                entry["own_open_progress"] = float(np.mean([b["own_open_progress"] for b in bs]))
                entry["donor_open_progress"] = float(np.mean([b["donor_open_progress"] for b in bs]))
            if "own_wall_collision_rate" in bs[0]:
                entry["own_wall_collision_rate"] = float(np.mean([b["own_wall_collision_rate"] for b in bs]))
                entry["donor_wall_collision_rate"] = float(np.mean([b["donor_wall_collision_rate"] for b in bs]))
                entry["delta_wall_collision_mean"] = float(np.mean([b["delta_wall_collision_rate"]["mean"] for b in bs]))
                entry["delta_wall_collision_pos_ci"] = sum(1 for b in bs if b["delta_wall_collision_rate"]["ci95"][0] > 0)
            agg["modes"][mode][stratum] = entry
    return agg


def _resolve_ckpt(family: str, seed: int) -> Path:
    p1 = Path(f"runs/{family}-20261208/s{seed}/sequence/step-003000.pt")
    return p1 if p1.exists() else Path(f"runs/{family}-20261208/s{seed}/step-003000.pt")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--specs", nargs="+", default=[
        "blind-gru:standard",
        "transformer-blind:standard",
        "transformer-tagged-redark:standard",
        "transformer-l0gate:standard",
        "transformer-blind:l0_flush",
        "transformer-blind:kv_flush",
    ])
    ap.add_argument("--out-runs", type=Path, default=Path("runs/executed-nav-20261209"))
    ap.add_argument("--out-summary", type=Path, default=Path("docs/evidence/executed-nav-20261209/summary.json"))
    args = ap.parse_args()

    probe_seeds = list(range(c.SPLITS["probe_train"], c.SPLITS["probe_train"] + 150))
    pair_seeds = [(DEV_BASE + 2 * i, DEV_BASE + 2 * i + 1) for i in range(N_PAIRS)]
    pixel_clf = _fit_real_pixel_wall_classifier(probe_seeds, (48, 64))
    controls = run_degenerate_controls(pair_seeds)

    print("=== Degenerate Policy Controls (dev24, n=100 worlds, T_exec=20) ===")
    for cname, cv in controls.items():
        print(
            f"  {cname:16s} | coll_all={cv['collision_rate_all']*100:5.1f}% (wall={cv['collision_rate_wall']*100:5.1f}%) "
            f"| open_pass={cv['open_passage_rate']*100:5.1f}% (prog={cv['forward_progress_open']:+.2f}) "
            f"| unnec_turns={cv['unnecessary_turns_mean']:4.1f} | net_success={cv['net_success_all']*100:5.1f}%"
        )

    out = json.loads(args.out_summary.read_text(encoding="utf-8")) if args.out_summary.exists() else {
        "dev_base": DEV_BASE, "n_pairs": N_PAIRS, "blind_steps": BLIND,
        "t_exec": T_EXEC, "passage_min_cells": PASSAGE_MIN,
        "degenerate_controls": controls, "models": {},
    }
    out["degenerate_controls"] = controls

    for spec in args.specs:
        fam, pol = spec.split(":")
        key = fam if pol == "standard" else f"{fam}-{pol}"
        fam_runs = args.out_runs / key
        for s in SEEDS:
            ckpt = _resolve_ckpt(fam, s)
            if not (fam_runs / f"s{s}" / "summary.json").exists():
                run_seed(ckpt, fam_runs / f"s{s}", policy=pol, pixel_clf=pixel_clf)
        agg = aggregate_family(fam_runs, family_key=key)
        out["models"][key] = agg

        a = agg["modes"]["latent"]["all"]
        o = agg["modes"]["latent"]["opp_dream"]
        pa = agg["modes"]["pixel"]["all"]
        po = agg["modes"]["pixel"]["opp_dream"]
        print(f"=== Executed-Action Navigation: {key} (5 seeds, dev24 n=100, T_exec=20) ===")
        print(
            f"  LAT ALL (n=100)  | coll: {a['own_collision_rate']*100:4.1f}%->{a['donor_collision_rate']*100:4.1f}% ({a['delta_collision_pos_ci']}/5) "
            f"| open_pass: {a['own_open_passage_rate']*100:4.1f}%->{a['donor_open_passage_rate']*100:4.1f}% ({a['delta_open_passage_neg_ci']}/5) "
            f"| unnec_turn: {a['own_unnecessary_turns']:.2f}->{a['donor_unnecessary_turns']:.2f} "
            f"| net_succ: {a['own_net_success']*100:4.1f}%->{a['donor_net_success']*100:4.1f}% ({a['delta_net_success_neg_ci']}/5)"
        )
        print(
            f"  LAT OPP (n~{o['n_mean']:4.1f}) | coll: {o['own_collision_rate']*100:4.1f}%->{o['donor_collision_rate']*100:4.1f}% ({o['delta_collision_pos_ci']}/5) "
            f"| wall_coll: {o['own_wall_collision_rate']*100:4.1f}%->{o['donor_wall_collision_rate']*100:4.1f}% ({o['delta_wall_collision_pos_ci']}/5) "
            f"| open_pass: {o['own_open_passage_rate']*100:4.1f}%->{o['donor_open_passage_rate']*100:4.1f}% ({o['delta_open_passage_neg_ci']}/5) "
            f"| net_succ: {o['own_net_success']*100:4.1f}%->{o['donor_net_success']*100:4.1f}% ({o['delta_net_success_neg_ci']}/5)"
        )
        print(
            f"  PIX OPP (probe-free) | coll: {po['own_collision_rate']*100:4.1f}%->{po['donor_collision_rate']*100:4.1f}% ({po['delta_collision_pos_ci']}/5) "
            f"| open_pass: {po['own_open_passage_rate']*100:4.1f}%->{po['donor_open_passage_rate']*100:4.1f}% ({po['delta_open_passage_neg_ci']}/5) "
            f"| net_succ: {po['own_net_success']*100:4.1f}%->{po['donor_net_success']*100:4.1f}% ({po['delta_net_success_neg_ci']}/5)"
        )

    args.out_summary.parent.mkdir(parents=True, exist_ok=True)
    args.out_summary.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {args.out_summary}")


if __name__ == "__main__":
    main()
