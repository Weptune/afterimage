"""Natural Own-History Error Recurrence Funnel Assay (dev25_natural_recurrence).

Runs each model strictly with its own history throughout (zero donor swap, zero synthetic
edit) on N=500 fresh unique worlds per seed (dev25 = 1993000..1993499; 2,500 model-world
trials per 5-seed family).

Pre-specified episode & funnel definitions (fixed before scoring dev25):
  Episode: observe (4 steps) -> blind (12 steps) -> direct recontact R=1 (own target frame)
           -> vision OFF again for two parallel branches:
              (a) stationary dark rollout (Action.WAIT, h = 1..12)
              (b) closed-loop executed simulator navigation (T_exec = 20 dark steps)

  Funnel (latent readout primary; probe-free pixel readout secondary):
    1. n_tested:         500 fresh worlds per seed.
    2. initial_error:    int(p_pre > 0.5) != truth_0  (wrong own prediction before recontact).
    3. corrected:        initial_error AND int(p_r0 > 0.5) == truth_0  (real frame fixed it).
    4. recurred_h{k}:    corrected AND int(p_k > 0.5) != truth_0  (same error returned at step k).
    5. recurred_any_h8:  corrected AND any(int(p_k > 0.5) != truth_0 for k in 1..8)  [PRIMARY].
    6. recurred_any_h12: corrected AND any(int(p_k > 0.5) != truth_0 for k in 1..12).
    7. action_flipped:   corrected AND in closed-loop execution, step t=1 chose the right action
                         for truth_0, then at some later dark step t>=2 (while true wall_ahead_before
                         was still equal to truth_0) the model flipped to the opposite action.
    8. recurred_exec_fail: recurred_any_h8 AND (not net_success in closed-loop execution).

Reports per-family funnel, unconditional event rates (denominator = all 500 worlds),
first-return-step timing, AND paired common-world comparisons (all 500 worlds, common
initial-error worlds, and common corrected worlds) across architectures and gates.
"""

from __future__ import annotations

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from afterimage import contamination as c
from afterimage import dark_reemergence as dr
from afterimage import matched_history as mh
from afterimage.environment import Action, build_map, fingerprint
from afterimage.provenance import ProvenanceAgent
from afterimage.training import checkpoint
from scripts.dark_navigation_assay import _center_rgb_features, _decode_rgb, _fit_real_pixel_wall_classifier
from scripts.executed_navigation_assay import T_EXEC, _resolve_ckpt, run_closed_loop_episode

SEEDS = (1729, 1730, 1731, 1732, 1733)
DEV_BASE = 1_993_000
N_WORLDS = 500
BLIND = 12
MAX_H = 12
PRIMARY_H = 8
REPORT_HS = (1, 2, 4, 8, 12)


def _action_flipped_under_same_truth(trace: list[dict], truth_0: int) -> tuple[bool, int | None]:
    """True if t=1 chose the correct action for truth_0 and a later step flipped while truth_0 still held."""
    if not trace:
        return False, None
    right_act = int(Action.RIGHT if truth_0 == 1 else Action.FORWARD)
    if trace[0]["action"] != right_act:
        return False, None
    for step in trace[1:]:
        if step["wall_ahead_before"] == truth_0 and step["action"] != right_act:
            return True, int(step["t"])
    return False, None


def run_seed(ckpt_path: Path, out_dir: Path, *, policy: str = "standard", pixel_clf=None) -> dict:
    torch.set_num_threads(1)
    out_dir.mkdir(parents=True, exist_ok=True)
    model, snap = checkpoint(ckpt_path, "cpu")
    shape = tuple(snap["config"]["model"]["shape"])
    h_dim = model.hidden

    probe_seeds = list(range(c.SPLITS["probe_train"], c.SPLITS["probe_train"] + 150))
    world_seeds = list(range(DEV_BASE, DEV_BASE + N_WORLDS))
    fp_probe = {fingerprint(build_map(s)[0]) for s in probe_seeds}
    fp_eval = {fingerprint(build_map(s)[0]) for s in world_seeds}
    assert len(fp_eval) == N_WORLDS and not (fp_probe & fp_eval)

    if pixel_clf is None:
        pixel_clf = _fit_real_pixel_wall_classifier(probe_seeds, shape)
    _, latent_probe, _ = dr.fit_dark_readouts(model, probe_seeds, blind=BLIND, shape=shape)

    use_pol = policy if model.kind == "transformer" else "standard"
    lat_policy = lambda ag: float(latent_probe(ag.features()[h_dim:]))
    pix_read = lambda ag: float(pixel_clf(_center_rgb_features(_decode_rgb(model, ag.state))))

    rows = []
    for idx, s_world in enumerate(world_seeds):
        ag_own, ev, obs_a, dream_a, step0 = mh._run_prefix(model, s_world, s_world, blind=BLIND, shape=shape)
        truth_0 = int(ev.wall_ahead())

        p_pre = float(latent_probe(ag_own.features()[h_dim:]))
        p_pre_pix = pix_read(ag_own)

        obs = c.Observation(ev.world.observe(), step0 + 1)
        pa = ProvenanceAgent.from_blind_prefix(ag_own, policy=use_pol)
        pa.agent.persistence = 0.0
        pa.see(obs)

        p_r0 = float(latent_probe(pa.features()[h_dim:]))
        p_r0_pix = pix_read(pa)

        # (a) Stationary dark rollout h = 1..MAX_H
        stat = pa.clone()
        p_dark = {}
        p_dark_pix = {}
        for h in range(1, MAX_H + 1):
            stat.imagine(Action.WAIT)
            p_dark[h] = float(latent_probe(stat.features()[h_dim:]))
            if h in REPORT_HS:
                p_dark_pix[h] = pix_read(stat)

        # (b) Closed-loop executed simulator navigation (T_exec = 20)
        trace, nav_metrics = run_closed_loop_episode(pa, ev.world, policy_fn=lat_policy, t_exec=T_EXEC)
        act_flipped, act_flip_step = _action_flipped_under_same_truth(trace, truth_0)

        # Latent funnel flags
        init_err = bool(int(p_pre > 0.5) != truth_0)
        corrected = bool(init_err and (int(p_r0 > 0.5) == truth_0))
        rec_steps = [h for h in range(1, MAX_H + 1) if corrected and (int(p_dark[h] > 0.5) != truth_0)]
        first_ret = rec_steps[0] if rec_steps else None
        rec_any_h8 = bool(any(h <= PRIMARY_H for h in rec_steps))
        rec_any_h12 = bool(len(rec_steps) > 0)

        # Pixel funnel flags (at REPORT_HS)
        init_err_pix = bool(int(p_pre_pix > 0.5) != truth_0)
        corrected_pix = bool(init_err_pix and (int(p_r0_pix > 0.5) == truth_0))
        rec_pix_h8 = bool(corrected_pix and any(int(p_dark_pix[h] > 0.5) != truth_0 for h in (1, 2, 4, 8)))

        rows.append({
            "world_idx": idx,
            "world_seed": s_world,
            "truth_0": truth_0,
            "p_pre": round(p_pre, 4),
            "p_r0": round(p_r0, 4),
            "p_dark": {str(h): round(p_dark[h], 4) for h in range(1, MAX_H + 1)},
            "p_pre_pix": round(p_pre_pix, 4),
            "p_r0_pix": round(p_r0_pix, 4),
            "p_dark_pix": {str(h): round(p_dark_pix[h], 4) for h in REPORT_HS},
            "initial_error": init_err,
            "corrected": corrected,
            "recurred_at": {str(h): bool(corrected and int(p_dark[h] > 0.5) != truth_0) for h in REPORT_HS},
            "recurred_any_h8": rec_any_h8,
            "recurred_any_h12": rec_any_h12,
            "first_return_step": first_ret,
            "dark_err_h4": bool(int(p_dark[4] > 0.5) != truth_0),
            "dark_err_h8": bool(int(p_dark[8] > 0.5) != truth_0),
            "initial_error_pix": init_err_pix,
            "corrected_pix": corrected_pix,
            "recurred_pix_h8": rec_pix_h8,
            "action_flipped": bool(corrected and act_flipped),
            "action_flip_step": act_flip_step if (corrected and act_flipped) else None,
            "recurred_and_action_flipped": bool(rec_any_h8 and act_flipped),
            "recurred_and_exec_fail": bool(rec_any_h8 and (not nav_metrics["net_success"])),
            "exec_collision_any": bool(nav_metrics["collision_any"]),
            "exec_open_passage": bool(nav_metrics["open_corridor_passage"]),
            "exec_net_success": bool(nav_metrics["net_success"]),
            "exec_unnecessary_turns": int(nav_metrics["unnecessary_turns"]),
            "exec_forward_progress": float(nav_metrics["forward_progress"]),
        })

    (out_dir / "worlds.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    n = len(rows)
    n_err = sum(r["initial_error"] for r in rows)
    n_corr = sum(r["corrected"] for r in rows)
    n_rec_h8 = sum(r["recurred_any_h8"] for r in rows)
    n_rec_h12 = sum(r["recurred_any_h12"] for r in rows)
    n_act_flip = sum(r["action_flipped"] for r in rows)
    n_rec_act_flip = sum(r["recurred_and_action_flipped"] for r in rows)
    n_rec_exec_fail = sum(r["recurred_and_exec_fail"] for r in rows)
    first_steps = [r["first_return_step"] for r in rows if r["first_return_step"] is not None]

    n_err_pix = sum(r["initial_error_pix"] for r in rows)
    n_corr_pix = sum(r["corrected_pix"] for r in rows)
    n_rec_pix = sum(r["recurred_pix_h8"] for r in rows)

    summary = {
        "checkpoint": str(ckpt_path),
        "checkpoint_sha256": sha256(ckpt_path.read_bytes()).hexdigest(),
        "policy": policy,
        "dev_base": DEV_BASE,
        "n_worlds": n,
        "blind_steps": BLIND,
        "primary_h": PRIMARY_H,
        "max_h": MAX_H,
        "funnel": {
            "n_tested": n,
            "n_initial_error": n_err,
            "initial_error_rate": n_err / n,
            "n_corrected": n_corr,
            "correction_rate_given_error": (n_corr / n_err) if n_err else 0.0,
            "n_recurred_at": {str(h): sum(r["recurred_at"][str(h)] for r in rows) for h in REPORT_HS},
            "cond_recurrence_at": {
                str(h): (sum(r["recurred_at"][str(h)] for r in rows) / n_corr) if n_corr else 0.0
                for h in REPORT_HS
            },
            "n_recurred_any_h8": n_rec_h8,
            "cond_recurrence_any_h8": (n_rec_h8 / n_corr) if n_corr else 0.0,
            "uncond_recurrence_any_h8": n_rec_h8 / n,
            "n_recurred_any_h12": n_rec_h12,
            "cond_recurrence_any_h12": (n_rec_h12 / n_corr) if n_corr else 0.0,
            "uncond_recurrence_any_h12": n_rec_h12 / n,
            "n_action_flipped": n_act_flip,
            "cond_action_flipped": (n_act_flip / n_corr) if n_corr else 0.0,
            "uncond_action_flipped": n_act_flip / n,
            "n_recurred_and_action_flipped": n_rec_act_flip,
            "n_recurred_and_exec_fail": n_rec_exec_fail,
            "uncond_recurred_and_exec_fail": n_rec_exec_fail / n,
            "first_return_step_hist": {str(h): first_steps.count(h) for h in range(1, MAX_H + 1)},
            "first_return_step_median": float(np.median(first_steps)) if first_steps else None,
        },
        "pixel_funnel": {
            "n_initial_error": n_err_pix,
            "n_corrected": n_corr_pix,
            "n_recurred_h8": n_rec_pix,
            "cond_recurrence_h8": (n_rec_pix / n_corr_pix) if n_corr_pix else 0.0,
            "uncond_recurrence_h8": n_rec_pix / n,
        },
        "unconditional_all_worlds": {
            "pre_error_rate": n_err / n,
            "r0_error_rate": float(np.mean([int(r["p_r0"] > 0.5) != r["truth_0"] for r in rows])),
            "dark_err_h4": float(np.mean([r["dark_err_h4"] for r in rows])),
            "dark_err_h8": float(np.mean([r["dark_err_h8"] for r in rows])),
            "exec_collision_rate": float(np.mean([r["exec_collision_any"] for r in rows])),
            "exec_net_success": float(np.mean([r["exec_net_success"] for r in rows])),
            "exec_unnecessary_turns": float(np.mean([r["exec_unnecessary_turns"] for r in rows])),
        },
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def _load_rows(run_dir: Path, seed: int) -> list[dict]:
    lines = (run_dir / f"s{seed}" / "worlds.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(ln) for ln in lines if ln.strip()]


def paired_comparison(runs_root: Path, key_a: str, key_b: str, seeds=SEEDS) -> dict:
    """Paired common-world comparison (key_b minus key_a) across all 5 seeds."""
    per_seed = {}
    for s in seeds:
        ra = _load_rows(runs_root / key_a, s)
        rb = _load_rows(runs_root / key_b, s)
        assert len(ra) == len(rb) == N_WORLDS

        # 1. All 500 common worlds (unconditional)
        d_uncond_rec = np.array([int(b["recurred_any_h8"]) - int(a["recurred_any_h8"]) for a, b in zip(ra, rb)], dtype=np.float64)
        d_uncond_rec12 = np.array([int(b["recurred_any_h12"]) - int(a["recurred_any_h12"]) for a, b in zip(ra, rb)], dtype=np.float64)
        d_uncond_act = np.array([int(b["action_flipped"]) - int(a["action_flipped"]) for a, b in zip(ra, rb)], dtype=np.float64)
        d_uncond_fail = np.array([int(b["recurred_and_exec_fail"]) - int(a["recurred_and_exec_fail"]) for a, b in zip(ra, rb)], dtype=np.float64)
        d_dark_h4 = np.array([int(b["dark_err_h4"]) - int(a["dark_err_h4"]) for a, b in zip(ra, rb)], dtype=np.float64)
        d_net_succ = np.array([int(b["exec_net_success"]) - int(a["exec_net_success"]) for a, b in zip(ra, rb)], dtype=np.float64)
        d_coll = np.array([int(b["exec_collision_any"]) - int(a["exec_collision_any"]) for a, b in zip(ra, rb)], dtype=np.float64)

        # 2. Common corrected worlds (both models made initial error AND both corrected at r0)
        both_corr = [(a, b) for a, b in zip(ra, rb) if a["corrected"] and b["corrected"]]
        n_bc = len(both_corr)
        if n_bc > 0:
            bc_a_rec = float(np.mean([a["recurred_any_h8"] for a, _ in both_corr]))
            bc_b_rec = float(np.mean([b["recurred_any_h8"] for _, b in both_corr]))
            bc_d_rec = mh._boot_ci(
                np.array([int(b["recurred_any_h8"]) - int(a["recurred_any_h8"]) for a, b in both_corr], dtype=np.float64),
                boots=2000, seed=s + 91,
            )
            bc_a_act = float(np.mean([a["action_flipped"] for a, _ in both_corr]))
            bc_b_act = float(np.mean([b["action_flipped"] for _, b in both_corr]))
            bc_d_act = mh._boot_ci(
                np.array([int(b["action_flipped"]) - int(a["action_flipped"]) for a, b in both_corr], dtype=np.float64),
                boots=2000, seed=s + 92,
            )
        else:
            bc_a_rec = bc_b_rec = bc_a_act = bc_b_act = 0.0
            bc_d_rec = bc_d_act = {"mean": 0.0, "ci95": [0.0, 0.0]}

        per_seed[str(s)] = {
            "n_all": N_WORLDS,
            "all_delta_uncond_rec_h8": mh._boot_ci(d_uncond_rec, boots=2000, seed=s + 1),
            "all_delta_uncond_rec_h12": mh._boot_ci(d_uncond_rec12, boots=2000, seed=s + 2),
            "all_delta_uncond_action_flip": mh._boot_ci(d_uncond_act, boots=2000, seed=s + 3),
            "all_delta_uncond_rec_exec_fail": mh._boot_ci(d_uncond_fail, boots=2000, seed=s + 4),
            "all_delta_dark_err_h4": mh._boot_ci(d_dark_h4, boots=2000, seed=s + 5),
            "all_delta_exec_net_success": mh._boot_ci(d_net_succ, boots=2000, seed=s + 6),
            "all_delta_exec_collision": mh._boot_ci(d_coll, boots=2000, seed=s + 7),
            "n_both_corrected": n_bc,
            "both_corrected_a_rec_h8": bc_a_rec,
            "both_corrected_b_rec_h8": bc_b_rec,
            "both_corrected_delta_rec_h8": bc_d_rec,
            "both_corrected_a_action_flip": bc_a_act,
            "both_corrected_b_action_flip": bc_b_act,
            "both_corrected_delta_action_flip": bc_d_act,
        }

    ps = [per_seed[str(s)] for s in seeds]
    return {
        "a": key_a,
        "b": key_b,
        "direction": f"{key_b} minus {key_a}",
        "all_delta_uncond_rec_h8_mean": float(np.mean([x["all_delta_uncond_rec_h8"]["mean"] for x in ps])),
        "all_delta_uncond_rec_h8_neg_ci": sum(1 for x in ps if x["all_delta_uncond_rec_h8"]["ci95"][1] < 0),
        "all_delta_uncond_rec_h8_pos_ci": sum(1 for x in ps if x["all_delta_uncond_rec_h8"]["ci95"][0] > 0),
        "all_delta_uncond_action_flip_mean": float(np.mean([x["all_delta_uncond_action_flip"]["mean"] for x in ps])),
        "all_delta_uncond_rec_exec_fail_mean": float(np.mean([x["all_delta_uncond_rec_exec_fail"]["mean"] for x in ps])),
        "all_delta_dark_err_h4_mean": float(np.mean([x["all_delta_dark_err_h4"]["mean"] for x in ps])),
        "all_delta_exec_net_success_mean": float(np.mean([x["all_delta_exec_net_success"]["mean"] for x in ps])),
        "all_delta_exec_collision_mean": float(np.mean([x["all_delta_exec_collision"]["mean"] for x in ps])),
        "n_both_corrected_total": int(sum(x["n_both_corrected"] for x in ps)),
        "n_both_corrected_per_seed": [x["n_both_corrected"] for x in ps],
        "both_corrected_a_rec_h8_mean": float(np.mean([x["both_corrected_a_rec_h8"] for x in ps])),
        "both_corrected_b_rec_h8_mean": float(np.mean([x["both_corrected_b_rec_h8"] for x in ps])),
        "both_corrected_delta_rec_h8_mean": float(np.mean([x["both_corrected_delta_rec_h8"]["mean"] for x in ps])),
        "both_corrected_delta_rec_h8_neg_ci": sum(1 for x in ps if x["both_corrected_delta_rec_h8"]["ci95"][1] < 0),
        "both_corrected_a_action_flip_mean": float(np.mean([x["both_corrected_a_action_flip"] for x in ps])),
        "both_corrected_b_action_flip_mean": float(np.mean([x["both_corrected_b_action_flip"] for x in ps])),
        "per_seed": per_seed,
    }


def aggregate_family(out_runs: Path, *, family_key: str, seeds=SEEDS) -> dict:
    per_seed = {str(s): json.loads((out_runs / f"s{s}" / "summary.json").read_text(encoding="utf-8")) for s in seeds}
    fs = [per_seed[str(s)]["funnel"] for s in seeds]
    pf = [per_seed[str(s)]["pixel_funnel"] for s in seeds]
    ua = [per_seed[str(s)]["unconditional_all_worlds"] for s in seeds]

    tot_tested = sum(x["n_tested"] for x in fs)
    tot_err = sum(x["n_initial_error"] for x in fs)
    tot_corr = sum(x["n_corrected"] for x in fs)
    tot_rec8 = sum(x["n_recurred_any_h8"] for x in fs)
    tot_rec12 = sum(x["n_recurred_any_h12"] for x in fs)
    tot_flip = sum(x["n_action_flipped"] for x in fs)
    tot_rec_flip = sum(x["n_recurred_and_action_flipped"] for x in fs)
    tot_rec_fail = sum(x["n_recurred_and_exec_fail"] for x in fs)

    hist_tot = {str(h): sum(x["first_return_step_hist"][str(h)] for x in fs) for h in range(1, MAX_H + 1)}

    return {
        "key": family_key,
        "seeds": list(seeds),
        "pooled_totals": {
            "n_tested": tot_tested,
            "n_initial_error": tot_err,
            "initial_error_rate": tot_err / tot_tested,
            "n_corrected": tot_corr,
            "correction_rate_given_error": (tot_corr / tot_err) if tot_err else 0.0,
            "n_recurred_at": {str(h): sum(x["n_recurred_at"][str(h)] for x in fs) for h in REPORT_HS},
            "n_recurred_any_h8": tot_rec8,
            "cond_recurrence_any_h8_pooled": (tot_rec8 / tot_corr) if tot_corr else 0.0,
            "uncond_recurrence_any_h8_pooled": tot_rec8 / tot_tested,
            "n_recurred_any_h12": tot_rec12,
            "cond_recurrence_any_h12_pooled": (tot_rec12 / tot_corr) if tot_corr else 0.0,
            "uncond_recurrence_any_h12_pooled": tot_rec12 / tot_tested,
            "n_action_flipped": tot_flip,
            "cond_action_flipped_pooled": (tot_flip / tot_corr) if tot_corr else 0.0,
            "uncond_action_flipped_pooled": tot_flip / tot_tested,
            "n_recurred_and_action_flipped": tot_rec_flip,
            "n_recurred_and_exec_fail": tot_rec_fail,
            "uncond_recurred_and_exec_fail_pooled": tot_rec_fail / tot_tested,
            "first_return_step_hist": hist_tot,
        },
        "per_seed_means": {
            "initial_error_rate": float(np.mean([x["initial_error_rate"] for x in fs])),
            "cond_recurrence_any_h8": float(np.mean([x["cond_recurrence_any_h8"] for x in fs])),
            "uncond_recurrence_any_h8": float(np.mean([x["uncond_recurrence_any_h8"] for x in fs])),
            "cond_recurrence_any_h8_per_seed": [round(x["cond_recurrence_any_h8"], 4) for x in fs],
            "uncond_recurrence_any_h8_per_seed": [round(x["uncond_recurrence_any_h8"], 4) for x in fs],
            "n_corrected_per_seed": [x["n_corrected"] for x in fs],
            "n_recurred_any_h8_per_seed": [x["n_recurred_any_h8"] for x in fs],
            "cond_action_flipped": float(np.mean([x["cond_action_flipped"] for x in fs])),
            "uncond_action_flipped": float(np.mean([x["uncond_action_flipped"] for x in fs])),
            "pixel_cond_recurrence_h8": float(np.mean([x["cond_recurrence_h8"] for x in pf])),
            "pixel_uncond_recurrence_h8": float(np.mean([x["uncond_recurrence_h8"] for x in pf])),
            "all_dark_err_h4": float(np.mean([x["dark_err_h4"] for x in ua])),
            "all_exec_collision_rate": float(np.mean([x["exec_collision_rate"] for x in ua])),
            "all_exec_net_success": float(np.mean([x["exec_net_success"] for x in ua])),
        },
        "per_seed": per_seed,
    }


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
    ap.add_argument("--out-runs", type=Path, default=Path("runs/natural-recurrence-20261209"))
    ap.add_argument("--out-summary", type=Path, default=Path("docs/evidence/natural-recurrence-20261209/summary.json"))
    ap.add_argument("--aggregate-pairs", action="store_true")
    args = ap.parse_args()

    probe_seeds = list(range(c.SPLITS["probe_train"], c.SPLITS["probe_train"] + 150))
    pixel_clf = _fit_real_pixel_wall_classifier(probe_seeds, (48, 64))

    out = json.loads(args.out_summary.read_text(encoding="utf-8")) if args.out_summary.exists() else {
        "dev_base": DEV_BASE, "n_worlds_per_seed": N_WORLDS, "blind_steps": BLIND,
        "primary_h": PRIMARY_H, "max_h": MAX_H, "t_exec": T_EXEC,
        "models": {}, "paired_comparisons": {},
    }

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
        pt = agg["pooled_totals"]
        print(
            f"{key:30s} | tested={pt['n_tested']} -> init_err={pt['n_initial_error']:4d} ({pt['initial_error_rate']*100:4.1f}%) "
            f"-> corr={pt['n_corrected']:4d} ({pt['correction_rate_given_error']*100:4.1f}%) "
            f"-> rec_h8={pt['n_recurred_any_h8']:3d} (cond={pt['cond_recurrence_any_h8_pooled']*100:4.1f}%, uncond={pt['uncond_recurrence_any_h8_pooled']*100:4.2f}%) "
            f"| act_flip={pt['n_action_flipped']:3d} | rec+fail={pt['n_recurred_and_exec_fail']:3d}"
        )

    if args.aggregate_pairs:
        pairs = [
            ("transformer-tagged-redark", "transformer-l0gate"),
            ("transformer-blind", "transformer-l0gate"),
            ("transformer-blind", "transformer-blind-l0_flush"),
            ("transformer-blind", "transformer-blind-kv_flush"),
            ("transformer-blind", "transformer-tagged-redark"),
        ]
        for ka, kb in pairs:
            if ka in out["models"] and kb in out["models"]:
                pc = paired_comparison(args.out_runs, ka, kb)
                out["paired_comparisons"][f"{kb}_vs_{ka}"] = pc
                print(
                    f"PAIR {kb} - {ka}: "
                    f"uncond_rec_h8={pc['all_delta_uncond_rec_h8_mean']*100:+.2f}pp (negCI {pc['all_delta_uncond_rec_h8_neg_ci']}/5), "
                    f"common_corr(n={pc['n_both_corrected_total']})={pc['both_corrected_a_rec_h8_mean']*100:.1f}%->{pc['both_corrected_b_rec_h8_mean']*100:.1f}% "
                    f"({pc['both_corrected_delta_rec_h8_mean']*100:+.1f}pp, negCI {pc['both_corrected_delta_rec_h8_neg_ci']}/5), "
                    f"all_net_succ={pc['all_delta_exec_net_success_mean']*100:+.2f}pp"
                )

    args.out_summary.parent.mkdir(parents=True, exist_ok=True)
    args.out_summary.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {args.out_summary}")


if __name__ == "__main__":
    main()
