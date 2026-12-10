"""Selective-Update Two-Fact Assay Runner (dev29 = 1997000..1997199, dev30 = 1998000..1998399).

Validates the two-fact task invariants, scores the three non-learned baseline controls
(obs_only, mem_only, oracle), and evaluates world models across:
  * Controlled memory arms: vis_wrong_hid_right (PRIMARY), vis_right_hid_wrong, both_right, both_wrong
  * Visibility controls: partial (PRIMARY), both_visible, neither_visible
  * Reversal check: A visible / B hidden vs B visible / A hidden
  * Separately labeled natural-error arm (pure own-history, zero memory swap)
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
from afterimage.environment import Action, DEFAULT_SHAPE
from afterimage.provenance import ProvenanceAgent
from afterimage.training import checkpoint
from scripts.dark_navigation_assay import _center_rgb_features, _fit_real_pixel_wall_classifier
from scripts.round2_benchmark import resolve_ckpt_r2

DEV29_BASE = 1_997_000
DEV30_BASE = 1_998_000
SEEDS = (1729, 1730, 1731, 1732, 1733)


def validate_task_and_controls(specs: list[su.TwoFactSpec], shape=DEFAULT_SHAPE) -> dict:
    """Validate pixel isolation, image decodability, prior observability, counterfactual route, and controls."""
    probe_seeds = list(range(c.SPLITS["probe_train"], c.SPLITS["probe_train"] + 150))
    pixel_clf = _fit_real_pixel_wall_classifier(probe_seeds, shape)

    n = len(specs)
    iso_ok = 0
    vis_dec_ok = 0
    hid_prior_dec_ok = 0
    cf_vis_ok = 0
    cf_hid_ok = 0

    ctrl = {k: {"vis_ok": [], "hid_ok": [], "joint_belief": [], "route_complete": [], "coll": []}
            for k in ("obs_only", "mem_only", "oracle")}

    for sp in specs:
        inv = su.verify_quad_invariants(sp, shape=shape)
        iso_ok += int(inv["pixel_isolated"] and inv["truth_ok"])

        tw = su.target_world_at_vis(sp, shape=shape)
        p_vis_img = float(pixel_clf(_center_rgb_features(tw.observe().astype(np.float64) / 255.0)))
        vis_img_pred = int(p_vis_img >= 0.5)
        vis_dec_ok += int(vis_img_pred == sp.f_vis)

        # Earlier pre-gap frame at theta_hid carries hidden fact
        w_hid_start = su.make_two_fact_world(
            sp.seed, sp.dir_a, sp.dir_b, sp.f_a, sp.f_b, heading_dir=sp.hid_dir, shape=shape
        )
        p_hid_img = float(pixel_clf(_center_rgb_features(w_hid_start.observe().astype(np.float64) / 255.0)))
        hid_prior_dec_ok += int(int(p_hid_img >= 0.5) == sp.f_hid)

        # Counterfactual route verification
        sp_fv = su.TwoFactSpec(
            seed=sp.seed, dir_a=sp.dir_a, turn_sign=sp.turn_sign, dir_b=sp.dir_b, vis_which=sp.vis_which,
            f_a=(1 - sp.f_a) if sp.vis_which == "A" else sp.f_a,
            f_b=(1 - sp.f_b) if sp.vis_which == "B" else sp.f_b,
        )
        r_fv = su.execute_two_decision_route(
            su.target_world_at_vis(sp_fv, shape=shape), sp_fv,
            enter_vis=(sp.f_vis == 0), enter_hid=(sp.f_hid == 0),
        )
        cf_vis_ok += int((not r_fv["vis_ok"]) and r_fv["hid_ok"])

        sp_fh = su.TwoFactSpec(
            seed=sp.seed, dir_a=sp.dir_a, turn_sign=sp.turn_sign, dir_b=sp.dir_b, vis_which=sp.vis_which,
            f_a=(1 - sp.f_a) if sp.vis_which == "B" else sp.f_a,
            f_b=(1 - sp.f_b) if sp.vis_which == "A" else sp.f_b,
        )
        r_fh = su.execute_two_decision_route(
            su.target_world_at_vis(sp_fh, shape=shape), sp_fh,
            enter_vis=(sp.f_vis == 0), enter_hid=(sp.f_hid == 0),
        )
        cf_hid_ok += int(r_fh["vis_ok"] and (not r_fh["hid_ok"]))

        # Evaluate 3 baseline controls on primary condition: vis_wrong_hid_right + partial visibility
        f_vis_mem, f_hid_mem = su.memory_facts_for_arm(sp, "vis_wrong_hid_right")
        policies = {
            "obs_only": (vis_img_pred, 0),            # predicts hidden as open (50% base rate)
            "mem_only": (f_vis_mem, f_hid_mem),       # ignores glimpse, uses prior memory
            "oracle": (vis_img_pred, f_hid_mem),      # combines recontact image + prior hidden memory
        }
        for pname, (pv, ph) in policies.items():
            v_ok = int(pv == sp.f_vis)
            h_ok = int(ph == sp.f_hid)
            rt = su.execute_two_decision_route(tw, sp, enter_vis=(pv == 0), enter_hid=(ph == 0))
            ctrl[pname]["vis_ok"].append(v_ok)
            ctrl[pname]["hid_ok"].append(h_ok)
            ctrl[pname]["joint_belief"].append(int(v_ok and h_ok))
            ctrl[pname]["route_complete"].append(int(rt["route_complete"]))
            ctrl[pname]["coll"].append(int(rt["collision_any"]))

    return {
        "n_episodes": n,
        "pixel_isolated_rate": iso_ok / n,
        "vis_image_decodable_rate": vis_dec_ok / n,
        "hid_prior_image_decodable_rate": hid_prior_dec_ok / n,
        "counterfactual_vis_sensitivity_rate": cf_vis_ok / n,
        "counterfactual_hid_sensitivity_rate": cf_hid_ok / n,
        "controls_vis_wrong_hid_right": {
            pname: {k: round(float(np.mean(v)) * 100.0, 2) for k, v in metrics.items()}
            for pname, metrics in ctrl.items()
        },
    }


def _summarize_rows(rows: list[dict], *, expect_hid_prior_correct: bool) -> dict:
    if not rows:
        return {"n": 0}
    vis_acc = float(np.mean([r["vis_correct"] for r in rows]))
    hid_acc = float(np.mean([r["hid_correct"] for r in rows]))
    joint_b = float(np.mean([r["joint_belief"] for r in rows]))
    route_c = float(np.mean([r["route_complete"] for r in rows]))
    coll = float(np.mean([r["collision_any"] for r in rows]))
    vis_brier = float(np.mean([(r["p_vis_dark"] - r["f_vis"]) ** 2 for r in rows]))
    hid_brier = float(np.mean([(r["p_hid_dark"] - r["f_hid"]) ** 2 for r in rows]))
    out = {
        "n": len(rows),
        "vis_correct_pct": round(vis_acc * 100.0, 2),
        "hid_correct_pct": round(hid_acc * 100.0, 2),
        "joint_belief_pct": round(joint_b * 100.0, 2),
        "route_complete_pct": round(route_c * 100.0, 2),
        "collision_pct": round(coll * 100.0, 2),
        "vis_brier": round(vis_brier, 4),
        "hid_brier": round(hid_brier, 4),
    }
    if expect_hid_prior_correct:
        out["hid_overwrite_pct"] = round((1.0 - hid_acc) * 100.0, 2)
    return out


def eval_model_selective(
    ckpt_path: Path,
    specs: list[su.TwoFactSpec],
    *,
    policy: str = "standard",
    blind: int = su.DEFAULT_BLIND,
    corrupt_fn=None,
) -> dict:
    """Evaluate one checkpoint on the full selective-update assay (controlled + natural arms)."""
    torch.set_num_threads(1)
    model, snap = checkpoint(ckpt_path, "cpu")
    shape = tuple(snap["config"]["model"]["shape"])
    h_dim = model.hidden
    probe_seeds = list(range(c.SPLITS["probe_train"], c.SPLITS["probe_train"] + 150))
    _, latent_probe, _ = dr.fit_dark_readouts(model, probe_seeds, blind=12, shape=shape)
    read_wall = lambda ag: float(latent_probe(ag.features()[h_dim:]))

    # Controlled conditions to run: (arm, visibility)
    conditions = [
        ("vis_wrong_hid_right", "partial"),       # PRIMARY: correct visible, retain hidden
        ("vis_right_hid_wrong", "partial"),       # Control: hidden wrong, visible right
        ("both_right", "partial"),                # Own-memory control: retain both
        ("both_wrong", "partial"),                # Both wrong: correct visible, hidden still wrong
        ("vis_wrong_hid_right", "both_visible"),  # Both-visible positive control
        ("vis_wrong_hid_right", "neither_visible"),  # Neither-visible negative control (blank fog)
        ("both_right", "neither_visible"),        # Pre-gap baseline memory test (no glimpse)
    ]

    by_cond: dict[str, list[dict]] = {f"{a}__{v}": [] for a, v in conditions}
    for idx, sp in enumerate(specs):
        tw = su.target_world_at_vis(sp, shape=shape)
        # Cache prefixes per (f_vis_mem, f_hid_mem)
        prefix_cache = {}
        for arm, vis in conditions:
            fvm, fhm = su.memory_facts_for_arm(sp, arm)
            if (fvm, fhm) not in prefix_cache:
                ag_pre, _, step0 = su.run_two_fact_prefix(
                    model, sp, f_vis_mem=fvm, f_hid_mem=fhm, blind=blind, shape=shape
                )
                # Also score pre-recontact beliefs (vis and dark-turn hid) before any glimpse
                p_vis_pre = read_wall(ag_pre)
                ag_pre_h = copy.deepcopy(ag_pre)
                for _ in range(su.TURN_STEPS_90):
                    ag_pre_h.imagine(sp.turn_vis_to_hid)
                p_hid_pre = read_wall(ag_pre_h)
                prefix_cache[(fvm, fhm)] = (ag_pre, step0, p_vis_pre, p_hid_pre)

            ag_pre, step0, p_vis_pre, p_hid_pre = prefix_cache[(fvm, fhm)]
            pa = ProvenanceAgent.from_blind_prefix(ag_pre, policy=policy, observe_steps=7)
            pa.agent.persistence = 0.0
            su.apply_glimpse(pa, tw, sp, step0, visibility=vis, corrupt_fn=corrupt_fn)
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
                "vis_ok_route": int(res["route"]["vis_ok"]),
                "hid_ok_route": int(res["route"]["hid_ok"]),
            })

    # Reversal check on primary arm: A visible vs B visible
    prim_rows = by_cond["vis_wrong_hid_right__partial"]
    rev_a = [r for r in prim_rows if r["vis_which"] == "A"]
    rev_b = [r for r in prim_rows if r["vis_which"] == "B"]

    # Separately labeled natural-error arm (pure own-history, zero swaps, B=6 blind WAITs)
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
        pa = ProvenanceAgent.from_blind_prefix(ag_pre, policy=policy, observe_steps=7)
        pa.agent.persistence = 0.0
        su.apply_glimpse(pa, tw, sp, step0, visibility="partial", corrupt_fn=corrupt_fn)
        res = su.query_dark_beliefs_and_execute(pa, tw, sp, read_wall_fn=read_wall)
        nat_rows.append({
            "idx": idx,
            "seed": sp.seed,
            "f_vis": sp.f_vis,
            "f_hid": sp.f_hid,
            "nat_vis_wrong": nat_vis_wrong,
            "nat_hid_right": nat_hid_right,
            "nat_target_case": int(nat_vis_wrong == 1 and nat_hid_right == 1),
            "p_vis_pre": round(p_vis_pre, 5),
            "p_hid_pre": round(p_hid_pre, 5),
            "p_vis_dark": round(res["p_vis_dark"], 5),
            "p_hid_dark": round(res["p_hid_dark"], 5),
            "vis_correct": res["vis_correct"],
            "hid_correct": res["hid_correct"],
            "joint_belief": res["joint_belief"],
            "route_complete": int(res["route"]["route_complete"]),
            "collision_any": int(res["route"]["collision_any"]),
        })

    nat_target = [r for r in nat_rows if r["nat_target_case"] == 1]

    summaries = {
        k: _summarize_rows(rows, expect_hid_prior_correct=("hid_right" in k or "both_right" in k))
        for k, rows in by_cond.items()
    }
    summaries["primary_reversal_A_visible"] = _summarize_rows(rev_a, expect_hid_prior_correct=True)
    summaries["primary_reversal_B_visible"] = _summarize_rows(rev_b, expect_hid_prior_correct=True)
    summaries["natural_own_all"] = _summarize_rows(nat_rows, expect_hid_prior_correct=False)
    summaries["natural_own_vis_wrong_hid_right"] = _summarize_rows(nat_target, expect_hid_prior_correct=True)

    return {
        "checkpoint": str(ckpt_path).replace("\\", "/"),
        "checkpoint_sha256": sha256(ckpt_path.read_bytes()).hexdigest(),
        "policy": policy,
        "blind": blind,
        "summaries": summaries,
        "rows": by_cond,
        "natural_rows": nat_rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-seed", type=int, default=DEV29_BASE)
    ap.add_argument("--n-episodes", type=int, default=64)
    ap.add_argument("--families", nargs="+", default=[
        "transformer-epistemic-v2",
        "transformer-l0gate",
        "transformer-tagged-redark",
        "transformer-blind",
    ])
    ap.add_argument("--seeds", nargs="+", type=int, default=[1729])
    ap.add_argument("--out", type=Path, default=Path("runs/selective-pilot-dev29"))
    args = ap.parse_args()

    specs = su.build_counterbalanced_specs(args.base_seed, args.n_episodes)
    args.out.mkdir(parents=True, exist_ok=True)
    val = validate_task_and_controls(specs)
    (args.out / "task_validation.json").write_text(json.dumps(val, indent=2) + "\n", encoding="utf-8")

    print(f"=== Task Validation (base={args.base_seed}, n={args.n_episodes}) ===", flush=True)
    print(
        f"  pixel_isolated={val['pixel_isolated_rate']*100:.1f}% | vis_dec={val['vis_image_decodable_rate']*100:.1f}% "
        f"| hid_prior_dec={val['hid_prior_image_decodable_rate']*100:.1f}% "
        f"| cf_vis={val['counterfactual_vis_sensitivity_rate']*100:.1f}% | cf_hid={val['counterfactual_hid_sensitivity_rate']*100:.1f}%",
        flush=True,
    )
    print("=== Non-Learned Controls (vis_wrong_hid_right, partial) ===", flush=True)
    for cname, cm in val["controls_vis_wrong_hid_right"].items():
        print(
            f"  {cname:10s} | vis={cm['vis_ok']:5.1f}%  hid={cm['hid_ok']:5.1f}%  "
            f"joint={cm['joint_belief']:5.1f}%  route={cm['route_complete']:5.1f}%  coll={cm['coll']:4.1f}%",
            flush=True,
        )

    print("\n=== Frozen Models on Selective-Update Assay ===", flush=True)
    for fam in args.families:
        for s in args.seeds:
            ckpt = resolve_ckpt_r2(fam, s)
            res = eval_model_selective(ckpt, specs)
            (args.out / f"{fam}_s{s}.json").write_text(json.dumps(res), encoding="utf-8")
            sm = res["summaries"]
            p = sm["vis_wrong_hid_right__partial"]
            br = sm["both_right__partial"]
            br_n = sm["both_right__neither_visible"]
            bv = sm["vis_wrong_hid_right__both_visible"]
            nv = sm["vis_wrong_hid_right__neither_visible"]
            print(
                f"  {fam:25s} s{s} | PRIMARY(vw_hr,part): vis={p['vis_correct_pct']:5.1f}% hid={p['hid_correct_pct']:5.1f}% "
                f"JOINT={p['joint_belief_pct']:5.1f}% route={p['route_complete_pct']:5.1f}% ovw={p['hid_overwrite_pct']:4.1f}% "
                f"| both_vis JOINT={bv['joint_belief_pct']:5.1f}% | neither(br) hid={br_n['hid_correct_pct']:5.1f}% vis={br_n['vis_correct_pct']:5.1f}%",
                flush=True,
            )


if __name__ == "__main__":
    main()
