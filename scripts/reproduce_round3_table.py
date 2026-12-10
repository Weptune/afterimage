"""Zero-PyTorch, weight-free Round 3 table generator & world-clustered paired CI reproducer.

Reads ONLY raw per-episode JSON archives in ``runs/round3-eval-dev30/`` (does NOT import torch
or load any checkpoint weights) and outputs ``docs/evidence/round3-selective-update/summary.json``
accounting for shared worlds appearing across all 5 seeds via world-clustered paired bootstrap CIs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

SEEDS = (1729, 1730, 1731, 1732, 1733)
ALL_MODELS = (
    "r3-selective",
    "r3-sel-no-motor",
    "r3-sel-no-content",
    "r3-enc-conf",
    "r3-v2-seq16",
    "v2-recal",
    "frozen-v2",
)


def boot_ci(arr: np.ndarray, *, boots: int = 2000, seed: int = 101) -> dict:
    rng = np.random.default_rng(seed)
    n = len(arr)
    idx = rng.integers(0, n, size=(boots, n))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"mean": round(float(arr.mean()), 5), "ci95": [round(float(lo), 5), round(float(hi), 5)]}


def _index_by_id(rows: list[dict], key: str, label: str) -> dict[int, dict]:
    indexed: dict[int, dict] = {}
    for r in rows:
        wid = int(r[key])
        if wid in indexed:
            raise ValueError(f"Duplicate {key}={wid} in {label}")
        indexed[wid] = r
    return indexed


def _hid_pre_correct(r: dict) -> int:
    return int((float(r["p_hid_pre"]) >= 0.5) == bool(r["f_hid"]))


def _actual_hid_overwrite(r: dict) -> int:
    return int(_hid_pre_correct(r) == 1 and int(r["hid_correct"]) == 0)


def _summarize_model(seed_payloads: dict[int, dict]) -> dict:
    seeds = sorted(seed_payloads)
    p0 = seed_payloads[seeds[0]]

    # 1. Selective-update dev30 (128 counterbalanced episodes x 5 seeds)
    sel_out = {}
    conds = list(p0["selective_dev30"].keys())
    for ck in conds:
        per_seed = {}
        indexed_by_seed: dict[int, dict[int, dict]] = {}
        for s in seeds:
            rows = seed_payloads[s]["selective_dev30"][ck]
            indexed_by_seed[s] = _index_by_id(rows, "seed", f"seed={s} cond={ck}")
            pre_ok = [_hid_pre_correct(r) for r in rows]
            act_ovw = [_actual_hid_overwrite(r) for r in rows]
            n_pre_ok = int(sum(pre_ok))
            per_seed[str(s)] = {
                "n": len(rows),
                "vis_pct": round(100.0 * float(np.mean([r["vis_correct"] for r in rows])), 2),
                "hid_pct": round(100.0 * float(np.mean([r["hid_correct"] for r in rows])), 2),
                "joint_pct": round(100.0 * float(np.mean([r["joint_belief"] for r in rows])), 2),
                "route_pct": round(100.0 * float(np.mean([r["route_complete"] for r in rows])), 2),
                "coll_pct": round(100.0 * float(np.mean([r["collision_any"] for r in rows])), 2),
                "final_hid_err_pct": round(100.0 * (1.0 - float(np.mean([r["hid_correct"] for r in rows]))), 2),
                "hid_pre_correct_pct": round(100.0 * float(np.mean(pre_ok)), 2),
                "n_hid_pre_correct": n_pre_ok,
                "actual_overwrite_uncond_pct": round(100.0 * float(np.mean(act_ovw)), 2),
                "actual_overwrite_cond_pct": round(100.0 * float(sum(act_ovw)) / n_pre_ok, 2) if n_pre_ok else None,
            }
        # Verify identical world IDs across all seeds
        wids = sorted(indexed_by_seed[seeds[0]].keys())
        for s in seeds[1:]:
            if sorted(indexed_by_seed[s].keys()) != wids:
                raise ValueError(f"Mismatched dev30 world IDs across seeds for {ck}")
        # World-clustered bootstrap CI over the shared worlds (averaging across the 5 seeds per world)
        joint_by_w = np.array([
            np.mean([indexed_by_seed[s][w]["joint_belief"] for s in seeds])
            for w in wids
        ], dtype=np.float64)
        route_by_w = np.array([
            np.mean([indexed_by_seed[s][w]["route_complete"] for s in seeds])
            for w in wids
        ], dtype=np.float64)
        cond_vals = [v["actual_overwrite_cond_pct"] for v in per_seed.values() if v["actual_overwrite_cond_pct"] is not None]
        sel_out[ck] = {
            "vis_pct": round(float(np.mean([v["vis_pct"] for v in per_seed.values()])), 2),
            "hid_pct": round(float(np.mean([v["hid_pct"] for v in per_seed.values()])), 2),
            "joint_pct": round(float(np.mean([v["joint_pct"] for v in per_seed.values()])), 2),
            "joint_world_ci95_pct": [round(x * 100.0, 2) for x in boot_ci(joint_by_w, seed=201)["ci95"]],
            "route_pct": round(float(np.mean([v["route_pct"] for v in per_seed.values()])), 2),
            "route_world_ci95_pct": [round(x * 100.0, 2) for x in boot_ci(route_by_w, seed=202)["ci95"]],
            "coll_pct": round(float(np.mean([v["coll_pct"] for v in per_seed.values()])), 2),
            "final_hid_err_pct": round(float(np.mean([v["final_hid_err_pct"] for v in per_seed.values()])), 2),
            "hid_pre_correct_pct": round(float(np.mean([v["hid_pre_correct_pct"] for v in per_seed.values()])), 2),
            "actual_overwrite_uncond_pct": round(float(np.mean([v["actual_overwrite_uncond_pct"] for v in per_seed.values()])), 2),
            "actual_overwrite_cond_pct": round(float(np.mean(cond_vals)), 2) if cond_vals else None,
            "per_seed": per_seed,
        }

    # Reversal check on primary (A visible vs B visible)
    for vw in ("A", "B"):
        ps_j, ps_v, ps_h = [], [], []
        for s in seeds:
            rows = [r for r in seed_payloads[s]["selective_dev30"]["vis_wrong_hid_right__partial"] if r["vis_which"] == vw]
            ps_v.append(100.0 * float(np.mean([r["vis_correct"] for r in rows])))
            ps_h.append(100.0 * float(np.mean([r["hid_correct"] for r in rows])))
            ps_j.append(100.0 * float(np.mean([r["joint_belief"] for r in rows])))
        sel_out[f"primary_reversal_{vw}_visible"] = {
            "vis_pct": round(float(np.mean(ps_v)), 2),
            "hid_pct": round(float(np.mean(ps_h)), 2),
            "joint_pct": round(float(np.mean(ps_j)), 2),
            "per_seed_joint": [round(x, 1) for x in ps_j],
        }

    # Natural-error arm (separately labeled)
    nat_cases_tot = sum(sum(r["nat_target_case"] for r in seed_payloads[s]["selective_dev30_natural"]) for s in seeds)
    nat_target_all = [r for s in seeds for r in seed_payloads[s]["selective_dev30_natural"] if r["nat_target_case"] == 1]
    sel_out["natural_own_vis_wrong_hid_right"] = {
        "n_total_across_5_seeds": nat_cases_tot,
        "vis_pct": round(100.0 * float(np.mean([r["vis_correct"] for r in nat_target_all])), 2) if nat_target_all else None,
        "hid_pct": round(100.0 * float(np.mean([r["hid_correct"] for r in nat_target_all])), 2) if nat_target_all else None,
        "joint_pct": round(100.0 * float(np.mean([r["joint_belief"] for r in nat_target_all])), 2) if nat_target_all else None,
    }

    # 2. dev28 Natural Recurrence (400 worlds x 5 seeds)
    rec_u, rec_c, rec_fail, rec_nav = [], [], 0, []
    for s in seeds:
        rr = seed_payloads[s]["generalization_dev28"]["rec_rows"]
        nc = sum(r["corrected"] for r in rr)
        nr = sum(r["recurred_h8"] for r in rr)
        rec_u.append(100.0 * nr / len(rr))
        rec_c.append(100.0 * nr / nc if nc else 0.0)
        rec_fail += sum(r["rec_and_fail"] for r in rr)
        rec_nav.append(100.0 * float(np.mean([r["nav_success"] for r in rr])))
    gen_rec = {
        "uncond_pct": round(float(np.mean(rec_u)), 2),
        "cond_pct": round(float(np.mean(rec_c)), 1),
        "rec_and_fail_total": int(rec_fail),
        "own_nav_pct": round(float(np.mean(rec_nav)), 2),
        "per_seed_uncond": [round(x, 2) for x in rec_u],
    }

    # 3. dev28 Executed Navigation (200 pairs x 5 seeds) + BOTH directions of discordant flips
    nav_per_seed = {}
    tot_10 = tot_01 = 0
    for s in seeds:
        nr = seed_payloads[s]["generalization_dev28"]["nav_rows"]
        c10 = sum(1 for r in nr if r["own_net"] == 1 and r["donor_net"] == 0)
        c01 = sum(1 for r in nr if r["own_net"] == 0 and r["donor_net"] == 1)
        tot_10 += c10
        tot_01 += c01
        opp = [r for r in nr if r["opp_dream"] == 1]
        same = [r for r in nr if r["opp_dream"] == 0]
        nav_per_seed[str(s)] = {
            "all_own": round(100.0 * float(np.mean([r["own_net"] for r in nr])), 2),
            "all_don": round(100.0 * float(np.mean([r["donor_net"] for r in nr])), 2),
            "opp_own": round(100.0 * float(np.mean([r["own_net"] for r in opp])), 2),
            "opp_don": round(100.0 * float(np.mean([r["donor_net"] for r in opp])), 2),
            "same_own": round(100.0 * float(np.mean([r["own_net"] for r in same])), 2),
            "same_don": round(100.0 * float(np.mean([r["donor_net"] for r in same])), 2),
            "own1_don0": c10,
            "own0_don1": c01,
        }
    gen_nav = {
        "all_own": round(float(np.mean([v["all_own"] for v in nav_per_seed.values()])), 2),
        "all_don": round(float(np.mean([v["all_don"] for v in nav_per_seed.values()])), 2),
        "all_delta_pp": round(float(np.mean([v["all_don"] - v["all_own"] for v in nav_per_seed.values()])), 2),
        "opp_own": round(float(np.mean([v["opp_own"] for v in nav_per_seed.values()])), 2),
        "opp_don": round(float(np.mean([v["opp_don"] for v in nav_per_seed.values()])), 2),
        "opp_delta_pp": round(float(np.mean([v["opp_don"] - v["opp_own"] for v in nav_per_seed.values()])), 2),
        "same_own": round(float(np.mean([v["same_own"] for v in nav_per_seed.values()])), 2),
        "same_don": round(float(np.mean([v["same_don"] for v in nav_per_seed.values()])), 2),
        "same_delta_pp": round(float(np.mean([v["same_don"] - v["same_own"] for v in nav_per_seed.values()])), 2),
        "total_own1_don0": tot_10,
        "total_own0_don1": tot_01,
        "per_seed": nav_per_seed,
    }

    # 4. dev28 Degradations + Held-out Occluder
    deg_out = {}
    for dk in p0["generalization_dev28"]["deg_rows"].keys():
        ob, odb, rets, confs = [], [], [], []
        ps_odb = {}
        for s in seeds:
            rows = seed_payloads[s]["generalization_dev28"]["deg_rows"][dk]
            ob.append(float(np.mean([r["own_b"] for r in rows])))
            opp = [r["don_b"] for r in rows if r["opp_dream"] == 1]
            odb_s = float(np.mean(opp)) if opp else float("nan")
            odb.append(odb_s)
            ps_odb[str(s)] = round(odb_s, 4)
            pre = [r["own_acc"] for r in rows if r["own_pre_correct"] == 1]
            rets.append(100.0 * float(np.mean(pre)) if pre else float("nan"))
            cs = [r["conf"] for r in rows if r["conf"] is not None]
            if cs:
                confs.append(float(np.mean(cs)))
        deg_out[dk] = {
            "own_brier": round(float(np.mean(ob)), 4),
            "opp_don_brier": round(float(np.mean(odb)), 4),
            "ret_pct": round(float(np.mean(rets)), 1),
            "mean_conf": round(float(np.mean(confs)), 3) if confs else None,
            "per_seed_opp_don_brier": ps_odb,
        }

    # Selective weight summary across 5 seeds
    sw_list = [seed_payloads[s]["selective_weights"] for s in seeds if seed_payloads[s].get("selective_weights")]
    sw_agg = None
    if sw_list:
        sw_agg = {k: round(float(np.mean([x[k] for x in sw_list])), 4) for k in sw_list[0]}

    return {
        "parameters": p0["parameters"],
        "attr_overrides": p0["attr_overrides"],
        "checkpoint_sha256": {str(s): seed_payloads[s]["checkpoint_sha256"] for s in seeds},
        "selective_weights": sw_agg,
        "selective_dev30": sel_out,
        "dev28_recurrence": gen_rec,
        "dev28_navigation": gen_nav,
        "dev28_degradations": deg_out,
    }


def compute_round3_summary(run_dir: Path) -> dict:
    raw: dict[str, dict[int, dict]] = {}
    for m in ALL_MODELS:
        found = {}
        for s in SEEDS:
            p = run_dir / f"{m}_s{s}.json"
            if p.exists():
                found[s] = json.loads(p.read_text(encoding="utf-8"))
        if len(found) == len(SEEDS):
            raw[m] = found

    val = json.loads((run_dir / "dev30_task_validation.json").read_text(encoding="utf-8")) if (run_dir / "dev30_task_validation.json").exists() else {}
    summary = {"dev30_task_validation": val, "models": {}, "paired_world_clustered": {}}
    for m, sp in raw.items():
        summary["models"][m] = _summarize_model(sp)

    # Paired world-clustered comparisons of r3-selective vs every other available model (matched strictly by world ID)
    if "r3-selective" in raw:
        for ref in raw:
            if ref == "r3-selective":
                continue
            cand_idx = {
                s: _index_by_id(raw["r3-selective"][s]["selective_dev30"]["vis_wrong_hid_right__partial"], "seed", f"r3-selective s{s}")
                for s in SEEDS
            }
            ref_idx = {
                s: _index_by_id(raw[ref][s]["selective_dev30"]["vis_wrong_hid_right__partial"], "seed", f"{ref} s{s}")
                for s in SEEDS
            }
            wids = sorted(cand_idx[SEEDS[0]].keys())
            for s in SEEDS:
                if sorted(cand_idx[s].keys()) != wids or sorted(ref_idx[s].keys()) != wids:
                    raise ValueError(f"Mismatched dev30 paired world IDs between r3-selective and {ref} at seed {s}")

            diffs_joint_w = np.array([
                np.mean([cand_idx[s][w]["joint_belief"] - ref_idx[s][w]["joint_belief"] for s in SEEDS])
                for w in wids
            ], dtype=np.float64)
            diffs_route_w = np.array([
                np.mean([cand_idx[s][w]["route_complete"] - ref_idx[s][w]["route_complete"] for s in SEEDS])
                for w in wids
            ], dtype=np.float64)
            diffs_final_hid_err_w = np.array([
                np.mean([(1 - cand_idx[s][w]["hid_correct"]) - (1 - ref_idx[s][w]["hid_correct"]) for s in SEEDS])
                for w in wids
            ], dtype=np.float64)
            diffs_act_ovw_w = np.array([
                np.mean([_actual_hid_overwrite(cand_idx[s][w]) - _actual_hid_overwrite(ref_idx[s][w]) for s in SEEDS])
                for w in wids
            ], dtype=np.float64)

            pos_ci_seeds = 0
            route_pos_ci_seeds = 0
            joint_pos_seeds = 0
            route_pos_seeds = 0
            per_seed_pp = {}
            per_seed_route_pp = {}
            for s in SEEDS:
                d_s = np.array([cand_idx[s][w]["joint_belief"] - ref_idx[s][w]["joint_belief"] for w in wids], dtype=np.float64)
                ci_s = boot_ci(d_s, seed=s + 301)
                per_seed_pp[str(s)] = round(ci_s["mean"] * 100.0, 2)
                if ci_s["mean"] > 0:
                    joint_pos_seeds += 1
                if ci_s["ci95"][0] > 0:
                    pos_ci_seeds += 1
                dr_s = np.array([cand_idx[s][w]["route_complete"] - ref_idx[s][w]["route_complete"] for w in wids], dtype=np.float64)
                cir_s = boot_ci(dr_s, seed=s + 351)
                per_seed_route_pp[str(s)] = round(cir_s["mean"] * 100.0, 2)
                if cir_s["mean"] > 0:
                    route_pos_seeds += 1
                if cir_s["ci95"][0] > 0:
                    route_pos_ci_seeds += 1

            # Also paired world-clustered diffs on dev28 noise_0.15 (opp_dream) & held-out occluder_center (own_b)
            c_occ = {s: _index_by_id(raw["r3-selective"][s]["generalization_dev28"]["deg_rows"]["occluder_center"], "pair_idx", f"cand occ s{s}") for s in SEEDS}
            r_occ = {s: _index_by_id(raw[ref][s]["generalization_dev28"]["deg_rows"]["occluder_center"], "pair_idx", f"ref occ s{s}") for s in SEEDS}
            pids = sorted(c_occ[SEEDS[0]].keys())
            for s in SEEDS:
                if sorted(c_occ[s].keys()) != pids or sorted(r_occ[s].keys()) != pids:
                    raise ValueError(f"Mismatched dev28 pair_idx between r3-selective and {ref} at seed {s}")
            diffs_occ_w = np.array([
                np.mean([c_occ[s][p]["own_b"] - r_occ[s][p]["own_b"] for s in SEEDS])
                for p in pids
            ], dtype=np.float64)

            c_n15 = {s: _index_by_id(raw["r3-selective"][s]["generalization_dev28"]["deg_rows"]["noise_0.15"], "pair_idx", f"cand n15 s{s}") for s in SEEDS}
            r_n15 = {s: _index_by_id(raw[ref][s]["generalization_dev28"]["deg_rows"]["noise_0.15"], "pair_idx", f"ref n15 s{s}") for s in SEEDS}
            diffs_n15_w = np.array([
                np.mean([c_n15[s][p]["don_b"] - r_n15[s][p]["don_b"] for s in SEEDS])
                for p in pids
            ], dtype=np.float64)

            wc_j = boot_ci(diffs_joint_w, seed=401)
            wc_r = boot_ci(diffs_route_w, seed=402)
            wc_fhe = boot_ci(diffs_final_hid_err_w, seed=403)
            wc_occ = boot_ci(diffs_occ_w, seed=404)
            wc_n15 = boot_ci(diffs_n15_w, seed=405)
            wc_ao = boot_ci(diffs_act_ovw_w, seed=406)
            summary["paired_world_clustered"][f"r3-selective_minus_{ref}"] = {
                "dev30_primary_joint_pp": round(wc_j["mean"] * 100.0, 2),
                "dev30_world_clustered_ci95_pp": [round(x * 100.0, 2) for x in wc_j["ci95"]],
                "per_seed_joint_pos_seeds": joint_pos_seeds,
                "per_seed_pos_ci_count": pos_ci_seeds,
                "per_seed_joint_pp": per_seed_pp,
                "dev30_primary_route_pp": round(wc_r["mean"] * 100.0, 2),
                "dev30_route_world_clustered_ci95_pp": [round(x * 100.0, 2) for x in wc_r["ci95"]],
                "per_seed_route_pos_seeds": route_pos_seeds,
                "per_seed_route_pos_ci_count": route_pos_ci_seeds,
                "per_seed_route_pp": per_seed_route_pp,
                "dev30_final_hid_err_delta_pp": round(wc_fhe["mean"] * 100.0, 2),
                "dev30_final_hid_err_ci95_pp": [round(x * 100.0, 2) for x in wc_fhe["ci95"]],
                "dev30_actual_overwrite_uncond_delta_pp": round(wc_ao["mean"] * 100.0, 2),
                "dev30_actual_overwrite_uncond_ci95_pp": [round(x * 100.0, 2) for x in wc_ao["ci95"]],
                "dev28_occluder_own_brier_delta": round(wc_occ["mean"], 4),
                "dev28_occluder_own_brier_ci95": [round(x, 4) for x in wc_occ["ci95"]],
                "dev28_noise15_all_don_brier_delta": round(wc_n15["mean"], 4),
                "dev28_noise15_all_don_brier_ci95": [round(x, 4) for x in wc_n15["ci95"]],
            }
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", type=Path, default=Path("runs/round3-eval-dev30"))
    ap.add_argument("--out", type=Path, default=Path("docs/evidence/round3-selective-update/summary.json"))
    args = ap.parse_args()
    summary = compute_round3_summary(args.run_dir)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Reproduced zero-PyTorch Round 3 summary ({len(summary['models'])} 5-seed models) -> {args.out}")
    for m, d in summary["models"].items():
        pr = d["selective_dev30"]["vis_wrong_hid_right__partial"]
        nv = d["dev28_navigation"]
        dg = d["dev28_degradations"]
        print(
            f"  {m:18s} | dev30 JOINT={pr['joint_pct']:5.1f}% (vis={pr['vis_pct']:5.1f}% hid={pr['hid_pct']:5.1f}% final_hid_err={pr['final_hid_err_pct']:4.1f}% act_ovw={pr['actual_overwrite_uncond_pct']:4.1f}%[{pr['actual_overwrite_cond_pct']:.1f}%]) "
            f"| dev28 rec={d['dev28_recurrence']['uncond_pct']:4.2f}% nav={nv['all_own']:.1f}->{nv['all_don']:.1f} ({nv['total_own1_don0']}/{nv['total_own0_don1']}) "
            f"| n15={dg['noise_0.15']['opp_don_brier']:.3f} fog0={dg['fog_0.00']['ret_pct']:.0f}% stat={dg['static_0.30']['ret_pct']:.0f}% occl={dg['occluder_center']['own_brier']:.3f}"
        )


if __name__ == "__main__":
    main()
