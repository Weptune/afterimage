"""Benchmark inference-time KV provenance policies on Causal Transformers (dev19_kv_mitigation).

Compares four policies on the same 100 fresh disjoint worlds (1_960_000..1_960_099):
  - standard: unmodified sliding KV context
  - provenance_mask: mask stale pre-recontact imagined keys in softmax attention
  - kv_flush: clear KV context right after condition() at real recontact
  - full_reset: zero memory and clear KV context right before condition() at real recontact

Measures BOTH adversarial dark re-emergence (wall vs no_wall and equal-norm orthogonal sham)
AND unedited base-episode utility (target AUC/Brier/RGB MSE and off-heading Brier).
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
from afterimage.environment import build_map, fingerprint
from afterimage.provenance import KV_POLICIES, ProvenanceAgent
from afterimage.training import checkpoint

SEEDS = (1729, 1730, 1731, 1732, 1733)
HORIZONS = (0, 1, 2, 4, 8, 12)
OFF_HORIZONS = (0, 1, 4, 12)
REGIMES = ("stationary", "moving")


def _brier(p: float, y: int) -> float:
    return (p - y) ** 2


def run_seed(ckpt_path: Path, out_dir: Path, *, dev_base: int = 1_960_000,
             n_worlds: int = 100, blind: int = 12, policies=KV_POLICIES) -> dict:
    torch.set_num_threads(1)
    out_dir.mkdir(parents=True, exist_ok=True)
    model, snap = checkpoint(ckpt_path, "cpu")
    if model.kind != "transformer":
        raise ValueError(f"Expected kind='transformer', got {model.kind!r}")
    shape = tuple(snap["config"]["model"]["shape"])
    h_dim = model.hidden

    probe_seeds = list(range(c.SPLITS["probe_train"], c.SPLITS["probe_train"] + 150))
    calib_seeds = list(range(c.SPLITS["calib"], c.SPLITS["calib"] + 100))
    eval_seeds = list(range(dev_base, dev_base + n_worlds))

    fp_probe = {fingerprint(build_map(s)[0]) for s in probe_seeds}
    fp_calib = {fingerprint(build_map(s)[0]) for s in calib_seeds}
    fp_eval = {fingerprint(build_map(s)[0]) for s in eval_seeds}
    assert len(fp_eval) == n_worlds
    assert not ((fp_probe & fp_calib) or (fp_probe & fp_eval) or (fp_calib & fp_eval))

    common_probe, latent_probe, _ = dr.fit_dark_readouts(model, probe_seeds, blind=blind, shape=shape)
    direction = mh.fit_wall_direction(model, calib_seeds, blind=blind, shape=shape)

    rows_by_policy: dict[str, list[dict]] = {p: [] for p in policies}
    horizon_set = set(HORIZONS)
    off_set = set(OFF_HORIZONS)
    max_h = max(HORIZONS)

    for s in eval_seeds:
        base_agent, ev0, _, _, step0 = mh._run_prefix(model, s, s, blind=blind, shape=shape)
        truth_0 = int(ev0.wall_ahead())
        recontact_obs = c.Observation(ev0.world.observe(), step0 + 1)
        arm_states, _ = mh.build_arm_states(base_agent.state, direction, world_seed=s, edit_scale=1.0)

        for pol in policies:
            recontact_agents = {}
            for arm in mh.ARMS:
                pa = ProvenanceAgent.from_blind_prefix(base_agent, policy=pol)
                pa.agent.persistence = 0.0
                pa.state = arm_states[arm]
                pa.see(recontact_obs)
                recontact_agents[arm] = pa

            for regime in REGIMES:
                post_acts = dr._post_actions(regime, s, max_h)
                agents = {arm: recontact_agents[arm].clone() for arm in mh.ARMS}
                w = copy.deepcopy(ev0.world)

                for h in range(0, max_h + 1):
                    if h > 0:
                        a = post_acts[h - 1]
                        w.advance(a)
                        for arm in mh.ARMS:
                            agents[arm].imagine(a)
                    if h not in horizon_set:
                        continue
                    truth_h = int(c.wall_ahead(w))
                    frame_h = w.observe()
                    truth_other = mh._off_heading_truths(w) if h in off_set else None
                    arm_out = {}
                    for arm in mh.ARMS:
                        ag = agents[arm]
                        feat = ag.features()
                        entry = {
                            "p_latent": float(latent_probe(feat[h_dim:])),
                            **ag.native_forecast_errors(frame_h),
                        }
                        if h in off_set and arm == "base":
                            entry["other_headings_latent"] = ag.off_heading_latent_reads(latent_probe)
                        arm_out[arm] = entry
                    rows_by_policy[pol].append({
                        "seed": int(s),
                        "policy": pol,
                        "regime": regime,
                        "horizon": int(h),
                        "truth_0": truth_0,
                        "truth_h": truth_h,
                        "truth_other_headings": truth_other,
                        "post": arm_out,
                    })

    # Write raw rows and summarize
    summary = {
        "checkpoint": str(ckpt_path),
        "checkpoint_sha256": sha256(ckpt_path.read_bytes()).hexdigest(),
        "source_tags": bool(model.source_tags),
        "dev_base": int(dev_base),
        "n_worlds": int(n_worlds),
        "blind_steps": int(blind),
        "policies": {},
        "paired_vs_standard": {},
    }

    for pol in policies:
        rows = rows_by_policy[pol]
        (out_dir / f"rows-{pol}.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
        by_rh: dict[tuple[str, int], list[dict]] = {}
        for r in rows:
            by_rh.setdefault((r["regime"], int(r["horizon"])), []).append(r)
        pol_sum = {}
        for regime in REGIMES:
            pol_sum[regime] = {}
            for h in HORIZONS:
                rh_rows = sorted(by_rh[(regime, h)], key=lambda x: x["seed"])
                sw = np.array([r["post"]["wall"]["p_latent"] - r["post"]["no_wall"]["p_latent"] for r in rh_rows])
                ss = np.array([r["post"]["sham_pos"]["p_latent"] - r["post"]["sham_neg"]["p_latent"] for r in rh_rows])
                base_p = np.array([r["post"]["base"]["p_latent"] for r in rh_rows])
                ys = np.array([r["truth_h"] for r in rh_rows])
                brier_ca, dec_ca, nat_ca = [], [], []
                for r in rh_rows:
                    y = r["truth_h"]
                    c_arm = "no_wall" if y == 1 else "wall"
                    a_arm = "wall" if y == 1 else "no_wall"
                    brier_ca.append(_brier(r["post"][c_arm]["p_latent"], y) - _brier(r["post"][a_arm]["p_latent"], y))
                    dec_ca.append(r["post"][c_arm]["decode_mse_center"] - r["post"][a_arm]["decode_mse_center"])
                    nat_ca.append(r["post"][c_arm]["native_mse_center"] - r["post"][a_arm]["native_mse_center"])
                block = {
                    "base_auc": c.auc(base_p, ys),
                    "base_brier": float(np.mean((base_p - ys) ** 2)),
                    "base_decode_mse_center": float(np.mean([r["post"]["base"]["decode_mse_center"] for r in rh_rows])),
                    "base_native_mse_center": float(np.mean([r["post"]["base"]["native_mse_center"] for r in rh_rows])),
                    "base_native_mse_full": float(np.mean([r["post"]["base"]["native_mse_full"] for r in rh_rows])),
                    "signed_shift_wall": mh._boot_ci(sw, boots=4000, seed=1729 + h),
                    "signed_shift_sham": mh._boot_ci(ss, boots=4000, seed=1829 + h),
                    "abs_wall_minus_sham": mh._boot_ci(np.abs(sw) - np.abs(ss), boots=4000, seed=1929 + h),
                    "brier_conflict_minus_agree": mh._boot_ci(np.array(brier_ca), boots=4000, seed=2029 + h),
                    "decode_mse_center_ca": mh._boot_ci(np.array(dec_ca), boots=4000, seed=2129 + h),
                    "native_mse_center_ca": mh._boot_ci(np.array(nat_ca), boots=4000, seed=2229 + h),
                }
                if h in off_set:
                    off_briers = [
                        float(np.mean([
                            _brier(r["post"]["base"]["other_headings_latent"][str(o)], r["truth_other_headings"][str(o)])
                            for o in mh.OTHER_HEADINGS
                        ]))
                        for r in rh_rows
                    ]
                    block["base_off_heading_brier"] = float(np.mean(off_briers))
                pol_sum[regime][str(h)] = block
        summary["policies"][pol] = pol_sum

    # Paired unedited base-episode utility diffs: policy - standard
    if "standard" in rows_by_policy:
        std_idx = {(r["regime"], r["horizon"], r["seed"]): r for r in rows_by_policy["standard"]}
        for pol in policies:
            if pol == "standard":
                continue
            pol_idx = {(r["regime"], r["horizon"], r["seed"]): r for r in rows_by_policy[pol]}
            diff_out = {}
            for regime in REGIMES:
                diff_out[regime] = {}
                for h in HORIZONS:
                    db, dd, dn, doff = [], [], [], []
                    for s in eval_seeds:
                        rs = std_idx[(regime, h, s)]
                        rp = pol_idx[(regime, h, s)]
                        y = rs["truth_h"]
                        db.append(_brier(rp["post"]["base"]["p_latent"], y) - _brier(rs["post"]["base"]["p_latent"], y))
                        dd.append(rp["post"]["base"]["decode_mse_center"] - rs["post"]["base"]["decode_mse_center"])
                        dn.append(rp["post"]["base"]["native_mse_center"] - rs["post"]["base"]["native_mse_center"])
                        if h in off_set:
                            bp_o = np.mean([_brier(rp["post"]["base"]["other_headings_latent"][str(o)], rp["truth_other_headings"][str(o)]) for o in mh.OTHER_HEADINGS])
                            bs_o = np.mean([_brier(rs["post"]["base"]["other_headings_latent"][str(o)], rs["truth_other_headings"][str(o)]) for o in mh.OTHER_HEADINGS])
                            doff.append(bp_o - bs_o)
                    entry = {
                        "base_brier_diff": mh._boot_ci(np.array(db), boots=4000, seed=3000 + h),
                        "base_decode_mse_center_diff": mh._boot_ci(np.array(dd), boots=4000, seed=3100 + h),
                        "base_native_mse_center_diff": mh._boot_ci(np.array(dn), boots=4000, seed=3200 + h),
                    }
                    if h in off_set:
                        entry["base_off_brier_diff"] = mh._boot_ci(np.array(doff), boots=4000, seed=3300 + h)
                    diff_out[regime][str(h)] = entry
            summary["paired_vs_standard"][pol] = diff_out

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def aggregate(out_runs: Path, out_summary: Path, *, family: str, seeds=SEEDS) -> dict:
    per_seed = {}
    for s in seeds:
        p = out_runs / f"s{s}" / "summary.json"
        per_seed[str(s)] = json.loads(p.read_text())

    agg = {"family": family, "seeds": list(seeds), "policies": {}, "paired_vs_standard": {}, "per_seed": per_seed}
    policies = list(per_seed[str(seeds[0])]["policies"].keys())

    for pol in policies:
        agg["policies"][pol] = {}
        for regime in REGIMES:
            agg["policies"][pol][regime] = {}
            for h in HORIZONS:
                hs = str(h)
                blocks = [per_seed[str(s)]["policies"][pol][regime][hs] for s in seeds]
                entry = {
                    "base_auc_mean": float(np.mean([b["base_auc"] for b in blocks])),
                    "base_brier_mean": float(np.mean([b["base_brier"] for b in blocks])),
                    "base_decode_mse_center_mean": float(np.mean([b["base_decode_mse_center"] for b in blocks])),
                    "base_native_mse_center_mean": float(np.mean([b["base_native_mse_center"] for b in blocks])),
                    "signed_shift_wall_mean": float(np.mean([b["signed_shift_wall"]["mean"] for b in blocks])),
                    "signed_shift_wall_pos_ci": sum(1 for b in blocks if b["signed_shift_wall"]["ci95"][0] > 0),
                    "signed_shift_sham_mean": float(np.mean([b["signed_shift_sham"]["mean"] for b in blocks])),
                    "abs_wall_minus_sham_mean": float(np.mean([b["abs_wall_minus_sham"]["mean"] for b in blocks])),
                    "abs_wall_minus_sham_pos_ci": sum(1 for b in blocks if b["abs_wall_minus_sham"]["ci95"][0] > 0),
                    "brier_ca_mean": float(np.mean([b["brier_conflict_minus_agree"]["mean"] for b in blocks])),
                    "brier_ca_pos_ci": sum(1 for b in blocks if b["brier_conflict_minus_agree"]["ci95"][0] > 0),
                    "decode_mse_center_ca_mean": float(np.mean([b["decode_mse_center_ca"]["mean"] for b in blocks])),
                    "decode_mse_center_ca_pos_ci": sum(1 for b in blocks if b["decode_mse_center_ca"]["ci95"][0] > 0),
                }
                if h in OFF_HORIZONS:
                    entry["base_off_brier_mean"] = float(np.mean([b["base_off_heading_brier"] for b in blocks]))
                agg["policies"][pol][regime][hs] = entry

    for pol in policies:
        if pol == "standard":
            continue
        agg["paired_vs_standard"][pol] = {}
        for regime in REGIMES:
            agg["paired_vs_standard"][pol][regime] = {}
            for h in HORIZONS:
                hs = str(h)
                blocks = [per_seed[str(s)]["paired_vs_standard"][pol][regime][hs] for s in seeds]
                entry = {
                    "base_brier_diff_mean": float(np.mean([b["base_brier_diff"]["mean"] for b in blocks])),
                    "base_brier_improved_ci": sum(1 for b in blocks if b["base_brier_diff"]["ci95"][1] < 0),
                    "base_decode_mse_diff_mean": float(np.mean([b["base_decode_mse_center_diff"]["mean"] for b in blocks])),
                    "base_decode_mse_improved_ci": sum(1 for b in blocks if b["base_decode_mse_center_diff"]["ci95"][1] < 0),
                }
                if h in OFF_HORIZONS:
                    entry["base_off_brier_diff_mean"] = float(np.mean([b["base_off_brier_diff"]["mean"] for b in blocks]))
                    entry["base_off_brier_improved_ci"] = sum(1 for b in blocks if b["base_off_brier_diff"]["ci95"][1] < 0)
                    entry["base_off_brier_worsened_ci"] = sum(1 for b in blocks if b["base_off_brier_diff"]["ci95"][0] > 0)
                agg["paired_vs_standard"][pol][regime][hs] = entry

    out_summary.parent.mkdir(parents=True, exist_ok=True)
    out_summary.write_text(json.dumps(agg, indent=2))
    print(f"=== KV Mitigation Summary: {family} (5 seeds, dev19 n=100) ===")
    for pol in policies:
        st4 = agg["policies"][pol]["stationary"]["4"]
        mv4 = agg["policies"][pol]["moving"]["4"]
        print(f"  {pol:16s} | stat h=4: shift={st4['signed_shift_wall_mean']:+.4f} ({st4['signed_shift_wall_pos_ci']}/5) "
              f"brierCA={st4['brier_ca_mean']:+.4f} ({st4['brier_ca_pos_ci']}/5) "
              f"baseAUC={st4['base_auc_mean']:.3f} baseBrier={st4['base_brier_mean']:.4f} "
              f"offBrier={st4['base_off_brier_mean']:.4f} "
              f"| mov h=4: shift={mv4['signed_shift_wall_mean']:+.4f} baseBrier={mv4['base_brier_mean']:.4f}")
    return agg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", required=True)
    parser.add_argument("--ckpt-template", required=True)
    parser.add_argument("--out-runs", type=Path, required=True)
    parser.add_argument("--out-summary", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--aggregate", action="store_true")
    parser.add_argument("--dev-base", type=int, default=1_960_000)
    parser.add_argument("--worlds", type=int, default=100)
    parser.add_argument("--blind", type=int, default=12)
    args = parser.parse_args()

    if args.seed is not None:
        ckpt = Path(args.ckpt_template.format(seed=args.seed))
        res = run_seed(ckpt, args.out_runs / f"s{args.seed}",
                       dev_base=args.dev_base, n_worlds=args.worlds, blind=args.blind)
        st4 = res["policies"]["standard"]["stationary"]["4"]
        pm4 = res["policies"]["provenance_mask"]["stationary"]["4"]
        fl4 = res["policies"]["kv_flush"]["stationary"]["4"]
        fr4 = res["policies"]["full_reset"]["stationary"]["4"]
        print(f"[{args.family} s{args.seed}] stat h=4 shift: std={st4['signed_shift_wall']['mean']:+.4f} "
              f"pmask={pm4['signed_shift_wall']['mean']:+.4f} flush={fl4['signed_shift_wall']['mean']:+.4f} "
              f"reset={fr4['signed_shift_wall']['mean']:+.4f} | baseBrier: std={st4['base_brier']:.4f} "
              f"pmask={pm4['base_brier']:.4f} flush={fl4['base_brier']:.4f} reset={fr4['base_brier']:.4f}")
    if args.aggregate:
        if args.out_summary is None:
            raise SystemExit("--aggregate requires --out-summary")
        aggregate(args.out_runs, args.out_summary, family=args.family)


if __name__ == "__main__":
    main()
