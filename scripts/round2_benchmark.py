"""Comprehensive Round 2 Benchmark on fresh disjoint split dev28 (1996000..1996399).

Evaluates ``transformer-epistemic-v2`` head-to-head against ``transformer-l0gate``,
``transformer-tagged-redark``, and ``transformer-blind`` (5 seeds each) across five tests:
  1. Natural own-history error recurrence (400 single worlds/seed = 2,000 trials, zero swaps)
  2. Executed closed-loop navigation (200 disjoint pairs/seed, T_exec=20; ALL, OPP, and SAME)
  3. Multi-frame recontact (R in {1, 4, 8}) and two-cycle (C1, C2_persist, C2_fresh; 100 pairs/seed)
  4. Foggy return (SNR in {0.0, 0.10, 0.25, 0.50, 1.00}; BOTH own-memory retention & donor correction)
  5. Additive Gaussian noise & pure TV static (sigma in {0.05, 0.15, 0.30}, static 0.30; 100 pairs/seed)

Saves raw per-seed JSON records in ``runs/round2-eval-dev28/`` and aggregates 5-seed summaries
with paired bootstrap 95% CIs into ``docs/evidence/round2-epistemic-v2/summary.json``.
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
from afterimage.environment import Action, build_map, fingerprint
from afterimage.provenance import ProvenanceAgent
from afterimage.training import checkpoint
from scripts.audit_native_l0gate import fog_frame
from scripts.executed_navigation_assay import T_EXEC, run_closed_loop_episode, run_degenerate_controls
from scripts.freeze_final import COHORTS, DEV_RANGES, N as FINAL_N, fps

DEV28_BASE = 1_996_000
DEV28_N_SINGLE = 400
DEV28_N_PAIRS = 200
DEV28_N_AUDIT = 100
BLIND = 12
SEEDS = (1729, 1730, 1731, 1732, 1733)
FAMILIES = (
    "transformer-epistemic-v2",
    "transformer-l0gate",
    "transformer-tagged-redark",
    "transformer-blind",
)
R_LIST = (1, 4, 8)
SNR_LIST = (0.0, 0.10, 0.25, 0.50, 1.00)
NOISE_CASES = (
    ("noise_0.05", 0.05, False),
    ("noise_0.15", 0.15, False),
    ("noise_0.30", 0.30, False),
    ("static_0.30", 0.30, True),
)


def resolve_ckpt_r2(family: str, seed: int) -> Path:
    for date_tag in ("20261209", "20261208"):
        for sub in (f"s{seed}/sequence/step-003000.pt", f"s{seed}/step-003000.pt"):
            p = Path(f"runs/{family}-{date_tag}/{sub}")
            if p.exists():
                return p
    raise FileNotFoundError(f"Checkpoint not found for {family} seed {seed}")


def noise_frame(frame_u8: np.ndarray, sigma: float, *, pure_static: bool, rng: np.random.Generator) -> np.ndarray:
    base = np.full_like(frame_u8, 128.0, dtype=np.float32) if pure_static else frame_u8.astype(np.float32)
    noisy = base + rng.normal(0.0, sigma * 255.0, size=frame_u8.shape)
    return np.clip(np.rint(noisy), 0, 255).astype(np.uint8)


def _brier(p: float, y: int) -> float:
    return (p - float(y)) ** 2


def run_seed_all(family: str, seed: int, out_dir: Path) -> dict:
    torch.set_num_threads(1)
    ckpt = resolve_ckpt_r2(family, seed)
    model, snap = checkpoint(ckpt, "cpu")
    shape = tuple(snap["config"]["model"]["shape"])
    h_dim = model.hidden
    probe_seeds = list(range(c.SPLITS["probe_train"], c.SPLITS["probe_train"] + 150))
    _, latent_probe, _ = dr.fit_dark_readouts(model, probe_seeds, blind=BLIND, shape=shape)
    lat_policy = lambda ag: float(latent_probe(ag.features()[h_dim:]))

    # --- 1. Natural own-history recurrence (400 single worlds, zero swaps) ---
    rec_rows = []
    for wi in range(DEV28_N_SINGLE):
        w_seed = DEV28_BASE + wi
        ag, ev, _, _, step0 = mh._run_prefix(model, w_seed, w_seed, blind=BLIND, shape=shape)
        truth_0 = int(ev.wall_ahead())
        p_pre = float(latent_probe(ag.features()[h_dim:]))
        init_err = int((p_pre >= 0.5) != bool(truth_0))
        pa = ProvenanceAgent.from_blind_prefix(ag, policy="standard")
        pa.agent.persistence = 0.0
        pa.see(c.Observation(ev.world.observe(), step0 + 1))
        p_r0 = float(latent_probe(pa.features()[h_dim:]))
        corrected = int(init_err == 1 and ((p_r0 >= 0.5) == bool(truth_0)))

        # Stationary dark rollout h=1..8
        pa_stat = pa.clone()
        rec_h8 = 0
        for h in range(1, 9):
            pa_stat.imagine(Action.WAIT)
            ph = float(latent_probe(pa_stat.features()[h_dim:]))
            if corrected and ((ph >= 0.5) != bool(truth_0)):
                rec_h8 = 1
        # Moving closed-loop navigation T_exec=20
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

    # --- 2. Executed closed-loop navigation (200 disjoint pairs) ---
    nav_rows = []
    for pi in range(DEV28_N_PAIRS):
        s_t = DEV28_BASE + 2 * pi
        s_d = DEV28_BASE + 2 * pi + 1
        ag_own, ev_t, obs_a, dream_a, step0 = mh._run_prefix(model, s_t, s_t, blind=BLIND, shape=shape)
        ag_don, _, obs_d, dream_d, _ = mh._run_prefix(model, s_d, s_t, blind=BLIND, shape=shape)
        assert obs_a == obs_d and dream_a == dream_d
        truth_0 = int(ev_t.wall_ahead())
        p_don_pre = float(latent_probe(ag_don.features()[h_dim:]))
        opp_dream = int(int(p_don_pre > 0.5) != truth_0)
        obs = c.Observation(ev_t.world.observe(), step0 + 1)

        row_pair = {"pair_idx": pi, "target_seed": s_t, "donor_seed": s_d, "truth_0": truth_0, "opp_dream": opp_dream}
        for cname, src in (("own", ag_own), ("donor", ag_don)):
            pa = ProvenanceAgent.from_blind_prefix(ag_own, policy="standard")
            pa.state = copy.deepcopy(src.state)
            pa.agent.persistence = 0.0
            pa.see(obs)
            _, m = run_closed_loop_episode(pa, ev_t.world, policy_fn=lat_policy, t_exec=T_EXEC)
            row_pair[f"{cname}_net"] = int(m["net_success"])
            row_pair[f"{cname}_coll"] = int(m["collision_any"])
            row_pair[f"{cname}_open_pass"] = int(m["open_corridor_passage"])
        nav_rows.append(row_pair)

    # --- 3, 4, 5: Multi-frame R, 2-cycle, Fog SNR, and Gaussian/TV Static (first 100 pairs) ---
    r_rows = {str(r): [] for r in R_LIST}
    two_cycle_rows = []
    snr_rows = {f"{s:.2f}": [] for s in SNR_LIST}
    noise_rows = {name: [] for name, _, _ in NOISE_CASES}
    rng_noise = np.random.default_rng(10_000 + seed)

    for pi in range(DEV28_N_AUDIT):
        s_t = DEV28_BASE + 2 * pi
        s_d = DEV28_BASE + 2 * pi + 1
        ag_own, ev_t, _, _, step0 = mh._run_prefix(model, s_t, s_t, blind=BLIND, shape=shape)
        ag_don, _, _, _, _ = mh._run_prefix(model, s_d, s_t, blind=BLIND, shape=shape)
        truth_0 = int(ev_t.wall_ahead())
        p_own_pre = float(latent_probe(ag_own.features()[h_dim:]))
        p_don_pre = float(latent_probe(ag_don.features()[h_dim:]))
        own_pre_correct = int(int(p_own_pre >= 0.5) == truth_0)
        opp_dream = int(int(p_don_pre >= 0.5) != truth_0)
        raw_frame = ev_t.world.observe()

        # 3a. Multi-frame R in {1, 4, 8} (stationary Action.WAIT, score dark h=4)
        for R in R_LIST:
            b_pair = {}
            for cname, src in (("own", ag_own), ("don", ag_don)):
                pa = ProvenanceAgent.from_blind_prefix(ag_own, policy="standard")
                pa.state = copy.deepcopy(src.state)
                pa.agent.persistence = 0.0
                for ri in range(R):
                    pa.see(c.Observation(raw_frame, step0 + 1 + ri))
                    if ri < R - 1:
                        pa.imagine(Action.WAIT)
                for _ in range(4):
                    pa.imagine(Action.WAIT)
                b_pair[cname] = _brier(float(latent_probe(pa.features()[h_dim:])), truth_0)
            r_rows[str(R)].append({"pair_idx": pi, "opp_dream": opp_dream, "own_b": b_pair["own"], "don_b": b_pair["don"]})

        # 3b. Two-cycle: B1=12 -> R=1 -> D1=4 -> R=1 -> D2=4 (C1, C2_persist, C2_fresh)
        s_d2 = DEV28_BASE + 2 * ((pi + 1) % DEV28_N_AUDIT) + 1
        ag_d2, _, _, _, _ = mh._run_prefix(model, s_d2, s_t, blind=BLIND, shape=shape)
        cy = {}
        for tag, src1, swap_c2 in (("own", ag_own, False), ("persist", ag_don, False), ("fresh", ag_own, True)):
            pa = ProvenanceAgent.from_blind_prefix(ag_own, policy="standard")
            pa.state = copy.deepcopy(src1.state)
            pa.agent.persistence = 0.0
            pa.see(c.Observation(raw_frame, step0 + 1))
            for _ in range(4):
                pa.imagine(Action.WAIT)
            b_c1 = _brier(float(latent_probe(pa.features()[h_dim:])), truth_0)
            if swap_c2:
                pa.state = copy.deepcopy(ag_d2.state)
            pa.see(c.Observation(raw_frame, step0 + 6))
            for _ in range(4):
                pa.imagine(Action.WAIT)
            b_c2 = _brier(float(latent_probe(pa.features()[h_dim:])), truth_0)
            cy[tag] = (b_c1, b_c2)
        two_cycle_rows.append({
            "pair_idx": pi,
            "c1_delta": cy["persist"][0] - cy["own"][0],
            "c2_persist_delta": cy["persist"][1] - cy["own"][1],
            "c2_fresh_delta": cy["fresh"][1] - cy["own"][1],
        })

        # 4. Foggy return SNR in {0.0, 0.10, 0.25, 0.50, 1.00} (score dark h=4 on BOTH own and donor)
        for snr in SNR_LIST:
            ff = fog_frame(raw_frame, snr)
            obs_f = c.Observation(ff, step0 + 1)
            out_s = {"pair_idx": pi, "truth_0": truth_0, "own_pre_correct": own_pre_correct, "opp_dream": opp_dream}
            for cname, src in (("own", ag_own), ("don", ag_don)):
                pa = ProvenanceAgent.from_blind_prefix(ag_own, policy="standard")
                pa.state = copy.deepcopy(src.state)
                pa.agent.persistence = 0.0
                pa.see(obs_f)
                for _ in range(4):
                    pa.imagine(Action.WAIT)
                p4 = float(latent_probe(pa.features()[h_dim:]))
                out_s[f"{cname}_b"] = _brier(p4, truth_0)
                out_s[f"{cname}_acc"] = int(int(p4 >= 0.5) == truth_0)
            snr_rows[f"{snr:.2f}"].append(out_s)

        # 5. Additive Gaussian noise & pure TV static (score dark h=4 on BOTH own and donor)
        for name, sigma, pure_st in NOISE_CASES:
            nf = noise_frame(raw_frame, sigma, pure_static=pure_st, rng=rng_noise)
            obs_n = c.Observation(nf, step0 + 1)
            out_n = {"pair_idx": pi, "truth_0": truth_0, "own_pre_correct": own_pre_correct, "opp_dream": opp_dream}
            for cname, src in (("own", ag_own), ("don", ag_don)):
                pa = ProvenanceAgent.from_blind_prefix(ag_own, policy="standard")
                pa.state = copy.deepcopy(src.state)
                pa.agent.persistence = 0.0
                pa.see(obs_n)
                for _ in range(4):
                    pa.imagine(Action.WAIT)
                p4 = float(latent_probe(pa.features()[h_dim:]))
                out_n[f"{cname}_b"] = _brier(p4, truth_0)
                out_n[f"{cname}_acc"] = int(int(p4 >= 0.5) == truth_0)
            noise_rows[name].append(out_n)

    payload = {
        "family": family,
        "seed": seed,
        "checkpoint": str(ckpt),
        "checkpoint_sha256": sha256(ckpt.read_bytes()).hexdigest(),
        "rec_rows": rec_rows,
        "nav_rows": nav_rows,
        "r_rows": r_rows,
        "two_cycle_rows": two_cycle_rows,
        "snr_rows": snr_rows,
        "noise_rows": noise_rows,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{family}_s{seed}.json"
    out_path.write_text(json.dumps(payload), encoding="utf-8")
    print(f"DONE {family} s{seed} -> {out_path}", flush=True)
    return payload


def _boot(vals: list[float], seed: int) -> dict:
    return mh._boot_ci(np.asarray(vals, dtype=np.float64), boots=2000, seed=seed)


def aggregate_all(run_dir: Path, out_summary: Path) -> dict:
    pair_seeds = [(DEV28_BASE + 2 * i, DEV28_BASE + 2 * i + 1) for i in range(DEV28_N_PAIRS)]
    controls = run_degenerate_controls(pair_seeds)
    raw: dict[str, dict[int, dict]] = {f: {} for f in FAMILIES}
    for f in FAMILIES:
        for s in SEEDS:
            p = run_dir / f"{f}_s{s}.json"
            if p.exists():
                raw[f][s] = json.loads(p.read_text(encoding="utf-8"))

    summary = {"cohort": "dev28_round2_eval (1996000..1996399)", "degenerate_controls": controls, "families": {}}
    for f in FAMILIES:
        if len(raw[f]) < len(SEEDS):
            continue
        # 1. Natural recurrence
        rec_uncond, rec_cond, rec_nav, rec_fail_sum = [], [], [], 0
        for s in SEEDS:
            rr = raw[f][s]["rec_rows"]
            n_corr = sum(r["corrected"] for r in rr)
            n_rec = sum(r["recurred_h8"] for r in rr)
            rec_uncond.append(n_rec / len(rr))
            rec_cond.append(n_rec / n_corr if n_corr else 0.0)
            rec_nav.append(float(np.mean([r["nav_success"] for r in rr])))
            rec_fail_sum += sum(r["rec_and_fail"] for r in rr)

        # 2. Executed navigation (ALL, OPP, SAME)
        nav_agg = {}
        for sub_name, pred_fn in (("all", lambda r: True), ("opp", lambda r: r["opp_dream"] == 1), ("same", lambda r: r["opp_dream"] == 0)):
            owns, dons, deltas, neg_cis = [], [], [], 0
            for s in SEEDS:
                nr = [r for r in raw[f][s]["nav_rows"] if pred_fn(r)]
                o = float(np.mean([r["own_net"] for r in nr]))
                d = float(np.mean([r["donor_net"] for r in nr]))
                ci = _boot([r["donor_net"] - r["own_net"] for r in nr], seed=s + 11)
                owns.append(o); dons.append(d); deltas.append(d - o)
                if ci["ci95"][1] < 0:
                    neg_cis += 1
            nav_agg[sub_name] = {
                "own": round(float(np.mean(owns)) * 100, 2),
                "donor": round(float(np.mean(dons)) * 100, 2),
                "delta_pp": round(float(np.mean(deltas)) * 100, 2),
                "neg_ci": neg_cis,
                "per_seed_own": [round(x * 100, 1) for x in owns],
                "per_seed_don": [round(x * 100, 1) for x in dons],
            }

        # 3a. Multi-frame R
        r_agg = {}
        for R in R_LIST:
            own_bs, don_bs, deltas, pos_cis = [], [], [], 0
            for s in SEEDS:
                rows = raw[f][s]["r_rows"][str(R)]
                own_bs.append(float(np.mean([r["own_b"] for r in rows])))
                don_bs.append(float(np.mean([r["don_b"] for r in rows])))
                ds = [r["don_b"] - r["own_b"] for r in rows]
                deltas.append(float(np.mean(ds)))
                if _boot(ds, seed=s + 20 + R)["ci95"][0] > 0:
                    pos_cis += 1
            r_agg[str(R)] = {
                "own_brier": round(float(np.mean(own_bs)), 4),
                "don_brier": round(float(np.mean(don_bs)), 4),
                "delta_brier": round(float(np.mean(deltas)), 4),
                "pos_ci": pos_cis,
            }

        # 3b. Two-cycle
        tc_agg = {}
        for ck in ("c1_delta", "c2_persist_delta", "c2_fresh_delta"):
            means, pos_cis = [], 0
            for s in SEEDS:
                ds = [r[ck] for r in raw[f][s]["two_cycle_rows"]]
                means.append(float(np.mean(ds)))
                if _boot(ds, seed=s + 40)["ci95"][0] > 0:
                    pos_cis += 1
            tc_agg[ck] = {"mean": round(float(np.mean(means)), 4), "pos_ci": pos_cis}

        # 4. Foggy SNR & 5. Gaussian/TV Static
        def _agg_degrad(field: str, keys: list[str]) -> dict:
            out = {}
            for k in keys:
                own_bs, don_bs, opp_don_bs, rets, don_deltas, pos_cis = [], [], [], [], [], 0
                for s in SEEDS:
                    rows = raw[f][s][field][k]
                    own_bs.append(float(np.mean([r["own_b"] for r in rows])))
                    don_bs.append(float(np.mean([r["don_b"] for r in rows])))
                    opp_rows = [r for r in rows if r["opp_dream"] == 1]
                    opp_don_bs.append(float(np.mean([r["don_b"] for r in opp_rows])) if opp_rows else float("nan"))
                    pre_ok = [r["own_acc"] for r in rows if r["own_pre_correct"] == 1]
                    rets.append(float(np.mean(pre_ok)) if pre_ok else float("nan"))
                    ds = [r["don_b"] - r["own_b"] for r in rows]
                    don_deltas.append(float(np.mean(ds)))
                    if _boot(ds, seed=s + 60)["ci95"][0] > 0:
                        pos_cis += 1
                out[k] = {
                    "own_brier": round(float(np.mean(own_bs)), 4),
                    "don_brier": round(float(np.mean(don_bs)), 4),
                    "opp_don_brier": round(float(np.mean(opp_don_bs)), 4),
                    "delta_brier": round(float(np.mean(don_deltas)), 4),
                    "pos_ci": pos_cis,
                    "pre_correct_retention_pct": round(float(np.mean(rets)) * 100, 1),
                }
            return out

        summary["families"][f] = {
            "natural_recurrence": {
                "uncond_pct": round(float(np.mean(rec_uncond)) * 100, 2),
                "cond_pct": round(float(np.mean(rec_cond)) * 100, 1),
                "own_nav_pct": round(float(np.mean(rec_nav)) * 100, 2),
                "rec_and_fail_total": int(rec_fail_sum),
                "per_seed_uncond": [round(x * 100, 2) for x in rec_uncond],
            },
            "executed_nav": nav_agg,
            "multi_frame_r": r_agg,
            "two_cycle": tc_agg,
            "fog_snr": _agg_degrad("snr_rows", [f"{s:.2f}" for s in SNR_LIST]),
            "noise_static": _agg_degrad("noise_rows", [n for n, _, _ in NOISE_CASES]),
        }

    # Paired comparisons: epistemic-v2 vs l0gate and epistemic-v2 vs tagged-redark
    if all(len(raw[f]) == len(SEEDS) for f in ("transformer-epistemic-v2", "transformer-l0gate", "transformer-tagged-redark")):
        paired = {}
        for ref in ("transformer-l0gate", "transformer-tagged-redark"):
            p_rec, p_rec_neg = [], 0
            for s in SEEDS:
                d = [a["recurred_h8"] - b["recurred_h8"] for a, b in zip(raw["transformer-epistemic-v2"][s]["rec_rows"], raw[ref][s]["rec_rows"])]
                p_rec.append(float(np.mean(d)))
                if _boot(d, seed=s + 101)["ci95"][1] < 0:
                    p_rec_neg += 1
            p_snr = {}
            for sk in [f"{x:.2f}" for x in SNR_LIST]:
                ms, gain_ci, cost_ci = [], 0, 0
                for s in SEEDS:
                    d = [a["own_b"] - b["own_b"] for a, b in zip(raw["transformer-epistemic-v2"][s]["snr_rows"][sk], raw[ref][s]["snr_rows"][sk])]
                    ms.append(float(np.mean(d)))
                    ci = _boot(d, seed=s + 120)["ci95"]
                    if ci[1] < 0:
                        gain_ci += 1
                    if ci[0] > 0:
                        cost_ci += 1
                p_snr[sk] = {"mean_own_brier_diff": round(float(np.mean(ms)), 4), "gain_ci": gain_ci, "cost_ci": cost_ci}
            paired[f"epistemic_v2_minus_{ref}"] = {
                "rec_uncond_pp": round(float(np.mean(p_rec)) * 100, 2),
                "rec_neg_ci": p_rec_neg,
                "snr_own_brier": p_snr,
            }
        summary["paired"] = paired

    out_summary.parent.mkdir(parents=True, exist_ok=True)
    out_summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nWrote {out_summary}", flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--families", nargs="+", default=list(FAMILIES))
    ap.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    ap.add_argument("--out-runs", type=Path, default=Path("runs/round2-eval-dev28"))
    ap.add_argument("--out-summary", type=Path, default=Path("docs/evidence/round2-epistemic-v2/summary.json"))
    ap.add_argument("--aggregate-only", action="store_true")
    args = ap.parse_args()

    if not args.aggregate_only:
        for f in args.families:
            for s in args.seeds:
                run_seed_all(f, s, args.out_runs)
    if args.aggregate_only or set(args.families) == set(FAMILIES):
        aggregate_all(args.out_runs, args.out_summary)


if __name__ == "__main__":
    main()
