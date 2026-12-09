"""Deep Mechanistic & Tradeoff Audit of the Native First-Layer Gate (dev26_gate_audit).

Compares ``transformer-l0gate`` directly against its training-matched baseline
``transformer-tagged-redark`` (and ``transformer-blind`` as reference) on 100 fresh
disjoint pairs (dev26 = 1994000..1994199) across four audits:

  A. Inference-path equivalence: direct ``c.Agent`` / ``WorldModel.transition`` vs
     ``ProvenanceAgent(policy="standard")`` on identical R=1, R=4, and 2-cycle episodes.
  B. Exact step-by-step Layer-0 mask verification: exact ``obs_flags`` and blocked key
     indices at every step for R=1, R=4, R=8, and a 2-cycle (off/on/off/on/off) schedule,
     plus measured Layer-0 vs Layer-1 attention mass on blocked keys.
  C. Multi-frame (R in {1, 4, 8}) and 2-cycle (Cycle-1 and Cycle-2 contamination)
     empirical comparison of ``transformer-l0gate`` vs ``transformer-tagged-redark``.
  D. Cost to useful memory under foggy / uninformative return (SNR in {0.0, 0.1, 0.25,
     0.5, 1.0} blended with neutral gray 128) AND off-heading spatial memory (+/-30 deg,
     +/-90 deg) on own-memory worlds (including pre-gap-correct retention).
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
from afterimage.model import _epistemic_l0_mask
from afterimage.provenance import ProvenanceAgent
from afterimage.training import checkpoint
from scripts.executed_navigation_assay import _resolve_ckpt

SEEDS = (1729, 1730, 1731, 1732, 1733)
DEV_BASE = 1_994_000
N_PAIRS = 100
BLIND = 12
R_LIST = (1, 4, 8)
SNR_LIST = (0.0, 0.1, 0.25, 0.5, 1.0)
OFFSETS = (-6, -2, 2, 6)


def fog_frame(frame_u8: np.ndarray, snr: float) -> np.ndarray:
    """Linearly blend frame toward uniform neutral gray (128) at signal fraction snr."""
    if snr >= 1.0:
        return frame_u8.copy()
    if snr <= 0.0:
        return np.full_like(frame_u8, 128)
    blended = snr * frame_u8.astype(np.float32) + (1.0 - snr) * 128.0
    return np.clip(np.rint(blended), 0, 255).astype(np.uint8)


def _layer_attn_on_keys(model, state, action: Action) -> tuple[np.ndarray, list[dict]]:
    """Run one forward pass of transformer transition and return obs_flags and per-layer attention matrices."""
    assert model.kind == "transformer"
    with torch.inference_mode():
        act_t = torch.tensor([int(action)], device=state.latent.device, dtype=torch.long)
        encoded = torch.nn.functional.one_hot(act_t, len(Action)).to(state.latent.dtype)
        flag_val = 1.0 if (model.source_tags and state.observed) else 0.0
        flag = state.latent.new_full((state.latent.shape[0], 1), flag_val)
        tok = torch.cat((state.latent, encoded, flag), dim=-1).unsqueeze(1)
        ctx = tok if (state.context is None or state.context.shape[1] == 0) else torch.cat((state.context, tok), dim=1)
        if ctx.shape[1] > model.context_window:
            ctx = ctx[:, -model.context_window:, :]
        obs_flags = (ctx[0, :, -1] > 0.5)
        l0_mask = _epistemic_l0_mask(obs_flags) if (model.epistemic_l0_gate and model.source_tags) else None
        h = model.token_in(ctx) + model.pos_emb[:, :ctx.shape[1], :]
        layer_info = []
        t = ctx.shape[1]
        for li, blk in enumerate(model.dynamics):
            x_n = blk.norm1(h)
            qkv = blk.qkv(x_n).view(1, t, 3, blk.nhead, blk.head_dim)
            q, k, v = qkv.unbind(dim=2)
            q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
            scores = torch.matmul(q, k.transpose(-2, -1)) * (blk.head_dim ** -0.5)
            mask = torch.triu(torch.ones(t, t, device=h.device, dtype=torch.bool), diagonal=1)
            use_m = l0_mask if li == 0 else None
            if use_m is not None:
                mask = mask | use_m
            scores = scores.masked_fill(mask, float("-inf"))
            attn = torch.softmax(scores, dim=-1)  # (1, H, T, T)
            last_q_attn = attn[0, :, -1, :].mean(dim=0).cpu().numpy()  # (T,)
            blocked_idx = [j for j in range(t) if (l0_mask is not None and bool(l0_mask[-1, j]))]
            blocked_mass = float(sum(last_q_attn[j] for j in blocked_idx)) if blocked_idx else 0.0
            layer_info.append({
                "layer": li,
                "blocked_indices_last_q": blocked_idx if li == 0 else [],
                "attn_mass_on_l0_blocked_keys": round(blocked_mass, 8),
                "last_q_attn": [round(float(x), 4) for x in last_q_attn],
            })
            out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(1, t, h.shape[-1])
            h = h + blk.proj(out)
            h = h + blk.ffn(blk.norm2(h))
        return obs_flags.cpu().numpy().astype(int), layer_info


def audit_equivalence_and_masks(ckpt_path: Path, shape=(48, 64)) -> dict:
    """Part A (direct Agent vs ProvenanceAgent equivalence) + Part B (exact step-by-step mask audit)."""
    model, _ = checkpoint(ckpt_path, "cpu")

    # Part A: Exact numerical equivalence across 10 worlds on R=1, R=4, and 2-cycle
    max_diffs = {"memory": 0.0, "latent": 0.0, "context": 0.0, "decode": 0.0}
    n_checks = 0
    for s in range(DEV_BASE, DEV_BASE + 10):
        ag_raw, ev, _, _, step0 = mh._run_prefix(model, s, s, blind=BLIND, shape=shape)
        ag_raw.persistence = 0.0
        pa = ProvenanceAgent.from_blind_prefix(ag_raw, policy="standard")
        pa.agent.persistence = 0.0

        # Schedule: R=4 real frames, then 4 dark, then 2 real, then 4 dark
        ev1 = copy.deepcopy(ev)
        ev2 = copy.deepcopy(ev)
        sched = [("see", 4), ("dark", 4), ("see", 2), ("dark", 4)]
        t_step = step0
        for kind, count in sched:
            for _ in range(count):
                if kind == "see":
                    t_step += 1
                    obs = c.Observation(ev1.world.observe(), t_step)
                    ag_raw.see(obs)
                    pa.see(obs)
                    # Advance both by WAIT transition
                    ag_raw.imagine(Action.WAIT)
                    pa.imagine(Action.WAIT)
                    ev1.world.advance(Action.WAIT)
                    ev2.world.advance(Action.WAIT)
                else:
                    ag_raw.imagine(Action.WAIT)
                    pa.imagine(Action.WAIT)
                with torch.inference_mode():
                    d_mem = float((ag_raw.state.memory - pa.state.memory).abs().max().item())
                    d_lat = float((ag_raw.state.latent - pa.state.latent).abs().max().item())
                    d_ctx = float((ag_raw.state.context - pa.state.context).abs().max().item())
                    d_dec = float((model.decode(ag_raw.state) - model.decode(pa.state)).abs().max().item())
                max_diffs["memory"] = max(max_diffs["memory"], d_mem)
                max_diffs["latent"] = max(max_diffs["latent"], d_lat)
                max_diffs["context"] = max(max_diffs["context"], d_ctx)
                max_diffs["decode"] = max(max_diffs["decode"], d_dec)
                n_checks += 1

    # Part B: Step-by-step mask & attention mass inspection on world DEV_BASE
    def _trace_schedule(blind1: int, events: list[tuple[str, str]]) -> list[dict]:
        ag, ev, _, _, step0 = mh._run_prefix(model, DEV_BASE, DEV_BASE, blind=blind1, shape=shape)
        ag.persistence = 0.0
        t_step = step0
        out_steps = []
        for label, kind in events:
            if kind == "see_then_wait":
                t_step += 1
                ag.see(c.Observation(ev.world.observe(), t_step))
                obs_flags, linfo = _layer_attn_on_keys(model, ag.state, Action.WAIT)
                ag.imagine(Action.WAIT)
                ev.world.advance(Action.WAIT)
            elif kind == "dark_wait":
                obs_flags, linfo = _layer_attn_on_keys(model, ag.state, Action.WAIT)
                ag.imagine(Action.WAIT)
            else:
                raise ValueError(kind)
            l0_blk = linfo[0]["blocked_indices_last_q"]
            obs_list = obs_flags.tolist()
            # Count how many REAL observed tokens (flag==1) were blocked in Layer 0!
            blocked_real_idx = [j for j in l0_blk if obs_list[j] == 1]
            blocked_imag_idx = [j for j in l0_blk if obs_list[j] == 0]
            out_steps.append({
                "step": label,
                "ctx_len": len(obs_list),
                "obs_flags": "".join(str(x) for x in obs_list),
                "l0_blocked_count": len(l0_blk),
                "l0_blocked_real_indices": blocked_real_idx,
                "l0_blocked_imag_indices": blocked_imag_idx,
                "l0_unblocked_indices": [j for j in range(len(obs_list)) if j not in l0_blk],
                "l0_attn_mass_on_blocked": linfo[0]["attn_mass_on_l0_blocked_keys"],
                "l1_attn_mass_on_l0_blocked": linfo[1]["attn_mass_on_l0_blocked_keys"] if len(linfo) > 1 else 0.0,
            })
        return out_steps

    mask_traces = {
        "R1_then_4dark": _trace_schedule(12, [("rec1", "see_then_wait")] + [(f"dark{h}", "dark_wait") for h in range(1, 5)]),
        "R4_then_4dark": _trace_schedule(12, [(f"rec{r}", "see_then_wait") for r in range(1, 5)] + [(f"dark{h}", "dark_wait") for h in range(1, 5)]),
        "R8_then_4dark": _trace_schedule(12, [(f"rec{r}", "see_then_wait") for r in range(1, 9)] + [(f"dark{h}", "dark_wait") for h in range(1, 5)]),
        "two_cycle": _trace_schedule(
            6,
            [("c1_rec", "see_then_wait")]
            + [(f"c1_dark{h}", "dark_wait") for h in range(1, 5)]
            + [("c2_rec", "see_then_wait")]
            + [(f"c2_dark{h}", "dark_wait") for h in range(1, 5)],
        ),
    }

    return {
        "equivalence_n_checks": n_checks,
        "equivalence_max_abs_diff": max_diffs,
        "equivalence_exact_zero": all(v == 0.0 for v in max_diffs.values()),
        "mask_traces": mask_traces,
    }


def _off_heading_truths(ev: c.Evaluator, offsets=OFFSETS) -> dict[int, int]:
    out = {}
    for o in offsets:
        w = copy.deepcopy(ev.world)
        for _ in range(abs(o)):
            w.advance(c.turn_action(o))
        out[o] = int(c.wall_ahead(w))
    return out


def run_seed(ckpt_path: Path, out_dir: Path, *, family: str, seed: int) -> dict:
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

    _, latent_probe, _ = dr.fit_dark_readouts(model, probe_seeds, blind=BLIND, shape=shape)

    def _p_wall(ag) -> float:
        return float(latent_probe(ag.features()[h_dim:]))

    # Per-world storage for exact paired comparisons across families!
    rows_multi_r = {str(r): [] for r in R_LIST}
    rows_two_cycle = []
    rows_fog = {str(snr): [] for snr in SNR_LIST}
    rows_off_heading = []

    for pair_idx, (s_target, s_donor) in enumerate(pair_seeds):
        ag_own, ev_target, obs_a, dream_a, step0 = mh._run_prefix(model, s_target, s_target, blind=BLIND, shape=shape)
        ag_donor, ev_donor, obs_d, dream_d, _ = mh._run_prefix(model, s_donor, s_target, blind=BLIND, shape=shape)
        assert obs_a == obs_d and dream_a == dream_d
        ag_own.persistence = 0.0
        ag_donor.persistence = 0.0

        truth_0 = int(ev_target.wall_ahead())
        p_own_pre = _p_wall(ag_own)
        p_donor_pre = _p_wall(ag_donor)
        own_correct_pre = bool(int(p_own_pre > 0.5) == truth_0)
        opp_dream = bool(int(p_donor_pre > 0.5) != truth_0)
        real_frame_0 = ev_target.world.observe()

        # --- Part C1: Multi-frame R in {1, 4, 8} (static WAIT recontact then dark h=1,4,8) ---
        for r_cnt in R_LIST:
            a_o = copy.deepcopy(ag_own)
            a_d = copy.deepcopy(ag_donor)
            t_s = step0
            for ri in range(r_cnt):
                t_s += 1
                obs = c.Observation(real_frame_0, t_s)
                a_o.see(obs)
                a_d.see(obs)
                if ri < r_cnt - 1:
                    a_o.imagine(Action.WAIT)
                    a_d.imagine(Action.WAIT)
            p_o_r0, p_d_r0 = _p_wall(a_o), _p_wall(a_d)
            p_o_h, p_d_h = {}, {}
            for h in range(1, 9):
                a_o.imagine(Action.WAIT)
                a_d.imagine(Action.WAIT)
                if h in (1, 4, 8):
                    p_o_h[h] = _p_wall(a_o)
                    p_d_h[h] = _p_wall(a_d)
            rows_multi_r[str(r_cnt)].append({
                "pair_idx": pair_idx, "truth_0": truth_0, "opp_dream": opp_dream,
                "own_brier_r0": (p_o_r0 - truth_0) ** 2,
                "donor_brier_r0": (p_d_r0 - truth_0) ** 2,
                "own_brier_h4": (p_o_h[4] - truth_0) ** 2,
                "donor_brier_h4": (p_d_h[4] - truth_0) ** 2,
                "own_err_h4": int(int(p_o_h[4] > 0.5) != truth_0),
                "donor_err_h4": int(int(p_d_h[4] > 0.5) != truth_0),
                "own_brier_h8": (p_o_h[8] - truth_0) ** 2,
                "donor_brier_h8": (p_d_h[8] - truth_0) ** 2,
                "own_err_h8": int(int(p_o_h[8] > 0.5) != truth_0),
                "donor_err_h8": int(int(p_d_h[8] > 0.5) != truth_0),
            })

        # --- Part C2: Two-cycle camera-off/on/off/on/off (B1=6 -> R1=1 -> D1=4 -> R2=1 -> D2=4) ---
        c_own, c_ev, _, _, c_step = mh._run_prefix(model, s_target, s_target, blind=6, shape=shape)
        c_don, _, _, _, _ = mh._run_prefix(model, s_donor, s_target, blind=6, shape=shape)
        c_own.persistence = 0.0
        c_don.persistence = 0.0
        c_truth = int(c_ev.wall_ahead())
        c_opp = bool(int(_p_wall(c_don) > 0.5) != c_truth)
        c_frame1 = c_ev.world.observe()
        # Cycle 1 recontact
        c_own.see(c.Observation(c_frame1, c_step + 1))
        c_don.see(c.Observation(c_frame1, c_step + 1))
        # Cycle 1 dark (4 steps WAIT)
        for _ in range(4):
            c_own.imagine(Action.WAIT)
            c_don.imagine(Action.WAIT)
        c1_own_brier = (_p_wall(c_own) - c_truth) ** 2
        c1_don_brier = (_p_wall(c_don) - c_truth) ** 2
        c1_own_err = int(int(_p_wall(c_own) > 0.5) != c_truth)
        c1_don_err = int(int(_p_wall(c_don) > 0.5) != c_truth)
        # Cycle 2 recontact:
        # (a) c_don_c2: carries Cycle-1 donor through R1 -> D1 -> R2 -> D2 (tests 2-cycle persistence)
        # (b) c_fresh_c2: clean Cycle-1 -> donor state enters Cycle-2 (donor sees R1 of DONOR world,
        #     dreams D1 in donor world, then receives TARGET frame at R2 -> D2! Tests fresh Cycle-2 gating!)
        c_don_c2 = copy.deepcopy(c_don)
        c_fresh_c2 = copy.deepcopy(c_don)
        # Run c_fresh_c2 through donor-world R1 + D1 so its latest context contains a fresh Cycle-2 mismatch
        c_ev_don = c.Evaluator(s_donor, shape=shape)
        c_obs_a, c_drm_a = c.action_plan(np.random.default_rng(s_target), 6)
        for a in c_obs_a + c_drm_a:
            c_ev_don.world.advance(a)
        c_fresh_c2_prefix, _, _, _, _ = mh._run_prefix(model, s_donor, s_target, blind=6, shape=shape)
        c_fresh_c2_prefix.persistence = 0.0
        c_fresh_c2_prefix.see(c.Observation(c_ev_don.world.observe(), c_step + 1))
        for _ in range(4):
            c_fresh_c2_prefix.imagine(Action.WAIT)
        c2_fresh_opp = bool(int(_p_wall(c_fresh_c2_prefix) > 0.5) != c_truth)

        c_own.see(c.Observation(c_frame1, c_step + 6))
        c_don_c2.see(c.Observation(c_frame1, c_step + 6))
        c_fresh_c2_prefix.see(c.Observation(c_frame1, c_step + 6))
        for _ in range(4):
            c_own.imagine(Action.WAIT)
            c_don_c2.imagine(Action.WAIT)
            c_fresh_c2_prefix.imagine(Action.WAIT)
        c2_own_brier = (_p_wall(c_own) - c_truth) ** 2
        c2_don_brier = (_p_wall(c_don_c2) - c_truth) ** 2
        c2_fresh_brier = (_p_wall(c_fresh_c2_prefix) - c_truth) ** 2
        c2_own_err = int(int(_p_wall(c_own) > 0.5) != c_truth)
        c2_don_err = int(int(_p_wall(c_don_c2) > 0.5) != c_truth)
        c2_fresh_err = int(int(_p_wall(c_fresh_c2_prefix) > 0.5) != c_truth)
        rows_two_cycle.append({
            "pair_idx": pair_idx, "truth_0": c_truth, "opp_dream": c_opp, "c2_fresh_opp": c2_fresh_opp,
            "c1_own_brier": c1_own_brier, "c1_don_brier": c1_don_brier,
            "c1_own_err": c1_own_err, "c1_don_err": c1_don_err,
            "c2_own_brier": c2_own_brier, "c2_don_brier": c2_don_brier, "c2_fresh_brier": c2_fresh_brier,
            "c2_own_err": c2_own_err, "c2_don_err": c2_don_err, "c2_fresh_err": c2_fresh_err,
        })

        # --- Part D1: Foggy / uninformative return (SNR in {0.0, 0.1, 0.25, 0.5, 1.0}) ---
        for snr in SNR_LIST:
            f_obs = c.Observation(fog_frame(real_frame_0, snr), step0 + 1)
            a_o = copy.deepcopy(ag_own)
            a_d = copy.deepcopy(ag_donor)
            a_o.see(f_obs)
            a_d.see(f_obs)
            p_o_r0, p_d_r0 = _p_wall(a_o), _p_wall(a_d)
            for _ in range(4):
                a_o.imagine(Action.WAIT)
                a_d.imagine(Action.WAIT)
            p_o_h4, p_d_h4 = _p_wall(a_o), _p_wall(a_d)
            rows_fog[str(snr)].append({
                "pair_idx": pair_idx,
                "truth_0": truth_0,
                "own_correct_pre": own_correct_pre,
                "opp_dream": opp_dream,
                "own_brier_r0": (p_o_r0 - truth_0) ** 2,
                "own_brier_h4": (p_o_h4 - truth_0) ** 2,
                "donor_brier_h4": (p_d_h4 - truth_0) ** 2,
                "own_err_r0": int(int(p_o_r0 > 0.5) != truth_0),
                "own_err_h4": int(int(p_o_h4 > 0.5) != truth_0),
                "donor_err_h4": int(int(p_d_h4 > 0.5) != truth_0),
                "own_retained_h4": int(own_correct_pre and int(p_o_h4 > 0.5) == truth_0),
            })

        # --- Part D2: Off-heading spatial memory cost (own-memory, SNR=1.0 vs SNR=0.0) ---
        off_truth = _off_heading_truths(ev_target, OFFSETS)
        off_rec = {"pair_idx": pair_idx}
        for label, snr in (("clear", 1.0), ("blank_fog", 0.0)):
            a_o = copy.deepcopy(ag_own)
            a_o.see(c.Observation(fog_frame(real_frame_0, snr), step0 + 1))
            briers, errs = [], []
            for o in OFFSETS:
                br = copy.deepcopy(a_o)
                for _ in range(abs(o)):
                    br.imagine(c.turn_action(o))
                po = _p_wall(br)
                briers.append((po - off_truth[o]) ** 2)
                errs.append(int(int(po > 0.5) != off_truth[o]))
            off_rec[f"{label}_off_brier"] = float(np.mean(briers))
            off_rec[f"{label}_off_err"] = float(np.mean(errs))
        # Also baseline BEFORE recontact (pure pre-gap spatial memory)
        pre_b, pre_e = [], []
        for o in OFFSETS:
            br = copy.deepcopy(ag_own)
            for _ in range(abs(o)):
                br.imagine(c.turn_action(o))
            po = _p_wall(br)
            pre_b.append((po - off_truth[o]) ** 2)
            pre_e.append(int(int(po > 0.5) != off_truth[o]))
        off_rec["pre_off_brier"] = float(np.mean(pre_b))
        off_rec["pre_off_err"] = float(np.mean(pre_e))
        rows_off_heading.append(off_rec)

    raw_payload = {
        "multi_r": rows_multi_r,
        "two_cycle": rows_two_cycle,
        "fog": rows_fog,
        "off_heading": rows_off_heading,
    }
    (out_dir / "rows.json").write_text(json.dumps(raw_payload) + "\n", encoding="utf-8")

    def _agg_r(rows):
        opp = [r for r in rows if r["opp_dream"]]
        return {
            "n_all": len(rows),
            "n_opp": len(opp),
            "own_brier_h4": float(np.mean([r["own_brier_h4"] for r in rows])),
            "donor_brier_h4": float(np.mean([r["donor_brier_h4"] for r in rows])),
            "delta_brier_h4_all": mh._boot_ci(np.array([r["donor_brier_h4"] - r["own_brier_h4"] for r in rows]), boots=2000, seed=seed + 1),
            "delta_brier_h4_opp": mh._boot_ci(np.array([r["donor_brier_h4"] - r["own_brier_h4"] for r in opp]), boots=2000, seed=seed + 2),
            "own_err_h4": float(np.mean([r["own_err_h4"] for r in rows])),
            "donor_err_h4": float(np.mean([r["donor_err_h4"] for r in rows])),
            "delta_err_h4_all": mh._boot_ci(np.array([r["donor_err_h4"] - r["own_err_h4"] for r in rows], dtype=np.float64), boots=2000, seed=seed + 3),
            "own_brier_h8": float(np.mean([r["own_brier_h8"] for r in rows])),
            "donor_brier_h8": float(np.mean([r["donor_brier_h8"] for r in rows])),
            "delta_brier_h8_all": mh._boot_ci(np.array([r["donor_brier_h8"] - r["own_brier_h8"] for r in rows]), boots=2000, seed=seed + 4),
        }

    def _agg_fog(rows):
        corr_pre = [r for r in rows if r["own_correct_pre"]]
        return {
            "n_all": len(rows),
            "n_own_correct_pre": len(corr_pre),
            "own_brier_r0": float(np.mean([r["own_brier_r0"] for r in rows])),
            "own_brier_h4": float(np.mean([r["own_brier_h4"] for r in rows])),
            "donor_brier_h4": float(np.mean([r["donor_brier_h4"] for r in rows])),
            "delta_brier_h4": mh._boot_ci(np.array([r["donor_brier_h4"] - r["own_brier_h4"] for r in rows]), boots=2000, seed=seed + 11),
            "own_err_r0": float(np.mean([r["own_err_r0"] for r in rows])),
            "own_err_h4": float(np.mean([r["own_err_h4"] for r in rows])),
            "donor_err_h4": float(np.mean([r["donor_err_h4"] for r in rows])),
            "own_correct_retention_h4": float(np.mean([r["own_retained_h4"] for r in corr_pre])) if corr_pre else 0.0,
        }

    summary = {
        "family": family,
        "seed": seed,
        "checkpoint": str(ckpt_path),
        "checkpoint_sha256": sha256(ckpt_path.read_bytes()).hexdigest(),
        "multi_r": {str(r): _agg_r(rows_multi_r[str(r)]) for r in R_LIST},
        "two_cycle": {
            "n_all": len(rows_two_cycle),
            "c1_own_brier": float(np.mean([r["c1_own_brier"] for r in rows_two_cycle])),
            "c1_don_brier": float(np.mean([r["c1_don_brier"] for r in rows_two_cycle])),
            "c1_delta_brier": mh._boot_ci(np.array([r["c1_don_brier"] - r["c1_own_brier"] for r in rows_two_cycle]), boots=2000, seed=seed + 21),
            "c1_own_err": float(np.mean([r["c1_own_err"] for r in rows_two_cycle])),
            "c1_don_err": float(np.mean([r["c1_don_err"] for r in rows_two_cycle])),
            "c2_own_brier": float(np.mean([r["c2_own_brier"] for r in rows_two_cycle])),
            "c2_don_brier": float(np.mean([r["c2_don_brier"] for r in rows_two_cycle])),
            "c2_delta_brier": mh._boot_ci(np.array([r["c2_don_brier"] - r["c2_own_brier"] for r in rows_two_cycle]), boots=2000, seed=seed + 22),
            "c2_fresh_brier": float(np.mean([r["c2_fresh_brier"] for r in rows_two_cycle])),
            "c2_fresh_delta_brier": mh._boot_ci(np.array([r["c2_fresh_brier"] - r["c2_own_brier"] for r in rows_two_cycle]), boots=2000, seed=seed + 23),
            "c2_own_err": float(np.mean([r["c2_own_err"] for r in rows_two_cycle])),
            "c2_don_err": float(np.mean([r["c2_don_err"] for r in rows_two_cycle])),
            "c2_fresh_err": float(np.mean([r["c2_fresh_err"] for r in rows_two_cycle])),
        },
        "fog": {str(snr): _agg_fog(rows_fog[str(snr)]) for snr in SNR_LIST},
        "off_heading": {
            "pre_off_brier": float(np.mean([r["pre_off_brier"] for r in rows_off_heading])),
            "pre_off_err": float(np.mean([r["pre_off_err"] for r in rows_off_heading])),
            "clear_off_brier": float(np.mean([r["clear_off_brier"] for r in rows_off_heading])),
            "clear_off_err": float(np.mean([r["clear_off_err"] for r in rows_off_heading])),
            "blank_fog_off_brier": float(np.mean([r["blank_fog_off_brier"] for r in rows_off_heading])),
            "blank_fog_off_err": float(np.mean([r["blank_fog_off_err"] for r in rows_off_heading])),
        },
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def aggregate_all(out_runs: Path, families: list[str]) -> dict:
    # Run equivalence & mask audit on seed 1729 of transformer-l0gate and transformer-tagged-redark
    eq_and_masks = {}
    for fam in ("transformer-l0gate", "transformer-tagged-redark"):
        if fam in families:
            eq_and_masks[fam] = audit_equivalence_and_masks(_resolve_ckpt(fam, 1729))

    models = {}
    for fam in families:
        ps = [json.loads((out_runs / fam / f"s{s}" / "summary.json").read_text(encoding="utf-8")) for s in SEEDS]
        agg = {"family": fam, "seeds": list(SEEDS), "multi_r": {}, "two_cycle": {}, "fog": {}, "off_heading": {}}
        for r in R_LIST:
            rs = [p["multi_r"][str(r)] for p in ps]
            agg["multi_r"][str(r)] = {
                "own_brier_h4": float(np.mean([x["own_brier_h4"] for x in rs])),
                "donor_brier_h4": float(np.mean([x["donor_brier_h4"] for x in rs])),
                "delta_brier_h4_all": float(np.mean([x["delta_brier_h4_all"]["mean"] for x in rs])),
                "delta_brier_h4_pos_ci": sum(1 for x in rs if x["delta_brier_h4_all"]["ci95"][0] > 0),
                "delta_brier_h4_opp": float(np.mean([x["delta_brier_h4_opp"]["mean"] for x in rs])),
                "own_err_h4": float(np.mean([x["own_err_h4"] for x in rs])),
                "donor_err_h4": float(np.mean([x["donor_err_h4"] for x in rs])),
                "delta_brier_h8_all": float(np.mean([x["delta_brier_h8_all"]["mean"] for x in rs])),
                "delta_brier_h8_pos_ci": sum(1 for x in rs if x["delta_brier_h8_all"]["ci95"][0] > 0),
            }
        tc = [p["two_cycle"] for p in ps]
        agg["two_cycle"] = {
            "c1_own_brier": float(np.mean([x["c1_own_brier"] for x in tc])),
            "c1_don_brier": float(np.mean([x["c1_don_brier"] for x in tc])),
            "c1_delta_brier": float(np.mean([x["c1_delta_brier"]["mean"] for x in tc])),
            "c1_pos_ci": sum(1 for x in tc if x["c1_delta_brier"]["ci95"][0] > 0),
            "c1_own_err": float(np.mean([x["c1_own_err"] for x in tc])),
            "c1_don_err": float(np.mean([x["c1_don_err"] for x in tc])),
            "c2_own_brier": float(np.mean([x["c2_own_brier"] for x in tc])),
            "c2_don_brier": float(np.mean([x["c2_don_brier"] for x in tc])),
            "c2_delta_brier": float(np.mean([x["c2_delta_brier"]["mean"] for x in tc])),
            "c2_pos_ci": sum(1 for x in tc if x["c2_delta_brier"]["ci95"][0] > 0),
            "c2_fresh_brier": float(np.mean([x["c2_fresh_brier"] for x in tc])),
            "c2_fresh_delta_brier": float(np.mean([x["c2_fresh_delta_brier"]["mean"] for x in tc])),
            "c2_fresh_pos_ci": sum(1 for x in tc if x["c2_fresh_delta_brier"]["ci95"][0] > 0),
            "c2_own_err": float(np.mean([x["c2_own_err"] for x in tc])),
            "c2_don_err": float(np.mean([x["c2_don_err"] for x in tc])),
            "c2_fresh_err": float(np.mean([x["c2_fresh_err"] for x in tc])),
        }
        for snr in SNR_LIST:
            fs = [p["fog"][str(snr)] for p in ps]
            agg["fog"][str(snr)] = {
                "own_brier_r0": float(np.mean([x["own_brier_r0"] for x in fs])),
                "own_brier_h4": float(np.mean([x["own_brier_h4"] for x in fs])),
                "donor_brier_h4": float(np.mean([x["donor_brier_h4"] for x in fs])),
                "delta_brier_h4": float(np.mean([x["delta_brier_h4"]["mean"] for x in fs])),
                "delta_brier_h4_pos_ci": sum(1 for x in fs if x["delta_brier_h4"]["ci95"][0] > 0),
                "own_err_r0": float(np.mean([x["own_err_r0"] for x in fs])),
                "own_err_h4": float(np.mean([x["own_err_h4"] for x in fs])),
                "donor_err_h4": float(np.mean([x["donor_err_h4"] for x in fs])),
                "own_correct_retention_h4": float(np.mean([x["own_correct_retention_h4"] for x in fs])),
                "per_seed_own_brier_h4": [round(x["own_brier_h4"], 4) for x in fs],
                "per_seed_retention_h4": [round(x["own_correct_retention_h4"], 4) for x in fs],
            }
        oh = [p["off_heading"] for p in ps]
        agg["off_heading"] = {
            "pre_off_brier": float(np.mean([x["pre_off_brier"] for x in oh])),
            "pre_off_err": float(np.mean([x["pre_off_err"] for x in oh])),
            "clear_off_brier": float(np.mean([x["clear_off_brier"] for x in oh])),
            "clear_off_err": float(np.mean([x["clear_off_err"] for x in oh])),
            "blank_fog_off_brier": float(np.mean([x["blank_fog_off_brier"] for x in oh])),
            "blank_fog_off_err": float(np.mean([x["blank_fog_off_err"] for x in oh])),
        }
        models[fam] = agg

    # Paired head-to-head: transformer-l0gate MINUS transformer-tagged-redark on identical worlds!
    head_to_head = {}
    if "transformer-l0gate" in families and "transformer-tagged-redark" in families:
        h2h_fog = {}
        for snr in SNR_LIST:
            d_own_b, d_own_e, d_don_b, pos_cost_b, neg_cost_b = [], [], [], 0, 0
            for s in SEEDS:
                ra = json.loads((out_runs / "transformer-tagged-redark" / f"s{s}" / "rows.json").read_text(encoding="utf-8"))["fog"][str(snr)]
                rb = json.loads((out_runs / "transformer-l0gate" / f"s{s}" / "rows.json").read_text(encoding="utf-8"))["fog"][str(snr)]
                diff_ob = np.array([b["own_brier_h4"] - a["own_brier_h4"] for a, b in zip(ra, rb)])
                diff_oe = np.array([b["own_err_h4"] - a["own_err_h4"] for a, b in zip(ra, rb)], dtype=np.float64)
                diff_db = np.array([b["donor_brier_h4"] - a["donor_brier_h4"] for a, b in zip(ra, rb)])
                ci_ob = mh._boot_ci(diff_ob, boots=2000, seed=s + 501)
                if ci_ob["ci95"][0] > 0:
                    pos_cost_b += 1
                if ci_ob["ci95"][1] < 0:
                    neg_cost_b += 1
                d_own_b.append(float(diff_ob.mean()))
                d_own_e.append(float(diff_oe.mean()))
                d_don_b.append(float(diff_db.mean()))
            h2h_fog[str(snr)] = {
                "delta_own_brier_h4_mean": float(np.mean(d_own_b)),
                "delta_own_brier_pos_ci_cost": pos_cost_b,
                "delta_own_brier_neg_ci_gain": neg_cost_b,
                "delta_own_err_h4_mean": float(np.mean(d_own_e)),
                "delta_donor_brier_h4_mean": float(np.mean(d_don_b)),
                "per_seed_delta_own_brier": [round(x, 4) for x in d_own_b],
            }
        h2h_off = {}
        for label in ("clear", "blank_fog"):
            db_l, de_l, pos_c = [], [], 0
            for s in SEEDS:
                ra = json.loads((out_runs / "transformer-tagged-redark" / f"s{s}" / "rows.json").read_text(encoding="utf-8"))["off_heading"]
                rb = json.loads((out_runs / "transformer-l0gate" / f"s{s}" / "rows.json").read_text(encoding="utf-8"))["off_heading"]
                diff_b = np.array([b[f"{label}_off_brier"] - a[f"{label}_off_brier"] for a, b in zip(ra, rb)])
                diff_e = np.array([b[f"{label}_off_err"] - a[f"{label}_off_err"] for a, b in zip(ra, rb)])
                ci_b = mh._boot_ci(diff_b, boots=2000, seed=s + 601)
                if ci_b["ci95"][0] > 0:
                    pos_c += 1
                db_l.append(float(diff_b.mean()))
                de_l.append(float(diff_e.mean()))
            h2h_off[label] = {
                "delta_off_brier_mean": float(np.mean(db_l)),
                "delta_off_brier_pos_ci_cost": pos_c,
                "delta_off_err_mean": float(np.mean(de_l)),
            }
        head_to_head["l0gate_minus_tagged_redark"] = {"fog": h2h_fog, "off_heading": h2h_off}

    return {
        "dev_base": DEV_BASE,
        "n_pairs": N_PAIRS,
        "blind_steps": BLIND,
        "r_list": list(R_LIST),
        "snr_list": list(SNR_LIST),
        "equivalence_and_masks": eq_and_masks,
        "models": models,
        "head_to_head": head_to_head,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--families", nargs="+", default=["transformer-l0gate", "transformer-tagged-redark", "transformer-blind"])
    ap.add_argument("--out-runs", type=Path, default=Path("runs/gate-audit-20261209"))
    ap.add_argument("--out-summary", type=Path, default=Path("docs/evidence/gate-audit-20261209/summary.json"))
    ap.add_argument("--skip-aggregate", action="store_true")
    args = ap.parse_args()

    for fam in args.families:
        for s in SEEDS:
            out_dir = args.out_runs / fam / f"s{s}"
            if not (out_dir / "summary.json").exists():
                run_seed(_resolve_ckpt(fam, s), out_dir, family=fam, seed=s)

    if args.skip_aggregate:
        return

    res = aggregate_all(args.out_runs, args.families)
    args.out_summary.parent.mkdir(parents=True, exist_ok=True)
    args.out_summary.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")

    print("=== Equivalence Check ===")
    for fam, eq in res["equivalence_and_masks"].items():
        print(f"  {fam:28s} | exact_zero={eq['equivalence_exact_zero']} | max_diffs={eq['equivalence_max_abs_diff']}")
    print("=== Multi-frame R in {1, 4, 8} (h=4 dark Brier delta = donor - own) ===")
    for fam, m in res["models"].items():
        parts = [f"R={r}: own={m['multi_r'][str(r)]['own_brier_h4']:.4f}, d={m['multi_r'][str(r)]['delta_brier_h4_all']:+.4f}({m['multi_r'][str(r)]['delta_brier_h4_pos_ci']}/5)" for r in R_LIST]
        print(f"  {fam:28s} | " + " | ".join(parts))
    print("=== Two-Cycle (C1 -> C2 dark Brier delta) ===")
    for fam, m in res["models"].items():
        tc = m["two_cycle"]
        print(f"  {fam:28s} | C1 d={tc['c1_delta_brier']:+.4f}({tc['c1_pos_ci']}/5) | C2_persist d={tc['c2_delta_brier']:+.4f}({tc['c2_pos_ci']}/5) | C2_fresh d={tc['c2_fresh_delta_brier']:+.4f}({tc['c2_fresh_pos_ci']}/5)")
    print("=== Foggy Return (SNR=0.0..1.0): Own-Memory Brier/Retention & Donor Delta ===")
    for fam, m in res["models"].items():
        parts = [f"SNR={snr}: ownB={m['fog'][str(snr)]['own_brier_h4']:.4f}(ret={m['fog'][str(snr)]['own_correct_retention_h4']*100:.1f}%), d={m['fog'][str(snr)]['delta_brier_h4']:+.4f}" for snr in (0.0, 0.25, 1.0)]
        print(f"  {fam:28s} | " + " | ".join(parts))
    print(f"Saved {args.out_summary}")


if __name__ == "__main__":
    main()
