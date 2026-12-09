"""Round 2 pre-design diagnostics on fresh development split dev27 (1995000..1995199).

Measures two foundational questions before designing or training the Round 2 architecture:
  1. Intrinsic sensory-informativeness signals (zero simulator access, zero SNR labels) across
     SNR in {0.0, 0.10, 0.25, 0.50, 1.00}, stratified by close-wall (truth=1) vs open-corridor
     (truth=0) so we detect any false-fog failures on close uniform walls.
  2. Layer-0-only vs All-Layer (L0+L1) pre-recontact masking (preserving positional embeddings)
     vs kv_flush on executed closed-loop navigation (all pairs, conflicting, AND concordant!)
     on fresh dev27 pairs, explaining and testing a fix for the Cohort A/B Layer-1 drop.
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
from afterimage.environment import Action
from afterimage.model import WorldModel, observation_tensor
from afterimage.provenance import ProvenanceAgent, transformer_transition_masked
from afterimage.training import checkpoint
from scripts.audit_native_l0gate import fog_frame
from scripts.executed_navigation_assay import T_EXEC, _resolve_ckpt, run_closed_loop_episode
from scripts.freeze_final import COHORTS, DEV_RANGES, N as FINAL_N, fps

DEV27_BASE = 1_995_000
DEV27_COUNT = 200  # 100 disjoint pairs
BLIND = 12


def check_dev27_disjoint() -> None:
    d27 = set(fps(DEV27_BASE, DEV27_COUNT).values())
    assert len(d27) == DEV27_COUNT, "dev27 has duplicate maps"
    for name, (start, cnt) in DEV_RANGES.items():
        overlap = d27 & set(fps(start, cnt).values())
        assert not overlap, f"dev27 overlaps {name}"
    for k, start in COHORTS.items():
        overlap = d27 & set(fps(start, FINAL_N).values())
        assert not overlap, f"dev27 overlaps final cohort {k}"


def frame_signals(frame_u8: np.ndarray, model: WorldModel, device) -> dict[str, float]:
    """Compute candidate simulator-free sensory informativeness signals from one RGB frame."""
    x = frame_u8.astype(np.float32) / 255.0
    rgb_std = float(np.std(x))
    dy = np.abs(x[1:, :, :] - x[:-1, :, :]).mean()
    dx = np.abs(x[:, 1:, :] - x[:, :-1, :]).mean()
    grad_l1 = float(0.5 * (dx + dy))
    row_std = float(np.std(x.mean(axis=1)))
    obs_t = observation_tensor(frame_u8[None], device)
    gray_t = torch.full_like(obs_t, 128.0 / 255.0)
    with torch.inference_mode():
        code = model.encoder(obs_t)
        gray_code = model.encoder(gray_t)
        enc_dist_gray = float((code - gray_code).norm(dim=-1).item())
        enc_std = float(code.std(dim=-1).item())
    return {
        "rgb_std": rgb_std,
        "grad_l1": grad_l1,
        "row_std": row_std,
        "enc_dist_gray": enc_dist_gray,
        "enc_std": enc_std,
    }


def run_snr_signal_audit() -> dict:
    ckpt = _resolve_ckpt("transformer-l0gate", 1729)
    model, snap = checkpoint(ckpt, "cpu")
    shape = tuple(snap["config"]["model"]["shape"])
    snrs = [0.0, 0.10, 0.25, 0.50, 1.00]
    by_snr: dict[str, dict[str, list[float]]] = {
        f"{s:.2f}": {k: [] for k in ("rgb_std", "grad_l1", "row_std", "enc_dist_gray", "enc_std", "truth")}
        for s in snrs
    }
    for i in range(100):
        w_seed = DEV27_BASE + 2 * i
        ag, ev, _, _, _ = mh._run_prefix(model, w_seed, w_seed, blind=BLIND, shape=shape)
        truth = int(ev.wall_ahead())
        frame = ev.world.observe()
        for s in snrs:
            f_u8 = fog_frame(frame, s)
            sig = frame_signals(f_u8, model, ag.state.latent.device)
            bucket = by_snr[f"{s:.2f}"]
            for k, v in sig.items():
                bucket[k].append(v)
            bucket["truth"].append(truth)

    summary = {}
    for sk, bucket in by_snr.items():
        truth = np.array(bucket["truth"])
        row = {}
        for k in ("rgb_std", "grad_l1", "row_std", "enc_dist_gray", "enc_std"):
            arr = np.array(bucket[k])
            w_arr = arr[truth == 1]
            o_arr = arr[truth == 0]
            row[k] = {
                "all_min": round(float(arr.min()), 5),
                "all_p05": round(float(np.percentile(arr, 5)), 5),
                "all_med": round(float(np.median(arr)), 5),
                "all_p95": round(float(np.percentile(arr, 95)), 5),
                "all_max": round(float(arr.max()), 5),
                "wall_min": round(float(w_arr.min()), 5),
                "wall_med": round(float(np.median(w_arr)), 5),
                "open_min": round(float(o_arr.min()), 5),
                "open_med": round(float(np.median(o_arr)), 5),
            }
        summary[sk] = row
    return summary


class AllLayerMaskAgent(ProvenanceAgent):
    """Test-time pre-recontact mask preserving positional embeddings on chosen layers (transition-only)."""

    def __init__(self, agent: c.Agent, *, mask_layers: set[int] | None, ctx_imagined=None, ctx_stale=None):
        super().__init__(agent, policy="l0_flush", ctx_imagined=ctx_imagined, ctx_stale=ctx_stale)
        self._custom_mask_layers = mask_layers
        self._last_was_obs = False

    def clone(self) -> "AllLayerMaskAgent":
        cl = AllLayerMaskAgent(
            copy.deepcopy(self.agent),
            mask_layers=None if self._custom_mask_layers is None else set(self._custom_mask_layers),
            ctx_imagined=list(self.ctx_imagined),
            ctx_stale=list(self.ctx_stale),
        )
        cl._last_was_obs = self._last_was_obs
        return cl

    def see(self, obs: c.Observation) -> None:
        self.agent.see(obs)
        if self.model.kind == "transformer" and self.agent.state is not None:
            if any(self.ctx_imagined) and not self._last_was_obs:
                self.ctx_stale = [True] * len(self.ctx_stale)
        self._last_was_obs = True

    def imagine(self, action: int | Action) -> None:
        act = Action(action)
        self.agent.ledger.act(act)
        was_obs = bool(self.agent.state.observed)
        new_im, new_st = self._next_masks(was_obs)
        device = self.agent.state.latent.device
        act_t = torch.tensor([int(act)], device=device, dtype=torch.long)
        mask_t = torch.tensor(new_st, device=device, dtype=torch.bool)
        with torch.inference_mode():
            self.agent.state = transformer_transition_masked(
                self.model, self.agent.state, act_t, mask_t, mask_layers=self._custom_mask_layers
            )
        self.ctx_imagined = new_im
        self.ctx_stale = new_st
        self._last_was_obs = False
        self.agent.trace.append(("imagine", int(act)))


def run_layer_nav_diagnostic() -> dict:
    """Compare l0_only vs all_layers (L0+L1) vs kv_flush on dev27 executed navigation (5 seeds x 100 pairs)."""
    torch.set_num_threads(1)
    seeds = [1729, 1730, 1731, 1732, 1733]
    probe_seeds = list(range(c.SPLITS["probe_train"], c.SPLITS["probe_train"] + 150))
    configs = [
        ("transformer-blind", "l0_only", {0}),
        ("transformer-blind", "all_layers", None),
        ("transformer-blind", "kv_flush", "kv_flush"),
        ("transformer-l0gate", "native_l0", "native"),
        ("transformer-l0gate", "all_layers", None),
        ("transformer-l0gate", "kv_flush", "kv_flush"),
    ]
    results = {}
    for fam, label, mode in configs:
        per_seed = []
        for s in seeds:
            ckpt = _resolve_ckpt(fam, s)
            model, snap = checkpoint(ckpt, "cpu")
            shape = tuple(snap["config"]["model"]["shape"])
            h_dim = model.hidden
            _, latent_probe, _ = dr.fit_dark_readouts(model, probe_seeds, blind=BLIND, shape=shape)
            lat_policy = lambda ag: float(latent_probe(ag.features()[h_dim:]))
            rows = []
            for idx in range(100):
                s_target = DEV27_BASE + 2 * idx
                s_donor = DEV27_BASE + 2 * idx + 1
                ag_own, ev_target, obs_a, dream_a, step0 = mh._run_prefix(model, s_target, s_target, blind=BLIND, shape=shape)
                ag_donor, _, obs_d, dream_d, _ = mh._run_prefix(model, s_donor, s_target, blind=BLIND, shape=shape)
                assert obs_a == obs_d and dream_a == dream_d
                truth_0 = int(ev_target.wall_ahead())
                p_donor_pre = float(latent_probe(ag_donor.features()[h_dim:]))
                opp_dream = int(int(p_donor_pre > 0.5) != truth_0)
                obs = c.Observation(ev_target.world.observe(), step0 + 1)

                for cond_name, src_ag in (("own", ag_own), ("donor", ag_donor)):
                    if mode == "native":
                        pa = ProvenanceAgent.from_blind_prefix(ag_own, policy="standard")
                    elif mode == "kv_flush":
                        pa = ProvenanceAgent.from_blind_prefix(ag_own, policy="kv_flush")
                    else:
                        base_pa = ProvenanceAgent.from_blind_prefix(ag_own, policy="l0_flush")
                        pa = AllLayerMaskAgent(
                            base_pa.agent,
                            mask_layers=mode,
                            ctx_imagined=base_pa.ctx_imagined,
                            ctx_stale=base_pa.ctx_stale,
                        )
                    pa.state = copy.deepcopy(src_ag.state)
                    pa.agent.persistence = 0.0
                    pa.see(obs)
                    _, metrics = run_closed_loop_episode(pa, ev_target.world, policy_fn=lat_policy, t_exec=T_EXEC)
                    rows.append({
                        "pair_idx": idx,
                        "condition": cond_name,
                        "truth_0": truth_0,
                        "opp_dream": opp_dream,
                        "net_success": int(metrics["net_success"]),
                        "collision_any": int(metrics["collision_any"]),
                        "open_corridor_passage": int(metrics["open_corridor_passage"]),
                    })

            def _rate(subset_fn, cond):
                xs = [r["net_success"] for r in rows if r["condition"] == cond and subset_fn(r)]
                return float(np.mean(xs)) if xs else float("nan")

            per_seed.append({
                "seed": s,
                "all_own": _rate(lambda r: True, "own"),
                "all_don": _rate(lambda r: True, "donor"),
                "opp_own": _rate(lambda r: r["opp_dream"] == 1, "own"),
                "opp_don": _rate(lambda r: r["opp_dream"] == 1, "donor"),
                "same_own": _rate(lambda r: r["opp_dream"] == 0, "own"),
                "same_don": _rate(lambda r: r["opp_dream"] == 0, "donor"),
            })
        key = f"{fam}__{label}"
        results[key] = {
            "all_own": round(float(np.mean([x["all_own"] for x in per_seed])) * 100, 2),
            "all_don": round(float(np.mean([x["all_don"] for x in per_seed])) * 100, 2),
            "all_delta_pp": round(float(np.mean([x["all_don"] - x["all_own"] for x in per_seed])) * 100, 2),
            "opp_own": round(float(np.mean([x["opp_own"] for x in per_seed])) * 100, 2),
            "opp_don": round(float(np.mean([x["opp_don"] for x in per_seed])) * 100, 2),
            "opp_delta_pp": round(float(np.mean([x["opp_don"] - x["opp_own"] for x in per_seed])) * 100, 2),
            "same_own": round(float(np.mean([x["same_own"] for x in per_seed])) * 100, 2),
            "same_don": round(float(np.mean([x["same_don"] for x in per_seed])) * 100, 2),
            "same_delta_pp": round(float(np.mean([x["same_don"] - x["same_own"] for x in per_seed])) * 100, 2),
            "per_seed": per_seed,
        }
        r = results[key]
        print(
            f"{key:32s} | ALL {r['all_own']:.1f}%->{r['all_don']:.1f}% ({r['all_delta_pp']:+.1f}pp) "
            f"| OPP {r['opp_own']:.1f}%->{r['opp_don']:.1f}% ({r['opp_delta_pp']:+.1f}pp) "
            f"| SAME {r['same_own']:.1f}%->{r['same_don']:.1f}% ({r['same_delta_pp']:+.1f}pp)",
            flush=True,
        )
    return results


def main() -> None:
    check_dev27_disjoint()
    print("dev27 (1995000..1995199) verified 100% map-fingerprint disjoint from all 33 dev splits and Cohorts A & B.", flush=True)
    snr = run_snr_signal_audit()
    print("\n=== SNR Intrinsic Signal Separation (100 dev27 worlds) ===", flush=True)
    for sk, row in snr.items():
        print(
            f"SNR={sk} | rgb_std=[{row['rgb_std']['all_min']:.4f}..{row['rgb_std']['all_max']:.4f}] (med {row['rgb_std']['all_med']:.4f}, wall_min {row['rgb_std']['wall_min']:.4f}) "
            f"| grad_l1=[{row['grad_l1']['all_min']:.4f}..{row['grad_l1']['all_max']:.4f}] (med {row['grad_l1']['all_med']:.4f}) "
            f"| enc_dist_gray=[{row['enc_dist_gray']['all_min']:.3f}..{row['enc_dist_gray']['all_max']:.3f}] (med {row['enc_dist_gray']['all_med']:.3f})",
            flush=True,
        )
    print("\n=== Layer-0-Only vs All-Layer Masking on dev27 Executed Navigation (5 seeds x 100 pairs) ===", flush=True)
    nav = run_layer_nav_diagnostic()
    out = Path("runs/round2-diag-dev27")
    out.mkdir(parents=True, exist_ok=True)
    (out / "diagnostics.json").write_text(json.dumps({"snr_signals": snr, "layer_nav": nav}, indent=2), encoding="utf-8")
    print(f"\nSaved {out / 'diagnostics.json'}", flush=True)


if __name__ == "__main__":
    main()
