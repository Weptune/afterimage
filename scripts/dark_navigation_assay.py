"""Closed-Loop Embodied Dark-Navigation & Wall-Collision Assay (dev22_dark_navigation).

Evaluates downstream physical decision failures caused by unedited latent afterimages on
100 fresh independent disjoint world pairs (dev22 = 1990000..1990199, zero synthetic edits,
persistence = 0.0).

After a blind gap (B=12), direct real recontact (R=1), and h=2 dark steps, the agent must
choose FORWARD (proceed down corridor) vs TURN (avoid wall ahead) using:
  1. Latent-belief policy: FORWARD iff p_wall < 0.5
  2. Probe-free pixel-only policy: logistic wall detector fitted strictly on REAL simulator
     center-cone RGB frames (probe_train), applied directly to the model's decoded RGB image!

Scored physical outcomes in the true simulator:
  - Wall collision rate:    chose FORWARD when true wall == 1 (crashes into solid wall)
  - False avoidance rate:   chose TURN when true wall == 0 (swerves around ghost wall)
  - Total decision error:   fraction of wrong navigation actions (collisions + false avoidances)
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch

from afterimage import contamination as c
from afterimage import dark_reemergence as dr
from afterimage import matched_history as mh
from afterimage.environment import Action, build_map, fingerprint
from afterimage.provenance import ProvenanceAgent
from afterimage.training import checkpoint

SEEDS = (1729, 1730, 1731, 1732, 1733)
DEV_BASE = 1_990_000
N_PAIRS = 100
BLIND = 12
HORIZONS = (0, 2, 4)


def _center_rgb_features(frame_u8_or_f32: np.ndarray) -> np.ndarray:
    """Compact spatial RGB summary of the center forward cone (downsampled 6x8 RGB = 144 dims)."""
    arr = frame_u8_or_f32.astype(np.float64)
    if arr.max() > 1.5:
        arr = arr / 255.0
    h, w, _ = arr.shape
    c0, c1 = w // 3, (2 * w) // 3
    patch = arr[h // 4 : (3 * h) // 4, c0:c1, :]  # (24, 21, 3)
    # 4x4 grid average -> 48 RGB features, invariant to fine noise
    ys = np.array_split(patch, 4, axis=0)
    feats = []
    for yb in ys:
        for xb in np.array_split(yb, 4, axis=1):
            feats.append(xb.mean(axis=(0, 1)))
    return np.concatenate(feats, axis=0)


def _fit_real_pixel_wall_classifier(probe_seeds: list[int], shape: tuple[int, int]):
    """Fit a probe-free visual wall classifier ONLY on ground-truth simulator frames."""
    xs, ys = [], []
    for s in probe_seeds:
        ev = c.Evaluator(s, shape=shape)
        obs_acts, dream_acts = c.action_plan(np.random.default_rng(s * 7), BLIND)
        for a in obs_acts + dream_acts:
            ev.world.advance(a)
        xs.append(_center_rgb_features(ev.world.observe()))
        ys.append(int(ev.wall_ahead()))
    return c.fit_probe(xs, ys, steps=400, l2=0.5)


def _decode_rgb(model, state) -> np.ndarray:
    with torch.inference_mode():
        return model.decode(state)[0].permute(1, 2, 0).cpu().numpy().astype(np.float64)


def _decision_metrics(preds: np.ndarray, truths: np.ndarray) -> dict[str, float]:
    """preds: 1 = predict wall (TURN), 0 = predict open (FORWARD)."""
    wall_mask = truths == 1
    open_mask = truths == 0
    collision = float(np.mean(preds[wall_mask] == 0)) if wall_mask.any() else 0.0
    ghost_swerve = float(np.mean(preds[open_mask] == 1)) if open_mask.any() else 0.0
    err = float(np.mean(preds != truths))
    return {"error_rate": err, "collision_rate": collision, "ghost_swerve_rate": ghost_swerve}


def eval_family(family: str, ckpt_template: str, policy: str = "standard",
                pixel_clf=None) -> dict:
    torch.set_num_threads(1)
    probe_seeds = list(range(c.SPLITS["probe_train"], c.SPLITS["probe_train"] + 150))
    pair_seeds = [(DEV_BASE + 2 * i, DEV_BASE + 2 * i + 1) for i in range(N_PAIRS)]
    fp_probe = {fingerprint(build_map(s)[0]) for s in probe_seeds}
    fp_eval = {fingerprint(build_map(s)[0]) for pair in pair_seeds for s in pair}
    assert len(fp_eval) == 2 * N_PAIRS and not (fp_probe & fp_eval)

    per_seed = {}
    for seed in SEEDS:
        ckpt = Path(ckpt_template.format(seed=seed))
        model, snap = checkpoint(ckpt, "cpu")
        shape = tuple(snap["config"]["model"]["shape"])
        h_dim = model.hidden
        if pixel_clf is None:
            pixel_clf = _fit_real_pixel_wall_classifier(probe_seeds, shape)
        _, latent_probe, _ = dr.fit_dark_readouts(model, probe_seeds, blind=BLIND, shape=shape)

        by_h = {h: [] for h in HORIZONS}
        for s_target, s_donor in pair_seeds:
            ag_own, ev_target, obs_a, dream_a, step0 = mh._run_prefix(model, s_target, s_target, blind=BLIND, shape=shape)
            ag_donor, _, obs_d, dream_d, _ = mh._run_prefix(model, s_donor, s_target, blind=BLIND, shape=shape)
            assert obs_a == obs_d and dream_a == dream_d

            truth_0 = int(ev_target.wall_ahead())
            p_donor_pre = float(latent_probe(ag_donor.features()[h_dim:]))
            obs = c.Observation(ev_target.world.observe(), step0 + 1)

            use_pol = policy if model.kind == "transformer" else "standard"
            pa_own = ProvenanceAgent.from_blind_prefix(ag_own, policy=use_pol)
            pa_swap = ProvenanceAgent.from_blind_prefix(ag_own, policy=use_pol)
            pa_swap.state = copy.deepcopy(ag_donor.state)
            pa_own.agent.persistence = 0.0
            pa_swap.agent.persistence = 0.0
            pa_own.see(obs)
            pa_swap.see(obs)

            for h in range(0, max(HORIZONS) + 1):
                if h > 0:
                    pa_own.imagine(Action.WAIT)
                    pa_swap.imagine(Action.WAIT)
                if h not in by_h:
                    continue
                p_own_lat = float(latent_probe(pa_own.features()[h_dim:]))
                p_swap_lat = float(latent_probe(pa_swap.features()[h_dim:]))
                p_own_pix = float(pixel_clf(_center_rgb_features(_decode_rgb(model, pa_own.state))))
                p_swap_pix = float(pixel_clf(_center_rgb_features(_decode_rgb(model, pa_swap.state))))
                by_h[h].append({
                    "truth": truth_0,
                    "opp": int(p_donor_pre > 0.5) != truth_0,
                    "own_lat": int(p_own_lat > 0.5),
                    "swap_lat": int(p_swap_lat > 0.5),
                    "own_pix": int(p_own_pix > 0.5),
                    "swap_pix": int(p_swap_pix > 0.5),
                })

        seed_out = {}
        for h in HORIZONS:
            rows = by_h[h]
            opp_rows = [r for r in rows if r["opp"]]
            out_h = {}
            for stratum_name, sub in (("all", rows), ("opp_dream", opp_rows)):
                truths = np.array([r["truth"] for r in sub])
                st_res = {}
                for mode in ("lat", "pix"):
                    own_p = np.array([r[f"own_{mode}"] for r in sub])
                    swap_p = np.array([r[f"swap_{mode}"] for r in sub])
                    m_own = _decision_metrics(own_p, truths)
                    m_swap = _decision_metrics(swap_p, truths)
                    diff_err = (swap_p != truths).astype(np.float64) - (own_p != truths).astype(np.float64)
                    st_res[mode] = {
                        "own": m_own,
                        "swap": m_swap,
                        "delta_error": mh._boot_ci(diff_err, boots=2000, seed=1729 + 19 * h),
                    }
                out_h[stratum_name] = st_res
            seed_out[str(h)] = out_h
        per_seed[str(seed)] = seed_out

    agg = {"family": family, "policy": policy, "dev_base": DEV_BASE, "n_pairs": N_PAIRS, "horizons": {}, "per_seed": per_seed}
    print(f"=== Embodied Dark-Navigation Failure: {family} ({policy}, 5 seeds, dev22 n=100) ===")
    for h in HORIZONS:
        hs = str(h)
        agg["horizons"][hs] = {}
        for stratum in ("all", "opp_dream"):
            agg["horizons"][hs][stratum] = {}
            for mode in ("lat", "pix"):
                bs = [per_seed[str(s)][hs][stratum][mode] for s in SEEDS]
                agg["horizons"][hs][stratum][mode] = {
                    "own_error": float(np.mean([b["own"]["error_rate"] for b in bs])),
                    "swap_error": float(np.mean([b["swap"]["error_rate"] for b in bs])),
                    "delta_error": float(np.mean([b["delta_error"]["mean"] for b in bs])),
                    "delta_error_pos_ci": sum(1 for b in bs if b["delta_error"]["ci95"][0] > 0),
                    "own_collision": float(np.mean([b["own"]["collision_rate"] for b in bs])),
                    "swap_collision": float(np.mean([b["swap"]["collision_rate"] for b in bs])),
                    "own_ghost_swerve": float(np.mean([b["own"]["ghost_swerve_rate"] for b in bs])),
                    "swap_ghost_swerve": float(np.mean([b["swap"]["ghost_swerve_rate"] for b in bs])),
                }
        opp_lat = agg["horizons"][hs]["opp_dream"]["lat"]
        opp_pix = agg["horizons"][hs]["opp_dream"]["pix"]
        print(
            f"  h={h} opp | LAT err: {opp_lat['own_error']*100:4.1f}%->{opp_lat['swap_error']*100:4.1f}% "
            f"(+{opp_lat['delta_error']*100:4.1f}pp, {opp_lat['delta_error_pos_ci']}/5; coll {opp_lat['swap_collision']*100:4.1f}%, ghost {opp_lat['swap_ghost_swerve']*100:4.1f}%) "
            f"| PIX(probe-free) err: {opp_pix['own_error']*100:4.1f}%->{opp_pix['swap_error']*100:4.1f}% "
            f"(+{opp_pix['delta_error']*100:4.1f}pp, {opp_pix['delta_error_pos_ci']}/5)"
        )
    return agg


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--specs", nargs="+", default=[
        "blind-gru:standard",
        "transformer-blind:standard",
        "transformer-tagged:standard",
        "transformer-tagged-redark:standard",
        "transformer-blind:kv_flush",
        "transformer-tagged-redark:kv_flush",
    ])
    ap.add_argument("--out", type=Path, default=Path("docs/evidence/arch-compare-20261208/dark-navigation-dev22.json"))
    args = ap.parse_args()

    out = json.loads(args.out.read_text(encoding="utf-8")) if args.out.exists() else {}
    probe_seeds = list(range(c.SPLITS["probe_train"], c.SPLITS["probe_train"] + 150))
    pixel_clf = _fit_real_pixel_wall_classifier(probe_seeds, (48, 64))

    for spec in args.specs:
        fam, pol = spec.split(":")
        key = fam if pol == "standard" else f"{fam}-{pol}"
        cand1 = Path(f"runs/{fam}-20261208/s1729/sequence/step-003000.pt")
        tmpl = (
            f"runs/{fam}-20261208/s{{seed}}/sequence/step-003000.pt"
            if cand1.exists()
            else f"runs/{fam}-20261208/s{{seed}}/step-003000.pt"
        )
        out[key] = eval_family(fam, tmpl, policy=pol, pixel_clf=pixel_clf)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
