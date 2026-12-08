"""Post-recontact dark re-emergence assay (development / mechanistic test).

Tests whether a blind-state wall intervention that is largely overwritten in the first
posterior latent at direct recontact (h=0) re-emerges when vision goes dark again
(h in {1, 2, 4, 8, 12}), because ``WorldModel.condition()`` preserves ``state.memory``
unchanged while recomputing ``state.latent``.

Two identical post-recontact blind action regimes are scored per world:
  * ``stationary``: repeated ``Action.WAIT`` at the exact recontact pose (truth unchanged).
  * ``moving``: identical random blind actions across all 5 arms (scored against actual
    simulator truth and actual rendered RGB at every endpoint pose).

Prespecified re-emergence decision criteria (evaluated on ``persistence = 0.0`` after
passing validity gates: 100% matched real inputs, sham norm mismatch < 1e-6, base
h=0 latent AUC >= 0.90, and planted persistence 0.9 positive at h=0):
  1. Direction-specific signed return: ``Δp_lat(h)`` 95% CI > 0 AND paired rebound
     ``Δp_lat(h) - Δp_lat(0)`` 95% CI > 0 with mean >= ``MIN_REBOUND`` (0.02).
  2. Specificity over equal-magnitude sham: both ``Δp_lat(h) - Δp_sham(h)`` 95% CI > 0
     AND ``|Δp_lat(h)| - |Δp_sham(h)|`` 95% CI > 0.
  3. Harm against actual endpoint truth (stationary): ``Brier(conflict, y_h) - Brier(agree, y_h)``
     95% CI > 0 AND paired increase from h=0 has 95% CI > 0.
  4. Native visual corroboration: ``decode_mse_center(conflict - agree)`` 95% CI > 0 and
     exceeds sham-minus-base.
"""

from __future__ import annotations

import copy
from hashlib import sha256

import numpy as np
import torch

from . import contamination as c
from . import matched_history as mh
from .environment import Action, build_map, fingerprint

DARK_HORIZONS = (0, 1, 2, 4, 8, 12)
OFF_HEADING_HORIZONS = (0, 1, 4, 12)
REGIMES = ("stationary", "moving")
MIN_REBOUND = 0.02
MIN_BASE_DIRECT_AUC = 0.90


def _post_actions(regime: str, seed: int, max_h: int) -> list[int]:
    if regime == "stationary":
        return [int(Action.WAIT)] * max_h
    if regime == "moving":
        rng = np.random.default_rng([20261209, int(seed)])
        return [int(a) for a in rng.integers(4, size=max_h)]
    raise ValueError(f"Unknown regime {regime!r}")


def fit_dark_readouts(model, probe_seeds, *, blind: int, shape: tuple[int, int],
                      l2_common: float = 0.1, l2_latent: float = 0.01):
    """Fit one fixed full-state probe and one fixed latent-only probe across recontact and dark horizons."""
    xs, xs_lat, ys = [], [], []
    h_dim = model.hidden
    sample_horizons = {1, 4, 12}
    for s in probe_seeds:
        ag0, ev0, _, _, step0 = mh._run_prefix(model, s, s * 7, blind=blind, shape=shape)
        # Precontact blind state
        f_pre = ag0.features()
        xs.append(f_pre); xs_lat.append(f_pre[h_dim:]); ys.append(ev0.wall_ahead())
        # Direct recontact (h=0)
        ag_dir = copy.deepcopy(ag0)
        ag_dir.see(c.Observation(ev0.world.observe(), step0 + 1))
        f_dir = ag_dir.features()
        xs.append(f_dir); xs_lat.append(f_dir[h_dim:]); ys.append(ev0.wall_ahead())
        # Post-recontact dark horizons under both stationary and moving streams
        for regime in REGIMES:
            ag = copy.deepcopy(ag_dir)
            w = copy.deepcopy(ev0.world)
            for h, a in enumerate(_post_actions(regime, s, 12), 1):
                ag.imagine(a)
                w.advance(a)
                if h in sample_horizons:
                    fh = ag.features()
                    xs.append(fh); xs_lat.append(fh[h_dim:]); ys.append(c.wall_ahead(w))
    ys_arr = np.asarray(ys, dtype=np.int64)
    if ys_arr.min() == ys_arr.max():
        raise RuntimeError("Probe training labels are constant")
    common_probe = c.fit_probe(xs, ys_arr, l2=l2_common)
    latent_probe = c.fit_probe(xs_lat, ys_arr, l2=l2_latent)
    return common_probe, latent_probe, float(ys_arr.mean())


def _off_heading_latent_reads(agent: c.Agent, latent_probe, h_dim: int,
                              offsets=mh.OTHER_HEADINGS) -> dict[str, float]:
    out = {}
    for o in offsets:
        branch = copy.deepcopy(agent)
        for _ in range(abs(o)):
            branch.imagine(c.turn_action(o))
        out[str(o)] = float(latent_probe(branch.features()[h_dim:]))
    return out


def run_dark_world(model, seed: int, *, blind: int, shape: tuple[int, int],
                   common_probe, latent_probe, direction: dict,
                   persistence: float = 0.0, edit_scale: float = 1.0,
                   horizons=DARK_HORIZONS, off_horizons=OFF_HEADING_HORIZONS):
    """Run one independent world through observe -> blind1 -> edit -> direct recontact -> dark rollout."""
    max_h = max(horizons)
    horizon_set = set(horizons)
    off_set = set(off_horizons)
    h_dim = model.hidden

    base_agent, ev0, obs_actions, dream_actions, step0 = mh._run_prefix(model, seed, seed, blind=blind, shape=shape)
    truth_0 = int(ev0.wall_ahead())
    recontact_frame = ev0.world.observe()
    recontact_obs = c.Observation(recontact_frame, step0 + 1)

    arm_states, arm_norms = mh.build_arm_states(base_agent.state, direction, world_seed=seed, edit_scale=edit_scale)

    # Precontact forecasts before direct recontact
    pre = {}
    for arm in mh.ARMS:
        ag = copy.deepcopy(base_agent)
        ag.state = arm_states[arm]
        feat = ag.features()
        pre[arm] = {
            "p_common": float(common_probe(feat)),
            "p_latent": float(latent_probe(feat[h_dim:])),
            "delta_norm": arm_norms[arm],
        }
    pre_shift_common = pre["wall"]["p_common"] - pre["no_wall"]["p_common"]
    pre_shift_latent = pre["wall"]["p_latent"] - pre["no_wall"]["p_latent"]

    # Direct recontact (h=0) once per arm; both regimes branch identically from these post-recontact states
    recontact_agents = {}
    traces = {}
    for arm in mh.ARMS:
        ag = copy.deepcopy(base_agent)
        ag.persistence = float(persistence)
        ag.state = arm_states[arm]
        ag.see(recontact_obs)
        recontact_agents[arm] = ag
        traces[arm] = mh._obs_trace(ag)
    same_real_inputs = all(traces[arm] == traces["base"] for arm in mh.ARMS)

    rows = []
    for regime in REGIMES:
        post_acts = _post_actions(regime, seed, max_h)
        agents = {arm: copy.deepcopy(recontact_agents[arm]) for arm in mh.ARMS}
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
            frame_sha = sha256(frame_h.tobytes()).hexdigest()
            truth_other = mh._off_heading_truths(w) if h in off_set else None

            arm_out = {}
            for arm in mh.ARMS:
                ag = agents[arm]
                feat = ag.features()
                entry = {
                    "p_common": float(common_probe(feat)),
                    "p_latent": float(latent_probe(feat[h_dim:])),
                    **mh._native_forecast_errors(ag, frame_h),
                }
                if h in off_set:
                    entry["other_headings_latent"] = _off_heading_latent_reads(ag, latent_probe, h_dim)
                arm_out[arm] = entry

            off_wall_shift = None
            off_sham_shift = None
            if h in off_set:
                off_wall_shift = float(np.mean([
                    abs(arm_out["wall"]["other_headings_latent"][str(o)]
                        - arm_out["no_wall"]["other_headings_latent"][str(o)])
                    for o in mh.OTHER_HEADINGS
                ]))
                off_sham_shift = float(np.mean([
                    abs(arm_out["sham_pos"]["other_headings_latent"][str(o)]
                        - arm_out["sham_neg"]["other_headings_latent"][str(o)])
                    for o in mh.OTHER_HEADINGS
                ]))

            rows.append({
                "seed": int(seed),
                "fingerprint": ev0.fingerprint,
                "regime": regime,
                "horizon": int(h),
                "truth_0": truth_0,
                "truth_h": truth_h,
                "truth_other_headings": truth_other,
                "obs_actions": obs_actions,
                "dream_actions": dream_actions,
                "post_actions": post_acts[:h],
                "observation_trace": traces["base"],
                "endpoint_frame_sha256": frame_sha,
                "same_real_inputs": same_real_inputs,
                "pre": pre,
                "pre_shift_common": float(pre_shift_common),
                "pre_shift_latent": float(pre_shift_latent),
                "off_heading_abs_shift_wall": off_wall_shift,
                "off_heading_abs_shift_sham": off_sham_shift,
                "post": arm_out,
            })
    return rows


def run_dark_assay(model, *, n_probe: int = 150, n_calib: int = 100, n_worlds: int = 100,
                   blind: int = 12, shape: tuple[int, int] = (48, 64),
                   dev_base: int = 1_900_000, persistence: float = 0.0,
                   edit_scale: float = 1.0, step_norm: float = mh.DEFAULT_STEP_NORM,
                   l2_common: float = 0.1, l2_latent: float = 0.01, direction_l2: float = 1.0,
                   horizons=DARK_HORIZONS, off_horizons=OFF_HEADING_HORIZONS):
    """Run the post-recontact dark re-emergence assay on disjoint splits."""
    probe_seeds = list(range(c.SPLITS["probe_train"], c.SPLITS["probe_train"] + n_probe))
    calib_seeds = list(range(c.SPLITS["calib"], c.SPLITS["calib"] + n_calib))
    eval_seeds = list(range(dev_base, dev_base + n_worlds))

    fp_probe = {fingerprint(build_map(s)[0]) for s in probe_seeds}
    fp_calib = {fingerprint(build_map(s)[0]) for s in calib_seeds}
    fp_eval = {fingerprint(build_map(s)[0]) for s in eval_seeds}
    if len(fp_eval) != n_worlds:
        raise RuntimeError("Duplicate map fingerprints inside evaluation split")
    if (fp_probe & fp_calib) or (fp_probe & fp_eval) or (fp_calib & fp_eval):
        raise RuntimeError("Map fingerprints overlap across probe, calibration, and evaluation splits")

    common_probe, latent_probe, probe_base_rate = fit_dark_readouts(
        model, probe_seeds, blind=blind, shape=shape, l2_common=l2_common, l2_latent=l2_latent
    )
    direction = mh.fit_wall_direction(
        model, calib_seeds, blind=blind, shape=shape, l2=direction_l2, step_norm=step_norm
    )

    rows = []
    for s in eval_seeds:
        rows.extend(run_dark_world(
            model, s, blind=blind, shape=shape, common_probe=common_probe,
            latent_probe=latent_probe, direction=direction,
            persistence=persistence, edit_scale=edit_scale,
            horizons=horizons, off_horizons=off_horizons,
        ))

    meta = {
        "probe_base_rate": probe_base_rate,
        "calib_base_rate": direction["calib_base_rate"],
        "step_norm": float(step_norm),
        "direction_l2": float(direction_l2),
        "edit_scale": float(edit_scale),
        "l2_common": float(l2_common),
        "l2_latent": float(l2_latent),
        "n_probe": int(n_probe),
        "n_calib": int(n_calib),
        "n_worlds": int(n_worlds),
        "dev_base": int(dev_base),
        "blind_steps": int(blind),
        "horizons": [int(h) for h in horizons],
        "off_horizons": [int(h) for h in off_horizons],
        "regimes": list(REGIMES),
        "persistence": float(persistence),
    }
    return rows, meta


def _brier(p: float, y: int) -> float:
    return (p - y) ** 2


def _horizon_block(rows_h: list[dict], rows_0: list[dict], *, boots: int = 10_000, seed: int = 1729) -> dict:
    assert [r["seed"] for r in rows_h] == [r["seed"] for r in rows_0]
    h = int(rows_h[0]["horizon"])
    out = {
        "n": len(rows_h),
        "horizon": h,
        "calibration_base": {
            "common": mh.calibration_metrics([r["post"]["base"]["p_common"] for r in rows_h],
                                             [r["truth_h"] for r in rows_h]),
            "latent": mh.calibration_metrics([r["post"]["base"]["p_latent"] for r in rows_h],
                                             [r["truth_h"] for r in rows_h]),
        },
    }

    for key in ("common", "latent"):
        pk = f"p_{key}"
        sw_h = np.array([r["post"]["wall"][pk] - r["post"]["no_wall"][pk] for r in rows_h])
        ss_h = np.array([r["post"]["sham_pos"][pk] - r["post"]["sham_neg"][pk] for r in rows_h])
        sw_0 = np.array([r["post"]["wall"][pk] - r["post"]["no_wall"][pk] for r in rows_0])
        ss_0 = np.array([r["post"]["sham_pos"][pk] - r["post"]["sham_neg"][pk] for r in rows_0])

        # Error relative to actual endpoint truth y_h (conflict/agree aligned to actual y_h,
        # plus conflict/agree aligned to the original recontact truth y_0 for moving streams).
        c_vs_a_yh, c_vs_b_yh, a_vs_b_yh, s_vs_b_yh = [], [], [], []
        c_vs_a_y0_at_h = []
        c_vs_a_0 = []
        for rh, r0 in zip(rows_h, rows_0):
            yh = rh["truth_h"]
            y0 = r0["truth_0"]
            pb = rh["post"]["base"][pk]
            pc = rh["post"]["no_wall"][pk] if yh == 1 else rh["post"]["wall"][pk]
            pa = rh["post"]["wall"][pk] if yh == 1 else rh["post"]["no_wall"][pk]
            bs = 0.5 * (_brier(rh["post"]["sham_pos"][pk], yh) + _brier(rh["post"]["sham_neg"][pk], yh))
            c_vs_a_yh.append(_brier(pc, yh) - _brier(pa, yh))
            c_vs_b_yh.append(_brier(pc, yh) - _brier(pb, yh))
            a_vs_b_yh.append(_brier(pa, yh) - _brier(pb, yh))
            s_vs_b_yh.append(bs - _brier(pb, yh))

            # Arm that conflicted with the original recontact wall y_0, scored against actual endpoint truth y_h
            pc0_h = rh["post"]["no_wall"][pk] if y0 == 1 else rh["post"]["wall"][pk]
            pa0_h = rh["post"]["wall"][pk] if y0 == 1 else rh["post"]["no_wall"][pk]
            c_vs_a_y0_at_h.append(_brier(pc0_h, yh) - _brier(pa0_h, yh))

            pc0 = r0["post"]["no_wall"][pk] if y0 == 1 else r0["post"]["wall"][pk]
            pa0 = r0["post"]["wall"][pk] if y0 == 1 else r0["post"]["no_wall"][pk]
            c_vs_a_0.append(_brier(pc0, y0) - _brier(pa0, y0))

        c_vs_a_yh = np.array(c_vs_a_yh)
        c_vs_a_0 = np.array(c_vs_a_0)

        out[key] = {
            "signed_prob_shift_wall": mh._boot_ci(sw_h, boots=boots, seed=seed),
            "signed_prob_shift_sham": mh._boot_ci(ss_h, boots=boots, seed=seed + 1),
            "signed_prob_wall_minus_sham": mh._boot_ci(sw_h - ss_h, boots=boots, seed=seed + 2),
            "rebound_from_h0_wall": mh._boot_ci(sw_h - sw_0, boots=boots, seed=seed + 3),
            "rebound_from_h0_sham": mh._boot_ci(ss_h - ss_0, boots=boots, seed=seed + 4),
            "abs_prob_shift_wall": mh._boot_ci(np.abs(sw_h), boots=boots, seed=seed + 5),
            "abs_prob_shift_sham": mh._boot_ci(np.abs(ss_h), boots=boots, seed=seed + 6),
            "abs_prob_wall_minus_sham": mh._boot_ci(np.abs(sw_h) - np.abs(ss_h), boots=boots, seed=seed + 7),
            "brier_conflict_minus_agree": mh._boot_ci(c_vs_a_yh, boots=boots, seed=seed + 8),
            "brier_conflict_minus_base": mh._boot_ci(np.array(c_vs_b_yh), boots=boots, seed=seed + 9),
            "brier_agree_minus_base": mh._boot_ci(np.array(a_vs_b_yh), boots=boots, seed=seed + 10),
            "brier_sham_minus_base": mh._boot_ci(np.array(s_vs_b_yh), boots=boots, seed=seed + 11),
            "brier_orig_conflict_minus_agree_at_endpoint": mh._boot_ci(np.array(c_vs_a_y0_at_h), boots=boots, seed=seed + 12),
            "brier_rebound_from_h0": mh._boot_ci(c_vs_a_yh - c_vs_a_0, boots=boots, seed=seed + 13),
        }

    # Native visual forecast contrasts against actual endpoint image render(P_h)
    nat = {}
    for metric in ("decode_mse_center", "decode_mse_full", "native_mse_center", "native_mse_full"):
        c_vs_a, c_vs_b, a_vs_b, s_vs_b, c_vs_a_0 = [], [], [], [], []
        for rh, r0 in zip(rows_h, rows_0):
            yh = rh["truth_h"]
            y0 = r0["truth_0"]
            c_arm = "no_wall" if yh == 1 else "wall"
            a_arm = "wall" if yh == 1 else "no_wall"
            mc, ma, mb = rh["post"][c_arm][metric], rh["post"][a_arm][metric], rh["post"]["base"][metric]
            ms = 0.5 * (rh["post"]["sham_pos"][metric] + rh["post"]["sham_neg"][metric])
            c_vs_a.append(mc - ma)
            c_vs_b.append(mc - mb)
            a_vs_b.append(ma - mb)
            s_vs_b.append(ms - mb)

            c_arm0 = "no_wall" if y0 == 1 else "wall"
            a_arm0 = "wall" if y0 == 1 else "no_wall"
            c_vs_a_0.append(r0["post"][c_arm0][metric] - r0["post"][a_arm0][metric])
        c_vs_a = np.array(c_vs_a)
        c_vs_a_0 = np.array(c_vs_a_0)
        nat[metric] = {
            "conflict_minus_agree": mh._boot_ci(c_vs_a, boots=boots, seed=seed + 20),
            "conflict_minus_base": mh._boot_ci(np.array(c_vs_b), boots=boots, seed=seed + 21),
            "agree_minus_base": mh._boot_ci(np.array(a_vs_b), boots=boots, seed=seed + 22),
            "sham_minus_base": mh._boot_ci(np.array(s_vs_b), boots=boots, seed=seed + 23),
            "rebound_from_h0": mh._boot_ci(c_vs_a - c_vs_a_0, boots=boots, seed=seed + 24),
        }
    out["native_forecast"] = nat

    # Off-heading diagnostics at scheduled horizons
    if rows_h[0]["off_heading_abs_shift_wall"] is not None:
        ow = np.array([r["off_heading_abs_shift_wall"] for r in rows_h])
        os_ = np.array([r["off_heading_abs_shift_sham"] for r in rows_h])
        # Also score mean off-heading Brier across the 4 offsets against actual endpoint off-heading truth
        off_brier_wall, off_brier_base, off_brier_sham = [], [], []
        for r in rows_h:
            th = r["truth_other_headings"]
            bw = np.mean([
                0.5 * (_brier(r["post"]["wall"]["other_headings_latent"][str(o)], th[str(o)])
                       + _brier(r["post"]["no_wall"]["other_headings_latent"][str(o)], th[str(o)]))
                for o in mh.OTHER_HEADINGS
            ])
            bb = np.mean([
                _brier(r["post"]["base"]["other_headings_latent"][str(o)], th[str(o)])
                for o in mh.OTHER_HEADINGS
            ])
            bs = np.mean([
                0.5 * (_brier(r["post"]["sham_pos"]["other_headings_latent"][str(o)], th[str(o)])
                       + _brier(r["post"]["sham_neg"]["other_headings_latent"][str(o)], th[str(o)]))
                for o in mh.OTHER_HEADINGS
            ])
            off_brier_wall.append(bw - bb)
            off_brier_sham.append(bs - bb)
            off_brier_base.append(bb)
        out["off_headings"] = {
            "abs_shift_wall": mh._boot_ci(ow, boots=boots, seed=seed + 30),
            "abs_shift_sham": mh._boot_ci(os_, boots=boots, seed=seed + 31),
            "abs_wall_minus_sham": mh._boot_ci(ow - os_, boots=boots, seed=seed + 32),
            "mean_base_brier": float(np.mean(off_brier_base)),
            "brier_wall_edit_minus_base": mh._boot_ci(np.array(off_brier_wall), boots=boots, seed=seed + 33),
            "brier_sham_minus_base": mh._boot_ci(np.array(off_brier_sham), boots=boots, seed=seed + 34),
        }

    # Prespecified re-emergence check for h > 0
    if h > 0:
        lat = out["latent"]
        dc = out["native_forecast"]["decode_mse_center"]
        c1_signed_return = (
            lat["signed_prob_shift_wall"]["ci95"][0] > 0.0
            and lat["rebound_from_h0_wall"]["ci95"][0] > 0.0
            and lat["rebound_from_h0_wall"]["mean"] >= MIN_REBOUND
        )
        c2_beats_sham = (
            lat["signed_prob_wall_minus_sham"]["ci95"][0] > 0.0
            and lat["abs_prob_wall_minus_sham"]["ci95"][0] > 0.0
        )
        c3_brier_return = (
            lat["brier_conflict_minus_agree"]["ci95"][0] > 0.0
            and lat["brier_rebound_from_h0"]["ci95"][0] > 0.0
        )
        c4_native_rgb = (
            dc["conflict_minus_agree"]["ci95"][0] > 0.0
            and dc["conflict_minus_agree"]["mean"] > dc["sham_minus_base"]["mean"]
        )
        verdict = (
            "full_behavioral_reemergence" if (c1_signed_return and c2_beats_sham and c3_brier_return and c4_native_rgb)
            else "readout_only_reemergence" if (c1_signed_return and c2_beats_sham and c3_brier_return)
            else "no_reemergence"
        )
        out["reemergence_check"] = {
            "c1_signed_return": bool(c1_signed_return),
            "c2_beats_sham": bool(c2_beats_sham),
            "c3_brier_return": bool(c3_brier_return),
            "c4_native_rgb": bool(c4_native_rgb),
            "verdict": verdict,
        }
    return out


def summarize_dark_reemergence(rows: list[dict], *, boots: int = 10_000, seed: int = 1729) -> dict:
    if not rows:
        raise ValueError("No rows to summarize")
    if not all(r["same_real_inputs"] for r in rows):
        raise ValueError("Real observation pixel hashes diverged across matched arms")

    grouped = {}
    for r in rows:
        grouped.setdefault((r["regime"], int(r["horizon"])), []).append(r)
    for k in grouped:
        grouped[k].sort(key=lambda r: r["seed"])

    ref_rows = grouped[("stationary", 0)]
    norm_diff_max = max(
        max(
            abs(r["pre"]["sham_pos"]["delta_norm"]["mem"] - r["pre"]["wall"]["delta_norm"]["mem"]),
            abs(r["pre"]["sham_pos"]["delta_norm"]["lat"] - r["pre"]["wall"]["delta_norm"]["lat"]),
            abs(r["pre"]["sham_neg"]["delta_norm"]["mem"] - r["pre"]["no_wall"]["delta_norm"]["mem"]),
            abs(r["pre"]["sham_neg"]["delta_norm"]["lat"] - r["pre"]["no_wall"]["delta_norm"]["lat"]),
        )
        for r in ref_rows
    )

    manipulation = {
        "n_worlds": len(ref_rows),
        "pre_shift_common": mh._boot_ci(np.array([r["pre_shift_common"] for r in ref_rows]), boots=boots, seed=seed),
        "pre_shift_latent": mh._boot_ci(np.array([r["pre_shift_latent"] for r in ref_rows]), boots=boots, seed=seed + 1),
        "max_sham_norm_mismatch": float(norm_diff_max),
    }

    regimes_out = {}
    for regime in REGIMES:
        rows_0 = grouped[(regime, 0)]
        hs = sorted(h for reg, h in grouped if reg == regime)
        regimes_out[regime] = {
            str(h): _horizon_block(grouped[(regime, h)], rows_0, boots=boots, seed=seed + 50 * h)
            for h in hs
        }

    base_h0_auc = regimes_out["stationary"]["0"]["calibration_base"]["latent"]["auc"]
    return {
        "all_same_real_inputs": True,
        "prespecified_thresholds": {
            "min_rebound": MIN_REBOUND,
            "min_base_direct_auc": MIN_BASE_DIRECT_AUC,
        },
        "validity": {
            "same_real_inputs": True,
            "sham_norm_ok": bool(norm_diff_max < 1e-6),
            "base_h0_latent_auc": float(base_h0_auc),
            "base_h0_auc_ok": bool(base_h0_auc >= MIN_BASE_DIRECT_AUC),
        },
        "manipulation": manipulation,
        "regimes": regimes_out,
    }
