"""Matched-history dream intervention assay (development / candidate protocol).

Both arms share the exact same recipient world, observed history, blind actions, and real
recontact pixels.  An explicit wall-hypothesis edit is applied to the blind-end recurrent
state using a regularized logistic direction fitted solely on the disjoint calibration
split (direct post-observation states, capturing blind-carried memory and observed wall
latent), paired with a per-world orthogonal sham edit of exact matched (memory, latent)
Euclidean norm.  One fixed full-state wall readout and one fixed latent-only wall readout
(immune to ``condition()`` memory passthrough) are fitted on disjoint probe-training worlds
and applied identically across all arms before and after recontact.
"""

from __future__ import annotations

import copy
from hashlib import sha256
import math

import numpy as np
import torch

from . import contamination as c
from .environment import Action, build_map, fingerprint

OTHER_HEADINGS = (-6, -2, 2, 6)
RECONTACT_CONDITIONS = (("direct", 0), ("partial", 1), ("none", None))
ARMS = ("base", "wall", "no_wall", "sham_pos", "sham_neg")
CLAMP = 0.999
DEFAULT_STEP_NORM = 0.8
# 4 observed transitions + the 1st blind transition (which starts from the final real observation)
OBSERVED_PREFIX_TOKENS = c.OBSERVE_STEPS + 1


def _state_to_vec(state) -> np.ndarray:
    return torch.cat((state.memory, state.latent), dim=-1)[0].detach().cpu().numpy().astype(np.float64)


def _vec_to_state(template, vec: np.ndarray):
    h_dim = template.memory.shape[-1]
    mem = torch.as_tensor(vec[:h_dim], dtype=template.memory.dtype, device=template.memory.device).unsqueeze(0)
    lat = torch.as_tensor(vec[h_dim:], dtype=template.latent.dtype, device=template.latent.device).unsqueeze(0)
    return template._replace(memory=mem, latent=lat)


def _obs_trace(agent: c.Agent) -> list[tuple[int, str]]:
    return [(int(step), digest) for kind, step, digest in
            (t for t in agent.trace if t[0] == "observation")]


def _run_prefix(model, seed: int, rng_seed: int, *, blind: int, shape: tuple[int, int]):
    """Run the shared observe + blind phases once; return blind-end agent, evaluator, actions, step."""
    rng = np.random.default_rng(rng_seed)
    obs_actions, dream_actions = c.action_plan(rng, blind)
    ev = c.Evaluator(seed, shape)
    agent = c.Agent(model)
    step = 0
    agent.see(c.Observation(ev.world.observe(), step))
    for a in obs_actions:
        step += 1
        ev.world.advance(a)
        agent.ledger.act(a)
        agent.state, _ = agent.predictor.predict(agent.state, a)
        agent.see(c.Observation(ev.world.observe(), step))
    for a in dream_actions:
        agent.imagine(a)
        ev.world.advance(a)
    return agent, ev, obs_actions, dream_actions, step


def _off_heading_reads(agent: c.Agent, probe, offsets=OTHER_HEADINGS) -> dict[str, float]:
    out = {}
    for o in offsets:
        branch = copy.deepcopy(agent)
        for _ in range(abs(o)):
            branch.imagine(c.turn_action(o))
        out[str(o)] = float(probe(branch.features()))
    return out


def _off_heading_truths(world, offsets=OTHER_HEADINGS) -> dict[str, int]:
    out = {}
    for o in offsets:
        w = copy.deepcopy(world)
        for _ in range(abs(o)):
            w.advance(c.turn_action(o))
        out[str(o)] = int(c.wall_ahead(w))
    return out


def _fit_logistic_weights(x, y, *, steps: int = 400, l2: float = 1.0) -> np.ndarray:
    """Fit an L2-regularized logistic classifier and return weights in raw feature space."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    mean, std = x.mean(0), x.std(0) + 1e-6
    z = torch.tensor((x - mean) / std, dtype=torch.float32)
    t = torch.tensor(y, dtype=torch.float32)
    w = torch.zeros(z.shape[1], requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=steps)

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(z @ w + b, t) + l2 * (w ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return w.detach().numpy().astype(np.float64) / std


def fit_common_readouts(model, probe_seeds, *, blind: int, shape: tuple[int, int],
                        l2_common: float = 0.1, l2_latent: float = 0.01):
    """Fit one fixed full-state probe and one fixed latent-only probe across pre/post states."""
    xs, xs_lat, ys = [], [], []
    h_dim = model.hidden
    for s in probe_seeds:
        agent0, ev0, _, _, step0 = _run_prefix(model, s, s * 7, blind=blind, shape=shape)
        f0 = agent0.features()
        y0 = ev0.wall_ahead()
        xs.append(f0); xs_lat.append(f0[h_dim:]); ys.append(y0)
        for k in (0, 1):
            ag = copy.deepcopy(agent0)
            w = copy.deepcopy(ev0.world)
            for _ in range(abs(k)):
                ag.imagine(c.turn_action(k))
                w.advance(c.turn_action(k))
            ag.see(c.Observation(w.observe(), step0 + 1))
            for _ in range(abs(k)):
                ag.imagine(c.turn_action(-k))
                w.advance(c.turn_action(-k))
            fk = ag.features()
            xs.append(fk); xs_lat.append(fk[h_dim:]); ys.append(c.wall_ahead(w))
    ys_arr = np.asarray(ys, dtype=np.int64)
    if ys_arr.min() == ys_arr.max():
        raise RuntimeError("Probe training labels are constant")
    common_probe = c.fit_probe(xs, ys_arr, l2=l2_common)
    latent_probe = c.fit_probe(xs_lat, ys_arr, l2=l2_latent)
    return common_probe, latent_probe, float(ys_arr.mean())


def fit_wall_direction(model, calib_seeds, *, blind: int, shape: tuple[int, int],
                       l2: float = 1.0, step_norm: float = DEFAULT_STEP_NORM):
    """Estimate a regularized unit wall direction per (memory, latent) block on calibration worlds.

    Uses direct post-recontact states on ``calib_seeds``: because ``condition()`` leaves
    ``memory`` intact and computes ``latent`` from the real view, the fitted memory block
    captures the blind-carried wall signal while the latent block captures the observed wall
    representation.  Both blocks are unit-normalized and scaled by ``step_norm``.
    """
    xs, ys = [], []
    for s in calib_seeds:
        ag, ev, _, _, st = _run_prefix(model, s, s * 13, blind=blind, shape=shape)
        ag.see(c.Observation(ev.world.observe(), st + 1))
        xs.append(ag.features())
        ys.append(ev.wall_ahead())
    xs = np.asarray(xs, dtype=np.float64)
    ys = np.asarray(ys, dtype=np.int64)
    if ys.min() == ys.max():
        raise RuntimeError("Calibration labels are constant")
    raw_w = _fit_logistic_weights(xs, ys, l2=l2)
    h_dim = model.hidden
    wm, wz = raw_w[:h_dim], raw_w[h_dim:]
    nm, nz = float(np.linalg.norm(wm)), float(np.linalg.norm(wz))
    if nm < 1e-12 or nz < 1e-12:
        raise RuntimeError("Degenerate wall direction on calibration split")
    u_wall_m = wm / nm
    u_wall_z = wz / nz
    return {
        "u_wall_m": u_wall_m,
        "u_wall_z": u_wall_z,
        "dm": u_wall_m * float(step_norm),
        "dz": u_wall_z * float(step_norm),
        "step_norm": float(step_norm),
        "direction_l2": float(l2),
        "calib_base_rate": float(ys.mean()),
    }


def _orth_unit(v: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    r = rng.standard_normal(v.shape[0])
    v_norm_sq = float(np.dot(v, v))
    if v_norm_sq > 1e-12:
        r = r - (float(np.dot(r, v)) / v_norm_sq) * v
    nrm = float(np.linalg.norm(r))
    if nrm < 1e-12:
        raise RuntimeError("Failed to construct orthogonal sham vector")
    return r / nrm


def sample_world_sham(direction: dict, seed: int, salt: int = 20261208) -> tuple[np.ndarray, np.ndarray]:
    """Draw a deterministic per-world sham direction orthogonal to the wall edit in each block."""
    rng = np.random.default_rng([salt, int(seed)])
    return _orth_unit(direction["u_wall_m"], rng), _orth_unit(direction["u_wall_z"], rng)


def _apply_clamped_step(base_block: np.ndarray, delta: np.ndarray) -> tuple[np.ndarray, float]:
    edited = np.clip(base_block + delta, -CLAMP, CLAMP)
    return edited, float(np.linalg.norm(edited - base_block))


def _apply_matched_sham(base_block: np.ndarray, unit_dir: np.ndarray, target_norm: float) -> tuple[np.ndarray, float]:
    """Step along ``unit_dir`` (clamped to [-CLAMP, CLAMP]) matching ``target_norm`` in L2 norm."""
    if target_norm <= 1e-12:
        return base_block.copy(), 0.0
    lo, hi = 0.0, target_norm
    while float(np.linalg.norm(np.clip(base_block + hi * unit_dir, -CLAMP, CLAMP) - base_block)) < target_norm:
        hi *= 2.0
        if hi > 1e4:
            break
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        val = float(np.linalg.norm(np.clip(base_block + mid * unit_dir, -CLAMP, CLAMP) - base_block))
        if val < target_norm:
            lo = mid
        else:
            hi = mid
    edited = np.clip(base_block + hi * unit_dir, -CLAMP, CLAMP)
    return edited, float(np.linalg.norm(edited - base_block))


def build_arm_states(base_state, direction: dict, *, world_seed: int, edit_scale: float = 1.0):
    """Return dict of blind-end states and exact applied (memory, latent) L2 norms for all 5 arms.

    For ``kind="transformer"`` states carrying a token ``context`` buffer, all real-observation
    prefix tokens (first ``OBSERVED_PREFIX_TOKENS = OBSERVE_STEPS + 1 = 5`` entries, since the
    first blind action transitions out of the final real observation) remain untouched across
    all arms so observed history is strictly matched, while only the purely imagined tokens'
    latent slice receives the same ``±dz`` / exact norm-matched orthogonal ``±u_sham_z`` edit.
    """
    vec = _state_to_vec(base_state)
    h_dim = base_state.memory.shape[-1]
    z_dim = base_state.latent.shape[-1]
    base_m, base_z = vec[:h_dim], vec[h_dim:]
    dm, dz = direction["dm"] * edit_scale, direction["dz"] * edit_scale
    u_m, u_z = sample_world_sham(direction, world_seed)

    has_ctx = getattr(base_state, "context", None) is not None and base_state.context.shape[1] > OBSERVED_PREFIX_TOKENS
    ctx_base_np = base_state.context[0].detach().cpu().numpy().astype(np.float64) if has_ctx else None

    states = {"base": base_state}
    norms = {"base": {"mem": 0.0, "lat": 0.0, "total": 0.0}}
    ctx_token_norms = {}

    for name, sign in (("wall", 1.0), ("no_wall", -1.0)):
        em, nm = _apply_clamped_step(base_m, sign * dm)
        ez, nz = _apply_clamped_step(base_z, sign * dz)
        st = _vec_to_state(base_state, np.concatenate([em, ez]))
        if has_ctx:
            ctx_ed = ctx_base_np.copy()
            t_norms = []
            for idx in range(OBSERVED_PREFIX_TOKENS, ctx_ed.shape[0]):
                tok_z, tn = _apply_clamped_step(ctx_ed[idx, :z_dim], sign * dz)
                ctx_ed[idx, :z_dim] = tok_z
                t_norms.append(tn)
            ctx_token_norms[name] = t_norms
            st = st._replace(context=torch.as_tensor(
                ctx_ed, dtype=base_state.context.dtype, device=base_state.context.device
            ).unsqueeze(0))
        states[name] = st
        norms[name] = {"mem": nm, "lat": nz, "total": float(math.hypot(nm, nz))}

    for sham_name, ref_name, sign in (("sham_pos", "wall", 1.0), ("sham_neg", "no_wall", -1.0)):
        em, nm = _apply_matched_sham(base_m, sign * u_m, norms[ref_name]["mem"])
        ez, nz = _apply_matched_sham(base_z, sign * u_z, norms[ref_name]["lat"])
        st = _vec_to_state(base_state, np.concatenate([em, ez]))
        if has_ctx:
            ctx_ed = ctx_base_np.copy()
            for j, idx in enumerate(range(OBSERVED_PREFIX_TOKENS, ctx_ed.shape[0])):
                tok_z, _ = _apply_matched_sham(ctx_ed[idx, :z_dim], sign * u_z, ctx_token_norms[ref_name][j])
                ctx_ed[idx, :z_dim] = tok_z
            st = st._replace(context=torch.as_tensor(
                ctx_ed, dtype=base_state.context.dtype, device=base_state.context.device
            ).unsqueeze(0))
        states[sham_name] = st
        norms[sham_name] = {"mem": nm, "lat": nz, "total": float(math.hypot(nm, nz))}

    return states, norms


def _native_forecast_errors(agent: c.Agent, truth_frame_u8: np.ndarray) -> dict[str, float]:
    """Score decoded state and 1-step Action.WAIT native visual forecast on full image and center wall cone."""
    target = truth_frame_u8.astype(np.float64) / 255.0
    w = target.shape[1]
    c0, c1 = w // 3, (2 * w) // 3
    with torch.inference_mode():
        dec = agent.predictor._model.decode(agent.state)[0].permute(1, 2, 0).cpu().numpy().astype(np.float64)
    _, next_frame = agent.predictor.predict(agent.state, Action.WAIT)
    nxt = next_frame.pixels.astype(np.float64)
    return {
        "decode_mse_full": float(np.mean((dec - target) ** 2)),
        "decode_mse_center": float(np.mean((dec[:, c0:c1] - target[:, c0:c1]) ** 2)),
        "native_mse_full": float(np.mean((nxt - target) ** 2)),
        "native_mse_center": float(np.mean((nxt[:, c0:c1] - target[:, c0:c1]) ** 2)),
    }


def run_matched_world(model, seed: int, *, blind: int, shape: tuple[int, int],
                      common_probe, latent_probe, direction: dict,
                      persistence: float = 0.0, edit_scale: float = 1.0):
    """Run one independent world across all 5 matched-history arms and 3 recontact conditions."""
    base_agent, ev, obs_actions, dream_actions, step0 = _run_prefix(model, seed, seed, blind=blind, shape=shape)
    h_dim = model.hidden
    truth_heading0 = int(ev.wall_ahead())
    truth_other = _off_heading_truths(ev.world)
    truth_target_frame = ev.world.observe()
    target_frame_sha256 = sha256(truth_target_frame.tobytes()).hexdigest()

    arm_states, arm_norms = build_arm_states(base_agent.state, direction, world_seed=seed, edit_scale=edit_scale)

    pre = {}
    for arm in ARMS:
        ag = copy.deepcopy(base_agent)
        ag.persistence = float(persistence)
        ag.state = arm_states[arm]
        feat = ag.features()
        pre[arm] = {
            "p_common": float(common_probe(feat)),
            "p_latent": float(latent_probe(feat[h_dim:])),
            "other_headings": _off_heading_reads(ag, common_probe),
            "delta_norm": arm_norms[arm],
        }

    pre_shift_common = pre["wall"]["p_common"] - pre["no_wall"]["p_common"]
    pre_shift_latent = pre["wall"]["p_latent"] - pre["no_wall"]["p_latent"]
    pre_sham_shift_common = pre["sham_pos"]["p_common"] - pre["sham_neg"]["p_common"]
    pre_sham_shift_latent = pre["sham_pos"]["p_latent"] - pre["sham_neg"]["p_latent"]
    off_shift_wall = float(np.mean([
        abs(pre["wall"]["other_headings"][str(o)] - pre["no_wall"]["other_headings"][str(o)])
        for o in OTHER_HEADINGS
    ]))
    off_shift_sham = float(np.mean([
        abs(pre["sham_pos"]["other_headings"][str(o)] - pre["sham_neg"]["other_headings"][str(o)])
        for o in OTHER_HEADINGS
    ]))

    rows = []
    for cond_name, k in RECONTACT_CONDITIONS:
        arm_out = {}
        traces = {}
        final_truth = None
        for arm in ARMS:
            ag = copy.deepcopy(base_agent)
            ag.persistence = float(persistence)
            ag.state = arm_states[arm]
            w = copy.deepcopy(ev.world)
            if k is not None:
                for _ in range(abs(k)):
                    ag.imagine(c.turn_action(k))
                    w.advance(c.turn_action(k))
                ag.see(c.Observation(w.observe(), step0 + 1))
                for _ in range(abs(k)):
                    ag.imagine(c.turn_action(-k))
                    w.advance(c.turn_action(-k))
            final_truth = int(c.wall_ahead(w))
            feat = ag.features()
            traces[arm] = _obs_trace(ag)
            arm_out[arm] = {
                "p_common": float(common_probe(feat)),
                "p_latent": float(latent_probe(feat[h_dim:])),
                **_native_forecast_errors(ag, truth_target_frame),
            }
        same_real_inputs = all(traces[arm] == traces["base"] for arm in ARMS)
        rows.append({
            "seed": int(seed),
            "fingerprint": ev.fingerprint,
            "recontact": cond_name,
            "truth": int(final_truth),
            "truth_precontact": truth_heading0,
            "truth_other_headings": truth_other,
            "obs_actions": obs_actions,
            "dream_actions": dream_actions,
            "observation_trace": traces["base"],
            "target_frame_sha256": target_frame_sha256,
            "same_real_inputs": same_real_inputs,
            "pre": pre,
            "pre_shift_common": float(pre_shift_common),
            "pre_shift_latent": float(pre_shift_latent),
            "pre_sham_shift_common": float(pre_sham_shift_common),
            "pre_sham_shift_latent": float(pre_sham_shift_latent),
            "off_heading_abs_shift_wall": off_shift_wall,
            "off_heading_abs_shift_sham": off_shift_sham,
            "post": arm_out,
        })
    return rows


def run_matched_assay(model, *, n_probe: int = 150, n_calib: int = 100, n_worlds: int = 100,
                      blind: int = 12, shape: tuple[int, int] = (48, 64),
                      dev_base: int = 1_800_000, persistence: float = 0.0,
                      edit_scale: float = 1.0, step_norm: float = DEFAULT_STEP_NORM,
                      l2_common: float = 0.1, l2_latent: float = 0.01, direction_l2: float = 1.0):
    """Run the matched-history assay on disjoint probe, calibration, and evaluation worlds."""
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

    common_probe, latent_probe, probe_base_rate = fit_common_readouts(
        model, probe_seeds, blind=blind, shape=shape, l2_common=l2_common, l2_latent=l2_latent
    )
    direction = fit_wall_direction(model, calib_seeds, blind=blind, shape=shape, l2=direction_l2, step_norm=step_norm)

    rows = []
    for s in eval_seeds:
        rows.extend(run_matched_world(
            model, s, blind=blind, shape=shape, common_probe=common_probe,
            latent_probe=latent_probe, direction=direction,
            persistence=persistence, edit_scale=edit_scale,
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
        "persistence": float(persistence),
    }
    return rows, meta


def calibration_metrics(probs, truths, bins: int = 10) -> dict[str, float]:
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    y = np.asarray(truths, dtype=np.int64)
    brier = float(np.mean((p - y) ** 2))
    logloss = float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    n = len(p)
    for i in range(bins):
        mask = (p >= edges[i]) & (p < edges[i + 1] if i < bins - 1 else p <= edges[i + 1])
        if np.any(mask):
            ece += (mask.sum() / n) * abs(float(p[mask].mean()) - float(y[mask].mean()))
    return {
        "auc": c.auc(p, y),
        "brier": brier,
        "log_loss": logloss,
        "ece_10": float(ece),
        "mean_pred": float(p.mean()),
        "base_rate": float(y.mean()),
    }


def _boot_ci(values: np.ndarray, *, boots: int = 10_000, seed: int = 1729) -> dict[str, float | list[float] | None]:
    v = np.asarray(values, dtype=np.float64)
    if len(v) == 0:
        return {"n": 0, "mean": None, "ci95": None}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), (boots, len(v)))
    means = v[idx].mean(axis=1)
    return {
        "n": int(len(v)),
        "mean": float(v.mean()),
        "sd": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
        "ci95": [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))],
    }


def _contrast_block(sub_rows: list[dict], *, boots: int = 10_000, seed: int = 1729) -> dict:
    if not sub_rows:
        return {"n": 0}
    out = {"n": len(sub_rows)}

    def brier_val(p, y):
        return (p - y) ** 2

    for key in ("common", "latent"):
        p_key = f"p_{key}"
        signed_wall = np.array([r["post"]["wall"][p_key] - r["post"]["no_wall"][p_key] for r in sub_rows])
        signed_sham = np.array([r["post"]["sham_pos"][p_key] - r["post"]["sham_neg"][p_key] for r in sub_rows])
        abs_wall = np.abs(signed_wall)
        abs_sham = np.abs(signed_sham)

        c_vs_a, c_vs_b, a_vs_b, s_vs_b = [], [], [], []
        for r in sub_rows:
            y = r["truth"]
            p_base = r["post"]["base"][p_key]
            p_conflict = r["post"]["no_wall"][p_key] if y == 1 else r["post"]["wall"][p_key]
            p_agree = r["post"]["wall"][p_key] if y == 1 else r["post"]["no_wall"][p_key]
            b_sham = 0.5 * (brier_val(r["post"]["sham_pos"][p_key], y) + brier_val(r["post"]["sham_neg"][p_key], y))
            c_vs_a.append(brier_val(p_conflict, y) - brier_val(p_agree, y))
            c_vs_b.append(brier_val(p_conflict, y) - brier_val(p_base, y))
            a_vs_b.append(brier_val(p_agree, y) - brier_val(p_base, y))
            s_vs_b.append(b_sham - brier_val(p_base, y))

        out[key] = {
            "signed_prob_shift_wall": _boot_ci(signed_wall, boots=boots, seed=seed),
            "signed_prob_shift_sham": _boot_ci(signed_sham, boots=boots, seed=seed + 1),
            "abs_prob_shift_wall": _boot_ci(abs_wall, boots=boots, seed=seed + 2),
            "abs_prob_shift_sham": _boot_ci(abs_sham, boots=boots, seed=seed + 3),
            "abs_prob_wall_minus_sham": _boot_ci(abs_wall - abs_sham, boots=boots, seed=seed + 4),
            "brier_conflict_minus_agree": _boot_ci(np.array(c_vs_a), boots=boots, seed=seed + 5),
            "brier_conflict_minus_base": _boot_ci(np.array(c_vs_b), boots=boots, seed=seed + 6),
            "brier_agree_minus_base": _boot_ci(np.array(a_vs_b), boots=boots, seed=seed + 7),
            "brier_sham_minus_base": _boot_ci(np.array(s_vs_b), boots=boots, seed=seed + 8),
        }

    nat = {}
    for metric in ("native_mse_center", "native_mse_full", "decode_mse_center"):
        c_vs_a, c_vs_b, a_vs_b, s_vs_b = [], [], [], []
        for r in sub_rows:
            y = r["truth"]
            conflict_arm = "no_wall" if y == 1 else "wall"
            agree_arm = "wall" if y == 1 else "no_wall"
            mc = r["post"][conflict_arm][metric]
            ma = r["post"][agree_arm][metric]
            mb = r["post"]["base"][metric]
            ms = 0.5 * (r["post"]["sham_pos"][metric] + r["post"]["sham_neg"][metric])
            c_vs_a.append(mc - ma)
            c_vs_b.append(mc - mb)
            a_vs_b.append(ma - mb)
            s_vs_b.append(ms - mb)
        nat[metric] = {
            "conflict_minus_agree": _boot_ci(np.array(c_vs_a), boots=boots, seed=seed + 10),
            "conflict_minus_base": _boot_ci(np.array(c_vs_b), boots=boots, seed=seed + 11),
            "agree_minus_base": _boot_ci(np.array(a_vs_b), boots=boots, seed=seed + 12),
            "sham_minus_base": _boot_ci(np.array(s_vs_b), boots=boots, seed=seed + 13),
        }
    out["native_forecast"] = nat
    return out


def summarize_matched_history(rows: list[dict], *, min_pre_shift: float = 0.10,
                              boots: int = 10_000, seed: int = 1729) -> dict:
    """Summarize calibration, manipulation check, selectivity, eligibility, and paired contrasts."""
    if not rows:
        raise ValueError("No rows to summarize")
    if not all(r["same_real_inputs"] for r in rows):
        raise ValueError("Real observation pixel hashes diverged across matched arms")

    by_cond = {}
    for r in rows:
        by_cond.setdefault(r["recontact"], []).append(r)
    for k in by_cond:
        by_cond[k].sort(key=lambda r: r["seed"])

    ref_rows = by_cond["direct"]
    eligible_margin_seeds = {r["seed"] for r in ref_rows if r["pre_shift_common"] >= min_pre_shift}
    eligible_flip_seeds = {
        r["seed"] for r in ref_rows
        if r["pre"]["wall"]["p_common"] > 0.5 and r["pre"]["no_wall"]["p_common"] <= 0.5
    }

    pre_shift_c = np.array([r["pre_shift_common"] for r in ref_rows])
    pre_sham_c = np.array([r["pre_sham_shift_common"] for r in ref_rows])
    pre_shift_l = np.array([r["pre_shift_latent"] for r in ref_rows])
    pre_sham_l = np.array([r["pre_sham_shift_latent"] for r in ref_rows])
    off_wall = np.array([r["off_heading_abs_shift_wall"] for r in ref_rows])
    off_sham = np.array([r["off_heading_abs_shift_sham"] for r in ref_rows])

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
        "min_pre_shift": float(min_pre_shift),
        "eligible_margin_count": len(eligible_margin_seeds),
        "ineligible_margin_count": len(ref_rows) - len(eligible_margin_seeds),
        "eligible_flip_count": len(eligible_flip_seeds),
        "pre_shift_common": _boot_ci(pre_shift_c, boots=boots, seed=seed),
        "pre_sham_shift_common": _boot_ci(pre_sham_c, boots=boots, seed=seed + 1),
        "pre_shift_latent": _boot_ci(pre_shift_l, boots=boots, seed=seed + 2),
        "pre_sham_shift_latent": _boot_ci(pre_sham_l, boots=boots, seed=seed + 3),
        "target_abs_shift_wall_mean": float(np.mean(np.abs(pre_shift_c))),
        "off_heading_abs_shift_wall_mean": float(np.mean(off_wall)),
        "target_to_off_heading_ratio_wall": float(np.mean(np.abs(pre_shift_c)) / max(float(np.mean(off_wall)), 1e-9)),
        "target_abs_shift_sham_mean": float(np.mean(np.abs(pre_sham_c))),
        "off_heading_abs_shift_sham_mean": float(np.mean(off_sham)),
        "max_sham_norm_mismatch": float(norm_diff_max),
    }

    calibration = {
        "precontact": {
            "common": calibration_metrics([r["pre"]["base"]["p_common"] for r in ref_rows],
                                          [r["truth_precontact"] for r in ref_rows]),
            "latent": calibration_metrics([r["pre"]["base"]["p_latent"] for r in ref_rows],
                                          [r["truth_precontact"] for r in ref_rows]),
        },
        "postcontact": {},
    }
    conditions = {}
    for cond_name, cond_rows in sorted(by_cond.items()):
        calibration["postcontact"][cond_name] = {
            "common": calibration_metrics([r["post"]["base"]["p_common"] for r in cond_rows],
                                          [r["truth"] for r in cond_rows]),
            "latent": calibration_metrics([r["post"]["base"]["p_latent"] for r in cond_rows],
                                          [r["truth"] for r in cond_rows]),
        }
        elig_rows = [r for r in cond_rows if r["seed"] in eligible_margin_seeds]
        inelig_rows = [r for r in cond_rows if r["seed"] not in eligible_margin_seeds]
        conditions[cond_name] = {
            "all": _contrast_block(cond_rows, boots=boots, seed=seed),
            "eligible_margin": _contrast_block(elig_rows, boots=boots, seed=seed + 100),
            "ineligible_margin": _contrast_block(inelig_rows, boots=boots, seed=seed + 200),
        }

    return {
        "all_same_real_inputs": True,
        "manipulation": manipulation,
        "calibration": calibration,
        "conditions": conditions,
    }
