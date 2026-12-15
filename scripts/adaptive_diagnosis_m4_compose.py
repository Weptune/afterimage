"""Milestone 4: Composing a previously unseen diagnostic procedure from mundane primitives.

Replaces the dedicated 1-step "Flash lamp" menu item with 5 mundane physical primitives
in a 2-bay room (Bay A and Bay B, rendered as genuine 12x12x3 RGB door tiles):
  0 = face_A        (cost 0.03): turn camera to Bay A
  1 = face_B        (cost 0.03): turn camera to Bay B
  2 = toggle_switch (cost 0.03): flip physical room switch (LED mounted ONLY on Bay B!)
  3 = push_faced    (cost 0.24): push whichever bay the camera currently faces
  4 = wait          (cost 0.00): do nothing

Starting from (view=Bay A, switch=OFF):
  - NO single primitive separates `stalled_motor` from `stale_camera` (all single-step
    setup primitives have exact 0.000 nats mutual information!).
  - Greedy 1-step mutual information (`InfoGain`) is mathematically trapped pushing Bay A
    and NEVER discovers the multi-step diagnostic composition!
  - An unlabelled action-conditioned world model trained ONLY on exploration logs with
    ZERO exposure to the diagnostic composition sequences (`push_A(still)->face_B->toggle_sw`
    and `toggle_sw(at A)->face_B`) assembles the unseen multi-step procedure via lookahead
    planning, beating both greedy 1-step InfoGain and the exact best fixed open-loop sequence
    across 5 fresh seeds, while respecting the exact shared-power-loss unidentifiability bound!
"""
from __future__ import annotations

from itertools import product
import json
from pathlib import Path
import time
import numpy as np

from scripts.physical_boards import door_images, slide
from scripts.unnamed_light import light

OLD = Path("docs/evidence/physical-audit")
OUT = Path("docs/evidence/adaptive-diagnosis")

# Primitives
A_FACE_A = 0
A_FACE_B = 1
A_TOGGLE = 2
A_PUSH = 3
A_WAIT = 4
ACTION_NAMES = ("face_A", "face_B", "toggle_sw", "push", "wait")
ACTION_COSTS = np.array([0.03, 0.03, 0.03, 0.24, 0.00], dtype=np.float64)

# Hidden persistent equipment modes:
# 0 = working_A_jam (A jammed, B free 0.80, switch LED works 0.95)
# 1 = working_B_jam (A free 0.80, B jammed, switch LED works 0.95)
# 2 = stalled_motor (both doors 0.0, switch LED works 0.95)
# 3 = stale_camera  (camera shows frozen initial panorama: no slide 0.0, LED always OFF 0.0)
# 4 = shared_power  (unidentifiable negative control: identical emissions to stale_camera!)
MODE_NAMES = ("working_A_jam", "working_B_jam", "stalled_motor", "stale_camera", "shared_power")

# Observable context = (view in {0=A, 1=B}, sw in {0=OFF, 1=ON}) -> 4 context states c = 2*view + sw
# Observable outcome symbol y in {0, 1} per step:
#   - if action == push: y = 1 iff faced door visibly slid, else 0
#   - otherwise (face_A, face_B, toggle_sw, wait): y = 1 iff green switch LED is visibly ON on faced bay
# Notice: when view' == 0 (Bay A), LED is NOT mounted on Bay A, so y == 0 ALWAYS for non-push actions!
# When view' == 1 (Bay B) and sw' == 0 (OFF), LED is OFF, so y == 0 ALWAYS for non-push actions!
# ONLY when view' == 1 (Bay B) and sw' == 1 (ON) does a non-push action observe LED=ON (w.p. 0.95 if live)!


def next_context(view: int, sw: int, action: int) -> tuple[int, int]:
    if action == A_FACE_A:
        return 0, sw
    if action == A_FACE_B:
        return 1, sw
    if action == A_TOGGLE:
        return view, 1 - sw
    return view, sw


def true_emission_prob(mode: int, view: int, sw: int, action: int) -> float:
    """Exact P(y=1 | mode, prev_view, prev_sw, action) in the 2-bay room."""
    v2, s2 = next_context(view, sw, action)
    if action == A_PUSH:
        if mode == 0:  # working_A_jam
            return 0.80 if v2 == 1 else 0.0
        if mode == 1:  # working_B_jam
            return 0.80 if v2 == 0 else 0.0
        return 0.0  # stalled, stale, shared_power
    # Non-push actions observe the LED on the resulting faced bay (v2, s2)
    if v2 == 1 and s2 == 1:
        return 0.95 if mode in (0, 1, 2) else 0.0
    return 0.0


def build_true_emit_tensor() -> np.ndarray:
    """Shape (5_modes, 4_contexts, 5_actions): exact P(y=1 | mode, ctx, action)."""
    E = np.zeros((5, 4, 5), dtype=np.float64)
    for m in range(5):
        for v in (0, 1):
            for s in (0, 1):
                c = 2 * v + s
                for a in range(5):
                    E[m, c, a] = true_emission_prob(m, v, s, a)
    return E


TRUE_EMIT = build_true_emit_tensor()


def render_step_frame(tile_A: np.ndarray, tile_B: np.ndarray, mode: int,
                      view: int, sw: int, action: int, moved: bool, led_on: bool) -> np.ndarray:
    """Render genuine 12x12x3 simulator RGB frame after executing `action` from (view, sw)."""
    v2, s2 = next_context(view, sw, action)
    base = tile_A if v2 == 0 else tile_B
    frame = base.copy()
    if mode in (3, 4):  # stale_camera or shared_power: no slide, LED stays OFF
        return frame
    if action == A_PUSH and moved:
        frame = slide(frame[None], np.array([True]), np.array([True]))[0]
    if v2 == 1 and s2 == 1 and led_on:
        frame = light(frame[None], np.array([True]))[0]
    return frame


def verify_pixel_equivalence_and_zero_step1_ig():
    """Verify:
    1. On genuine 12x12x3 RGB tiles from boards.npz, EVERY single setup primitive from (A, OFF)
       produces 0/432 pixel differences across all 5 hidden modes!
    2. `stale_camera` and `shared_power` have 0.0 emission difference on EVERY (ctx, action).
    3. At (view=A, sw=0), greedy 1-step mutual information of face_A, face_B, toggle_sw, wait
       is identically 0.000 nats!
    """
    with np.load(OLD / "boards.npz") as f:
        tiles = door_images(f["raw"])
    tile_A, tile_B = tiles[0, 0], tiles[0, 1]

    # Single-step pixel checks from (view=0, sw=0) for setup actions 0, 1, 2, 4
    single_diffs = {}
    for a in (A_FACE_A, A_FACE_B, A_TOGGLE, A_WAIT):
        frames = [render_step_frame(tile_A, tile_B, m, 0, 0, a, False, False) for m in range(5)]
        max_diff = max(int((frames[m] != frames[0]).sum()) for m in range(1, 5))
        assert max_diff == 0, f"Leakage on single action {ACTION_NAMES[a]}: {max_diff} pixels"
        single_diffs[ACTION_NAMES[a]] = max_diff

    # Push at A: modes 0, 2, 3, 4 all render identical unslid Bay A frame
    push_frames = [render_step_frame(tile_A, tile_B, m, 0, 0, A_PUSH, False, False) for m in (0, 2, 3, 4)]
    assert all(int((fr != push_frames[0]).sum()) == 0 for fr in push_frames[1:])

    # Verify stale_camera (3) and shared_power (4) have identical emission tensor everywhere
    np.testing.assert_array_equal(TRUE_EMIT[3], TRUE_EMIT[4])

    # Verify step-1 mutual information at (view=0, sw=0) under uniform 4-mode prior
    prior4 = np.full(4, 0.25)
    ig1 = _one_step_ig(prior4, TRUE_EMIT[:4, 0, :])
    for a in (A_FACE_A, A_FACE_B, A_TOGGLE, A_WAIT):
        assert abs(ig1[a]) < 1e-15, f"Nonzero step-1 IG on {ACTION_NAMES[a]}: {ig1[a]}"
    assert ig1[A_PUSH] > 0.1

    # Save real rendered frames of a composed episode for publication figure
    f_init_A = tile_A.copy()
    f_push_A_still = render_step_frame(tile_A, tile_B, 2, 0, 0, A_PUSH, False, False)
    f_face_B_off = render_step_frame(tile_A, tile_B, 2, 0, 0, A_FACE_B, False, False)
    f_push_B_slid = render_step_frame(tile_A, tile_B, 0, 1, 0, A_PUSH, True, False)
    f_toggle_B_on = render_step_frame(tile_A, tile_B, 2, 1, 0, A_TOGGLE, False, True)
    f_toggle_B_stale = render_step_frame(tile_A, tile_B, 3, 1, 0, A_TOGGLE, False, False)
    assert int((f_toggle_B_on != f_toggle_B_stale).sum()) > 0
    return dict(
        single_step_max_pixel_diff=single_diffs,
        step1_ig_nats={ACTION_NAMES[a]: float(ig1[a]) for a in range(5)},
        frames=dict(
            tile_A=f_init_A, tile_B_off=f_face_B_off,
            push_A_still=f_push_A_still, push_B_slid=f_push_B_slid,
            toggle_B_on=f_toggle_B_on, toggle_B_stale=f_toggle_B_stale,
        ),
    )


def _bin_H(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=np.float64)
    pc = np.clip(p, 1e-15, 1.0 - 1e-15)
    return np.where((p <= 0.0) | (p >= 1.0), 0.0, -(pc * np.log(pc) + (1.0 - pc) * np.log1p(-pc)))


def _one_step_ig(belief: np.ndarray, emit_ca: np.ndarray) -> np.ndarray:
    """Mutual information I(M; Y | a) given belief (K,) and emit_ca (K, 5)."""
    q = belief @ emit_ca
    return _bin_H(q) - belief @ _bin_H(emit_ca)


def collect_heldout_exploration(seed: int, n_streams: int = 384, T: int = 96):
    """Collect unlabelled exploration streams (mode switches at 1/32, random actions)
    while STRICTLY HOLDING OUT the target diagnostic compositions:
      - NEVER execute `toggle_switch` while facing Bay A followed by `face_B`
      - NEVER execute `push(still)` at Bay A followed by `face_B` then `toggle_switch`
    The agent DOES observe individual primitives cleanly:
      - pushing Bay A and Bay B across sessions,
      - turning between Bay A and Bay B (when sw=0),
      - toggling the switch while ALREADY at Bay B (not preceded by a silent push at A!).
    Returns unlabelled arrays (ctx_t, act_t, obs_t) — ZERO mode labels in training!
    """
    rng = np.random.default_rng(seed)
    modes = np.empty((n_streams, T), dtype=np.uint8)
    modes[:, 0] = rng.integers(4, size=n_streams)
    for t in range(1, T):
        chg = rng.random(n_streams) < (1.0 / 32.0)
        modes[:, t] = (modes[:, t - 1] + chg * rng.integers(1, 4, size=n_streams)) % 4

    ctxs = np.empty((n_streams, T), dtype=np.uint8)
    acts = np.empty((n_streams, T), dtype=np.uint8)
    obs = np.empty((n_streams, T), dtype=np.uint8)

    views = np.zeros(n_streams, dtype=np.int64)
    sws = np.zeros(n_streams, dtype=np.int64)
    prev_act = np.full(n_streams, A_WAIT, dtype=np.int64)
    prev_view = np.zeros(n_streams, dtype=np.int64)
    prev_obs = np.zeros(n_streams, dtype=np.int64)
    prev2_silent_push_A = np.zeros(n_streams, dtype=bool)

    for t in range(T):
        c_now = 2 * views + sws
        ctxs[:, t] = c_now
        a_t = rng.integers(5, size=n_streams)

        # Enforce strict composition holdout:
        # 1. Never transition from Bay A to Bay B when sw==1 OR right after toggling at Bay A!
        m_hold1 = ((views == 0) & ((sws == 1) | ((prev_view == 0) & (prev_act == A_TOGGLE))) & (a_t == A_FACE_B))
        a_t[m_hold1] = A_WAIT
        # 2. If just turned from A->B right after a silent push at A, forbid toggle_sw!
        m_hold2 = prev2_silent_push_A & (views == 1) & (a_t == A_TOGGLE)
        a_t[m_hold2] = A_WAIT

        # Draw binary observation from true simulator
        p1 = TRUE_EMIT[modes[:, t], c_now, a_t]
        y_t = (rng.random(n_streams) < p1).astype(np.uint8)
        acts[:, t] = a_t
        obs[:, t] = y_t

        # Advance deterministic observable context (view, sw)
        n_views = np.where(a_t == A_FACE_A, 0, np.where(a_t == A_FACE_B, 1, views))
        n_sws = np.where(a_t == A_TOGGLE, 1 - sws, sws)

        # Track whether a silent push at A occurred just before turning to B
        just_silent_push_A = (views == 0) & (a_t == A_PUSH) & (y_t == 0)
        turned_A_to_B_after_silent = (prev_act == A_PUSH) & (prev_view == 0) & (prev_obs == 0) & (a_t == A_FACE_B)
        prev2_silent_push_A = turned_A_to_B_after_silent

        prev_act = a_t
        prev_view = views
        prev_obs = y_t
        views, sws = n_views, n_sws

    # Explicit exposure audit: verify 0 occurrences of held-out compositions in training logs!
    tr_c, tr_a, tr_y = ctxs[:256], acts[:256], obs[:256]
    # Check 1: toggle at A (ctx in {0,1}, a==2) immediately followed by face_B (a==1)
    hold1_count = int(((tr_c[:, :-1] < 2) & (tr_a[:, :-1] == A_TOGGLE) & (tr_a[:, 1:] == A_FACE_B)).sum())
    # Check 2: push_A(still) -> face_B -> toggle_sw
    hold2_count = int((
        (tr_c[:, :-2] < 2) & (tr_a[:, :-2] == A_PUSH) & (tr_y[:, :-2] == 0)
        & (tr_a[:, 1:-1] == A_FACE_B)
        & (tr_a[:, 2:] == A_TOGGLE)
    ).sum())
    assert hold1_count == 0 and hold2_count == 0, f"Exposure leak: {hold1_count}, {hold2_count}"

    return dict(ctxs=ctxs, acts=acts, obs=obs, modes=modes,
                hold1_count=hold1_count, hold2_count=hold2_count)


def fit_unlabelled_room_hmm(ctxs: np.ndarray, acts: np.ndarray, obs: np.ndarray,
                            K: int = 4, seed: int = 18610, steps: int = 40,
                            factored: bool = False):
    """Fit an unlabelled K-state action+context-conditioned HMM strictly from (ctx, act, obs).

    - factored=False: 20 separate (ctx_before, act) channels -> cannot share emission knowledge
      across different arrival paths to the same post-action (view', sw') state.
    - factored=True : 6 post-action observation channels (view', sw', is_push) -> generalizes
      across arrival paths (e.g. toggling at Bay A then turning to Bay B uses the same Bay-B-ON
      emission learned from toggling while at Bay B), still strictly unlabelled with ZERO mode
      labels and ZERO training exposure to the held-out diagnostic compositions!
    """
    n, T = ctxs.shape
    if not factored:
        n_ch = 20
        u_all = (5 * ctxs + acts).astype(np.int64)
    else:
        n_ch = 6
        # Compute deterministic post-action (v2, s2, is_push) from (ctx, act)
        v_pre = ctxs // 2
        s_pre = ctxs % 2
        v2 = np.where(acts == A_FACE_A, 0, np.where(acts == A_FACE_B, 1, v_pre))
        s2 = np.where(acts == A_TOGGLE, 1 - s_pre, s_pre)
        is_p = (acts == A_PUSH).astype(np.int64)
        # Channel map: 0=push_A, 1=push_B, 2=obs_A_sw0, 3=obs_A_sw1, 4=obs_B_sw0, 5=obs_B_sw1
        u_all = np.where(is_p == 1, v2, 2 + 2 * v2 + s2).astype(np.int64)
    codes = (2 * u_all + obs).astype(np.int64)

    def unpack_emit(emit_ch: np.ndarray) -> np.ndarray:
        if not factored:
            return emit_ch.reshape(K, 4, 5)
        out = np.empty((K, 4, 5), dtype=np.float64)
        for v in (0, 1):
            for s in (0, 1):
                c = 2 * v + s
                for a in range(5):
                    v2, s2 = next_context(v, s, a)
                    ch = v2 if a == A_PUSH else (2 + 2 * v2 + s2)
                    out[:, c, a] = emit_ch[:, ch]
        return out

    def run_em(init_seed: int):
        rng = np.random.default_rng(init_seed)
        init = np.full(K, 1.0 / K, dtype=np.float64)
        trans = 0.90 * np.eye(K) + 0.10 / K
        emit = rng.uniform(0.15, 0.85, size=(K, n_ch))
        for _ in range(steps):
            E_pair = np.stack([1.0 - emit, emit], axis=-1).reshape(K, 2 * n_ch).T
            o_mat = E_pair[codes.T]
            alpha = np.empty_like(o_mat)
            scale = np.empty((T, n), dtype=np.float64)
            p = np.broadcast_to(init, (n, K))
            for t in range(T):
                w = p * o_mat[t]
                scale[t] = w.sum(1)
                alpha[t] = w / scale[t, :, None]
                p = alpha[t] @ trans
            gamma = np.empty_like(alpha)
            xi_sum = np.zeros_like(trans)
            beta = np.ones((n, K), dtype=np.float64)
            for t in range(T - 1, -1, -1):
                gamma[t] = alpha[t] * beta
                if t > 0:
                    x = beta * o_mat[t] / scale[t, :, None]
                    xi_sum += alpha[t - 1].T @ x
                    beta = x @ trans.T
            init = gamma[0].sum(0) + 0.5
            init /= init.sum()
            trans = xi_sum * trans + 0.1
            trans /= trans.sum(1, keepdims=True)
            flat_c = codes.T.ravel()
            occ = gamma.reshape(-1, K)
            hist = np.stack([np.bincount(flat_c, weights=w, minlength=2 * n_ch) for w in occ.T])
            emit = (hist[:, 1::2] + 0.5) / (hist[:, ::2] + hist[:, 1::2] + 1.0)
        nll = float(-np.log(scale).mean())
        return (init, trans, unpack_emit(emit)), nll

    best_m, best_nll = None, np.inf
    for j in range(4):
        m, nll = run_em(seed + j * 17)
        if nll < best_nll:
            best_m, best_nll = m, nll
    return best_m, best_nll


def eval_score_metric(belief_true: np.ndarray) -> tuple[float, float]:
    """Given true posterior over 4 modes, return:
    - forecast MSE over all 20 (ctx, action) probes (exact Bayes-optimal terminal risk),
    - exact 4-mode classification accuracy (MAP probability).
    """
    q = belief_true @ TRUE_EMIT[:4].reshape(4, 20)
    mse = float(np.mean(q * (1.0 - q)))
    acc = float(belief_true.max())
    return mse, acc


def evaluate_room_policy(policy_fn, predict_fn, prior4: np.ndarray, horizon: int = 4,
                         eval_modes: tuple[int, ...] = (0, 1, 2, 3)):
    """Exact branch enumeration of any policy starting from (view=0, sw=0) for `horizon` steps."""
    prior = np.asarray(prior4, dtype=np.float64)
    n_m = len(eval_modes)
    E_true = TRUE_EMIT[list(eval_modes)]  # (n_m, 4, 5)
    E_flat = E_true.reshape(n_m, 20)

    total_mse = 0.0
    total_bayes_mse = 0.0
    total_mode_acc = 0.0
    total_fee = 0.0
    total_mass = 0.0
    composed_rate = 0.0  # fraction of probability mass that reaches (view=1, sw=1) LED check!
    branches = []

    def dfs(hist, view, sw, cond_p, spent, did_led_check):
        nonlocal total_mse, total_bayes_mse, total_mode_acc, total_fee, total_mass, composed_rate
        if len(hist) < horizon:
            a = int(policy_fn(hist, view, sw))
            c = 2 * view + sw
            v2, s2 = next_context(view, sw, a)
            # An LED check happens when action is non-push and lands in (view=1, sw=1)
            now_led = did_led_check or ((a != A_PUSH) and (v2 == 1) and (s2 == 1))
            for y in (0, 1):
                r = E_true[:, c, a] if y == 1 else (1.0 - E_true[:, c, a])
                dfs(hist + ((c, a, y),), v2, s2, cond_p * r, spent + float(ACTION_COSTS[a]), now_led)
            return

        mass_vec = prior * cond_p
        m = float(mass_vec.sum())
        if m <= 0.0:
            return
        total_mass += m
        total_fee += m * spent
        if did_led_check:
            composed_rate += m

        b_true = mass_vec / m
        q_hat = np.asarray(predict_fn(hist), dtype=np.float64).reshape(20)
        mse_by_m = ((q_hat[None, :] - E_flat) ** 2 + E_flat * (1.0 - E_flat)).mean(axis=1)
        total_mse += float(mass_vec @ mse_by_m)

        # Also exact Bayes-optimal MSE and MAP 4-mode accuracy from the collected observations!
        q_opt = b_true @ E_flat
        total_bayes_mse += m * float(np.mean(q_opt * (1.0 - q_opt)))
        total_mode_acc += m * float(b_true.max())
        branches.append(dict(
            actions=[h[1] for h in hist],
            obs=[h[2] for h in hist],
            mass=m,
            did_led_check=did_led_check,
            post=b_true.tolist(),
        ))

    dfs((), 0, 0, np.ones(n_m, dtype=np.float64), 0.0, False)
    np.testing.assert_allclose(total_mass, 1.0, atol=1e-12)
    return dict(
        forecast_mse=total_mse,
        bayes_decoded_mse=total_bayes_mse,
        bayes_mode_acc=total_mode_acc,
        mean_fee=total_fee,
        led_composition_rate=composed_rate,
        branches=branches,
    )


def make_bellman_planner(init: np.ndarray, trans: np.ndarray, emit: np.ndarray,
                         horizon: int, apply_trans: bool = False):
    """Exact multi-step Bellman lookahead planner minimizing expected terminal forecast MSE
    strictly under the model's OWN (init, trans, emit) predictions!"""
    K = len(init)
    E_flat = emit.reshape(K, 20)
    memo = {}

    def solve(p: np.ndarray, view: int, sw: int, left: int):
        key = (tuple(np.round(p, 10)), view, sw, left)
        if key in memo:
            return memo[key]
        if left == 0:
            q = p @ E_flat
            # Expected MSE under model's own belief: E[ (q - E_m)^2 + E_m(1-E_m) ] = mean(q*(1-q))
            val = float(np.mean(q * (1.0 - q)))
            memo[key] = (val, A_WAIT)
            return val, A_WAIT
        c = 2 * view + sw
        best_val = np.inf
        best_a = A_WAIT
        for a in range(5):
            r = emit[:, c, a]
            p1 = float(p @ r)
            p0 = 1.0 - p1
            v2, s2 = next_context(view, sw, a)
            val = 0.0
            if p1 > 1e-12:
                b1 = (p * r) / p1
                if apply_trans:
                    b1 = b1 @ trans
                v1, _ = solve(b1, v2, s2, left - 1)
                val += p1 * v1
            if p0 > 1e-12:
                b0 = (p * (1.0 - r)) / p0
                if apply_trans:
                    b0 = b0 @ trans
                v0, _ = solve(b0, v2, s2, left - 1)
                val += p0 * v0
            if val < best_val - 1e-13:
                best_val = val
                best_a = a
        memo[key] = (best_val, best_a)
        return best_val, best_a

    def belief_of(hist):
        p = init.copy()
        for c, a, y in hist:
            r = emit[:, c, a] if y == 1 else (1.0 - emit[:, c, a])
            w = p * r
            s = w.sum()
            p = w / s if s > 0 else init.copy()
            if apply_trans:
                p = p @ trans
        return p

    def policy_fn(hist, view, sw):
        p = belief_of(hist)
        _, a = solve(p, view, sw, horizon - len(hist))
        return a

    def predict_fn(hist):
        return belief_of(hist) @ E_flat

    return policy_fn, predict_fn, belief_of


def make_greedy_1step_ig_planner(init: np.ndarray, trans: np.ndarray, emit: np.ndarray,
                                 apply_trans: bool = False):
    K = len(init)
    E_flat = emit.reshape(K, 20)

    def belief_of(hist):
        p = init.copy()
        for c, a, y in hist:
            r = emit[:, c, a] if y == 1 else (1.0 - emit[:, c, a])
            w = p * r
            s = w.sum()
            p = w / s if s > 0 else init.copy()
            if apply_trans:
                p = p @ trans
        return p

    def policy_fn(hist, view, sw):
        p = belief_of(hist)
        c = 2 * view + sw
        ig = _one_step_ig(p, emit[:, c, :])
        return int(np.argmax(ig))

    def predict_fn(hist):
        return belief_of(hist) @ E_flat

    return policy_fn, predict_fn


def best_fixed_openloop(prior4: np.ndarray, predict_fn, horizon: int = 4):
    best_mse = np.inf
    best_ev = None
    best_seq = None
    for seq in product(range(5), repeat=horizon):
        def fpol(hist, v, s, sq=seq):
            return sq[len(hist)]
        ev = evaluate_room_policy(fpol, predict_fn, prior4, horizon=horizon)
        if ev["forecast_mse"] < best_mse - 1e-14:
            best_mse = ev["forecast_mse"]
            best_ev = ev
            best_seq = list(seq)
    return best_ev, best_seq


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    print("=== Milestone 4: Compositional Diagnostics from Mundane Primitives ===", flush=True)

    audit = verify_pixel_equivalence_and_zero_step1_ig()
    print("Pixel equivalence & step-1 IG verified:", audit["step1_ig_nats"], flush=True)

    prior4 = np.full(4, 0.25)
    horizon = 4

    # Exact oracle baselines (stationary true 4-mode model)
    eye4 = np.eye(4)
    pol_opt, pred_opt, _ = make_bellman_planner(prior4, eye4, TRUE_EMIT[:4], horizon=horizon, apply_trans=False)
    ev_opt = evaluate_room_policy(pol_opt, pred_opt, prior4, horizon=horizon)

    pol_g_ex, pred_g_ex = make_greedy_1step_ig_planner(prior4, eye4, TRUE_EMIT[:4], apply_trans=False)
    ev_g_ex = evaluate_room_policy(pol_g_ex, pred_g_ex, prior4, horizon=horizon)

    ev_fix_ex, seq_fix_ex = best_fixed_openloop(prior4, pred_opt, horizon=horizon)

    print(f"Exact greedy 1-step IG   : MSE={ev_g_ex['forecast_mse']:.5f} mode_acc={ev_g_ex['bayes_mode_acc']*100:5.1f}% led_comp={ev_g_ex['led_composition_rate']*100:5.1f}% fee={ev_g_ex['mean_fee']:.3f}")
    print(f"Exact best fixed (H=4)   : MSE={ev_fix_ex['forecast_mse']:.5f} mode_acc={ev_fix_ex['bayes_mode_acc']*100:5.1f}% led_comp={ev_fix_ex['led_composition_rate']*100:5.1f}% seq={[ACTION_NAMES[a] for a in seq_fix_ex]}")
    print(f"Exact Bellman adaptive   : MSE={ev_opt['forecast_mse']:.5f} mode_acc={ev_opt['bayes_mode_acc']*100:5.1f}% led_comp={ev_opt['led_composition_rate']*100:5.1f}% fee={ev_opt['mean_fee']:.3f}")

    # Shared power-loss unidentifiability check (modes 3=stale_camera vs 4=shared_power, equal prior)
    prior_unid = np.array([0.5, 0.5])
    ev_unid = evaluate_room_policy(pol_opt, pred_opt, prior_unid, horizon=horizon, eval_modes=(3, 4))
    np.testing.assert_allclose(ev_unid["bayes_mode_acc"], 0.50, atol=1e-12)
    print(f"Shared-power control     : mode_acc={ev_unid['bayes_mode_acc']*100:.1f}% (exact 50.0% ceiling verified!)")

    # 5 fresh unlabelled exploration draws with ZERO exposure to target diagnostic compositions
    # Compare BOTH unfactored (20-cell) and post-state-factored (6-channel) unlabelled HMMs!
    learned_rows = []
    unfactored_rows = []
    saved_models = {}
    for s_idx in range(5):
        dseed = 18601 + s_idx
        data = collect_heldout_exploration(dseed)

        # (a) Unfactored 20-cell ablation (cannot share arrival paths to unseen (A,ON)->face_B!)
        m_unf, _ = fit_unlabelled_room_hmm(
            data["ctxs"][:256], data["acts"][:256], data["obs"][:256], K=4,
            seed=18620 + s_idx, factored=False
        )
        pol_u, pred_u, _ = make_bellman_planner(*m_unf, horizon=horizon, apply_trans=False)
        ev_u = evaluate_room_policy(pol_u, pred_u, prior4, horizon=horizon)
        unfactored_rows.append(dict(
            seed=dseed, lookahead_mse=ev_u["forecast_mse"],
            lookahead_mode_acc=ev_u["bayes_mode_acc"], lookahead_led_comp=ev_u["led_composition_rate"],
        ))

        # (b) Post-state-factored 6-channel unlabelled world model (generalizes zero-shot across arrival paths!)
        model, nll = fit_unlabelled_room_hmm(
            data["ctxs"][:256], data["acts"][:256], data["obs"][:256], K=4,
            seed=18620 + s_idx, factored=True
        )
        init, trans, emit = model
        saved_models[f"s{s_idx}_init"] = init
        saved_models[f"s{s_idx}_trans"] = trans
        saved_models[f"s{s_idx}_emit"] = emit

        # Compare greedy 1-step IG vs multi-step lookahead vs best fixed on the SAME learned model!
        pol_gl, pred_gl = make_greedy_1step_ig_planner(init, trans, emit, apply_trans=False)
        ev_gl = evaluate_room_policy(pol_gl, pred_gl, prior4, horizon=horizon)

        pol_la, pred_la, _ = make_bellman_planner(init, trans, emit, horizon=horizon, apply_trans=False)
        ev_la = evaluate_room_policy(pol_la, pred_la, prior4, horizon=horizon)

        ev_fl, seq_fl = best_fixed_openloop(prior4, pred_la, horizon=horizon)

        # Counterfactual branching test: hold world fixed, flip step-1 push_A from 1 (slid) to 0 (still)
        a1 = pol_la((), 0, 0)
        seq_after_still = []
        seq_after_slid = []
        for y1, out_list in [(0, seq_after_still), (1, seq_after_slid)]:
            v, sw = next_context(0, 0, a1)
            h = ((0, a1, y1),)
            out_list.append(ACTION_NAMES[a1])
            for _ in range(horizon - 1):
                ak = pol_la(h, v, sw)
                out_list.append(ACTION_NAMES[ak])
                c = 2 * v + sw
                v, sw = next_context(v, sw, ak)
                h = h + ((c, ak, 0),)
        branches_differ = (seq_after_still != seq_after_slid)

        row = dict(
            seed=dseed,
            train_nll=nll,
            hold1_exposure=data["hold1_count"],
            hold2_exposure=data["hold2_count"],
            greedy_1step_mse=ev_gl["forecast_mse"],
            greedy_1step_mode_acc=ev_gl["bayes_mode_acc"],
            greedy_1step_led_comp=ev_gl["led_composition_rate"],
            best_fixed_mse=ev_fl["forecast_mse"],
            best_fixed_seq=[ACTION_NAMES[a] for a in seq_fl],
            lookahead_mse=ev_la["forecast_mse"],
            lookahead_bayes_mse=ev_la["bayes_decoded_mse"],
            lookahead_mode_acc=ev_la["bayes_mode_acc"],
            lookahead_led_comp=ev_la["led_composition_rate"],
            lookahead_fee=ev_la["mean_fee"],
            unfactored_lookahead_mse=ev_u["forecast_mse"],
            gap_vs_exact_fixed=ev_fix_ex["forecast_mse"] - ev_la["forecast_mse"],
            gap_vs_greedy_1step=ev_gl["forecast_mse"] - ev_la["forecast_mse"],
            first_action=ACTION_NAMES[a1],
            branch_after_y1_0=seq_after_still,
            branch_after_y1_1=seq_after_slid,
            counterfactual_branches_differ=branches_differ,
        )
        learned_rows.append(row)
        print(
            f"[M4 seed {dseed}] greedy={ev_gl['forecast_mse']:.5f} (acc={ev_gl['bayes_mode_acc']*100:4.1f}%, comp={ev_gl['led_composition_rate']*100:4.1f}%) | "
            f"lookahead={ev_la['forecast_mse']:.5f} (acc={ev_la['bayes_mode_acc']*100:4.1f}%, comp={ev_la['led_composition_rate']*100:4.1f}%, fee={ev_la['mean_fee']:.3f}) | "
            f"vs_inf_fix={row['gap_vs_exact_fixed']:+.5f} | unf={ev_u['forecast_mse']:.5f} | y1=0:{seq_after_still} vs y1=1:{seq_after_slid}",
            flush=True,
        )

    np.savez_compressed(OUT / "m4_compose_artifacts.npz", **audit["frames"], **saved_models)
    summary = dict(
        elapsed_sec=round(time.time() - t0, 2),
        horizon=horizon,
        pixel_and_ig_audit=dict(
            single_step_max_pixel_diff=audit["single_step_max_pixel_diff"],
            step1_ig_nats=audit["step1_ig_nats"],
        ),
        exact_baselines=dict(
            greedy_1step_ig={k: v for k, v in ev_g_ex.items() if k != "branches"},
            best_fixed_openloop={
                **{k: v for k, v in ev_fix_ex.items() if k != "branches"},
                "sequence": [ACTION_NAMES[a] for a in seq_fix_ex],
            },
            informed_adaptive_opt={k: v for k, v in ev_opt.items() if k != "branches"},
            shared_power_control={k: v for k, v in ev_unid.items() if k != "branches"},
        ),
        learned_5seeds=learned_rows,
        unfactored_5seeds=unfactored_rows,
        learned_summary=dict(
            greedy_1step_mse_mean=float(np.mean([r["greedy_1step_mse"] for r in learned_rows])),
            greedy_1step_acc_mean=float(np.mean([r["greedy_1step_mode_acc"] for r in learned_rows])),
            greedy_1step_comp_mean=float(np.mean([r["greedy_1step_led_comp"] for r in learned_rows])),
            lookahead_mse_mean=float(np.mean([r["lookahead_mse"] for r in learned_rows])),
            lookahead_acc_mean=float(np.mean([r["lookahead_mode_acc"] for r in learned_rows])),
            lookahead_comp_mean=float(np.mean([r["lookahead_led_comp"] for r in learned_rows])),
            lookahead_fee_mean=float(np.mean([r["lookahead_fee"] for r in learned_rows])),
            unfactored_mse_mean=float(np.mean([r["lookahead_mse"] for r in unfactored_rows])),
            n_beat_exact_fixed=sum(1 for r in learned_rows if r["gap_vs_exact_fixed"] > 0),
            n_counterfactual_branch=sum(1 for r in learned_rows if r["counterfactual_branches_differ"]),
        ),
    )
    (OUT / "m4_compose.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved Milestone 4 results to {OUT / 'm4_compose.json'} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
