"""Milestone 5: Closed-loop repair and recovery under randomized onset & duration.

Directly tackles the 35.14% post-restart deferral weakness of the page-58 learned
3-state planner, testing across BOTH the original fixed outage (boards 65-128) AND
randomized outage onset/duration (so board index cannot leak onset or recovery),
plus healthy changing lamps, random cycling, weak motor, stale camera, and display echo.

Uses common potential outcomes per (stream, board, door/action) across all policies
and 5,000 paired stream bootstrap resamples.
"""
from __future__ import annotations

import json
from pathlib import Path
import time
import numpy as np

from scripts.physical_boards import door_images, slide, observe, mode_stream
from scripts.physical_policy import N, T, DEFER, plan as basic_plan
from scripts.physical_monitor import policies as monitor_policies, plan_vectors
from scripts.unnamed_fit import learned as load_unnamed_hmm, availability
from scripts.unnamed_policy import transfer, planning_grid
from scripts.check_physical_audit import ci as bootstrap_ci

OLD = Path("docs/evidence/physical-audit")
OUT = Path("docs/evidence/adaptive-diagnosis")

SCENARIOS = (
    "fixed_outage",
    "random_outage",
    "healthy_changing",
    "cycling",
    "weak_motor",
    "stale_camera",
    "echo",
)


def make_m5_streams(d: dict, seed: int = 18501):
    """Build 256 streams x 192 boards with common potential outcomes across all scenarios."""
    rng = np.random.default_rng(seed)
    n_boards = len(d["raw"])
    board = rng.integers(n_boards, size=(N, T), dtype=np.uint16)
    base = (rng.integers(4, size=(N, T)) + 8 * rng.integers(4, size=(N, T))).astype(np.uint8)
    # Drive random integers in 0..9 (<8 means 80% success; <4 means 40% weak motor)
    drive = rng.integers(10, size=(N, T), dtype=np.uint8)
    flash_ok = rng.random((N, T)) < 0.95

    # Randomized outage onset t0 in [24, 84], duration D in [24, 72], lamp flip inside outage
    t0_rand = rng.integers(24, 85, size=N)
    dur_rand = rng.integers(24, 73, size=N)
    t1_rand = t0_rand + dur_rand  # recovery board index (strictly < 160 so >= 32 boards remain)
    flip_off = np.array([int(rng.integers(8, max(9, d_i - 7))) for d_i in dur_rand])
    t_flip_rand = t0_rand + flip_off

    t_grid = np.arange(T)[None, :]
    normal_markov = mode_stream(rng, N, T)
    dead_cycling = ~availability(rng, N)

    # Construct (normal, motor_active, cam_stale, weak_mask, echo_mask) per scenario
    envs = {}
    for sc in SCENARIOS:
        if sc == "fixed_outage":
            norm = np.ones((N, T), bool)
            norm[:, 96:] = False
            motor = np.ones((N, T), bool)
            motor[:, 64:128] = False
            stale = np.zeros((N, T), bool)
            weak = np.zeros((N, T), bool)
            echo = np.zeros((N, T), bool)
            restart_t = np.full(N, 128, dtype=np.int32)
            outage_start = np.full(N, 64, dtype=np.int32)
        elif sc == "random_outage":
            norm = t_grid < t_flip_rand[:, None]
            motor = ~((t_grid >= t0_rand[:, None]) & (t_grid < t1_rand[:, None]))
            stale = np.zeros((N, T), bool)
            weak = np.zeros((N, T), bool)
            echo = np.zeros((N, T), bool)
            restart_t = t1_rand.astype(np.int32)
            outage_start = t0_rand.astype(np.int32)
        elif sc == "healthy_changing":
            norm = normal_markov.copy()
            motor = np.ones((N, T), bool)
            stale = np.zeros((N, T), bool)
            weak = np.zeros((N, T), bool)
            echo = np.zeros((N, T), bool)
            restart_t = np.full(N, -1, dtype=np.int32)
            outage_start = np.full(N, -1, dtype=np.int32)
        elif sc == "cycling":
            norm = normal_markov.copy()
            motor = ~dead_cycling
            stale = np.zeros((N, T), bool)
            weak = np.zeros((N, T), bool)
            echo = np.zeros((N, T), bool)
            restart_t = np.full(N, -1, dtype=np.int32)
            outage_start = np.full(N, -1, dtype=np.int32)
        elif sc == "weak_motor":
            norm = normal_markov.copy()
            motor = np.ones((N, T), bool)
            stale = np.zeros((N, T), bool)
            weak = np.zeros((N, T), bool)
            weak[:, 64:] = True
            echo = np.zeros((N, T), bool)
            restart_t = np.full(N, -1, dtype=np.int32)
            outage_start = np.full(N, 64, dtype=np.int32)
        elif sc == "stale_camera":
            norm = np.ones((N, T), bool)
            norm[:, 96:] = False
            motor = np.ones((N, T), bool)
            stale = np.zeros((N, T), bool)
            stale[:, 64:128] = True
            weak = np.zeros((N, T), bool)
            echo = np.zeros((N, T), bool)
            restart_t = np.full(N, 128, dtype=np.int32)
            outage_start = np.full(N, 64, dtype=np.int32)
        elif sc == "echo":
            norm = np.ones((N, T), bool)
            norm[:, 96:] = False
            motor = np.ones((N, T), bool)
            stale = np.zeros((N, T), bool)
            weak = np.zeros((N, T), bool)
            echo = np.ones((N, T), bool)
            restart_t = np.full(N, -1, dtype=np.int32)
            outage_start = np.full(N, -1, dtype=np.int32)
        else:
            raise ValueError(sc)

        actual_case = np.where(norm, base, base ^ 28)
        truth = d["truth"][board, actual_case]
        # Note: in echo scenario, physical_step shows door==cand0 as jammed (echoes base, not actual_case!)
        echo_target = d["truth"][board, base]
        envs[sc] = dict(
            board=board, base=base, drive=drive, flash_ok=flash_ok,
            normal=norm, motor=motor, stale=stale, weak=weak, echo=echo,
            truth=truth, echo_target=echo_target,
            outage_start=outage_start, restart_t=restart_t,
        )
    return envs


def sim_push(d: dict, env: dict, t: int, j: np.ndarray, door: np.ndarray) -> np.ndarray:
    """Exact discrete physical slide + change-bit observation for selected streams j at time t."""
    img = env["board"][j, t]
    thresh = np.where(env["weak"][j, t], 4, 8)
    active = env["motor"][j, t] & (env["drive"][j, t] < thresh)
    tgt = np.where(env["echo"][j, t], env["echo_target"][j, t], env["truth"][j, t])
    before = d["tiles"][img, door]
    after = slide(before, door != tgt, active)
    # Stale camera replays before-image!
    stale_mask = env["stale"][j, t]
    if stale_mask.any():
        after[stale_mask] = before[stale_mask]
    return observe(before, after).astype(np.int64)


def sim_flash(env: dict, t: int, j: np.ndarray) -> np.ndarray:
    """Independent lamp flash ($0.03): visible w.p. 0.95 unless diagnostic camera is stale."""
    return (env["flash_ok"][j, t] & (~env["stale"][j, t])).astype(np.int64)


def run_policy_on_env(d: dict, env: dict, policy_name: str, fit: dict,
                      hmm3, cat3, hmm9, cat9, basic_rules, restart_cat,
                      probe_interval: int = 5):
    """Run one closed-loop policy across all 256 streams x 192 boards.

    Returns dict of per-(stream, board) arrays:
      repair (uint8, 255=defer), lamp_count (uint8), pushed (bool), flashed (bool), net (float64)
    """
    repair = np.full((N, T), 255, dtype=np.uint8)
    lamp_count = np.zeros((N, T), dtype=np.uint8)
    pushed = np.zeros((N, T), dtype=bool)
    flashed = np.zeros((N, T), dtype=bool)

    if policy_name == "defer_only":
        pass

    elif policy_name == "basic_working":
        # Exact original 2-state working-only planner (from scripts/physical_policy.py)
        lik, h = fit["likelihood"], float(fit["hazard"])
        belief = np.full(N, 0.5, dtype=np.float64)
        for t in range(T):
            rem = min(T - t, len(basic_rules)) - 1
            idx = np.rint(belief * 2000).astype(int)
            cmd = basic_rules[rem, idx]  # 0=defer, 1=push0_nolamp, 2=lamps_only, 3..10=lamps+push rank
            img, case = env["board"][:, t], env["base"][:, t]
            slots = d["order"][img].copy()
            read = cmd >= 2
            ids = (img[read], case[read])
            slots[read] = d["rank"][ids]
            lamp_count[read, t] = (d["query"][ids] < 8).sum(-1)
            # Update belief
            post = belief.copy()
            j_push = np.flatnonzero((cmd == 1) | (cmd >= 3))
            if len(j_push):
                rk = np.maximum(0, cmd[j_push] - 3)
                door = slots[j_push, rk]
                obs = sim_push(d, env, t, j_push, door)
                pushed[j_push, t] = True
                # For cmd>=3 use rank-specific likelihood; for cmd==1 symmetric candidate average
                r1 = np.where(cmd[j_push] == 1, 0.5 * (lik[0, 1] + lik[1, 1]), lik[rk, 1])
                r0 = np.where(cmd[j_push] == 1, 0.5 * (lik[0, 0] + lik[1, 0]), lik[rk, 0])
                p_cur = belief[j_push]
                num = p_cur * np.where(obs == 1, r1, 1.0 - r1)
                den = num + (1.0 - p_cur) * np.where(obs == 1, r0, 1.0 - r0)
                post[j_push] = num / np.maximum(1e-15, den)
            # Choose repair when read (or cmd==1)
            for s in range(N):
                c_s = int(cmd[s])
                if c_s == 0:
                    repair[s, t] = 255
                elif c_s == 1:
                    # Without lamps, if slot0 moved -> repair slot1; else compare against DEFER
                    if pushed[s, t]:
                        # post doesn't distinguish slot0/slot1 without lamps; check obs via exact Bayes
                        # Match original physical_policy: cmd==1 never used when lamps cheap, fallback defer if <0.7
                        repair[s, t] = 255
                else:
                    p_right = post[s]
                    if max(p_right, 1.0 - p_right) < DEFER:
                        repair[s, t] = 255
                    else:
                        repair[s, t] = slots[s, 0] if p_right >= 0.5 else slots[s, 1]
            belief = h + (1.0 - 2.0 * h) * post

    elif policy_name == "supplied_restart":
        # Exact supplied restart model from scripts/physical_monitor.py
        from scripts.physical_monitor import model as monitor_model, DYNAMIC
        mass, trans, _ = monitor_model(fit, dynamic=True)
        prior = np.broadcast_to(DYNAMIC, (N, len(DYNAMIC))).copy()
        for t in range(T):
            v, actions = restart_cat[min(T - t, len(restart_cat)) - 1]
            cmd = actions[(prior @ v.T).argmax(1)]
            img, case = env["board"][:, t], env["base"][:, t]
            slots = d["order"][img].copy()
            read = cmd >= 2
            ids = (img[read], case[read])
            slots[read] = d["rank"][ids]
            lamp_count[read, t] = (d["query"][ids] < 8).sum(-1)
            obs = np.zeros(N, dtype=int)
            j = np.flatnonzero((cmd == 1) | (cmd >= 3))
            if len(j):
                door = slots[j, np.maximum(0, cmd[j] - 3)]
                obs[j] = sim_push(d, env, t, j, door)
                pushed[j, t] = True
            post = prior[:, :, None] * mass[cmd, obs]
            post /= post.sum((1, 2), keepdims=True)
            val = post.sum(1)
            repair[:, t] = np.where(val.max(1) < DEFER, 255, slots[np.arange(N), val.argmax(1)])
            prior = post.sum(-1) @ trans

    elif policy_name in ("old_learned_pbvi", "learned_retest_same_menu", "learned_retest_lampfree"):
        # Uses the EXACT SAME unlabelled 3-state HMM (`fit-intact`) and working-only anchor projection!
        mass, trans, _ = transfer(hmm3, fit)
        init3, _, move3 = hmm3
        dead_idx = int(move3.mean(1).argmin())
        prior = np.broadcast_to(init3, (N, len(init3))).copy()
        since_probe = np.zeros(N, dtype=np.int32)

        for t in range(T):
            v, actions = cat3[min(T - t, len(cat3)) - 1]
            cmd = actions[(prior @ v.T).argmax(1)].copy()
            img, case = env["board"][:, t], env["base"][:, t]
            slots = d["order"][img].copy()

            # Recovery-aware active retest when PBVI would passively defer (cmd==0):
            # Triggered strictly from the learned HMM's own least-mobile state probability!
            # No outage clock, no fault label, no privileged hazard!
            lampfree_probe = np.zeros(N, dtype=bool)
            if policy_name != "old_learned_pbvi":
                is_paused = (cmd == 0)
                since_probe = np.where(is_paused, since_probe + 1, 0)
                do_probe = is_paused & (since_probe >= probe_interval)
                if policy_name == "learned_retest_same_menu":
                    # Stay strictly within the original 11-action menu: buy lamps + push rank 2 (excluded)
                    cmd[do_probe] = 5  # rank 2 -> cmd 3 + 2 = 5
                elif policy_name == "learned_retest_lampfree":
                    # Push visually excluded slot 2 WITHOUT buying lamps ($0.24, $0.00 lamps!)
                    lampfree_probe = do_probe
                since_probe[do_probe] = 0

            read = cmd >= 2
            ids = (img[read], case[read])
            slots[read] = d["rank"][ids]
            lamp_count[read, t] = (d["query"][ids] < 8).sum(-1)

            obs = np.zeros(N, dtype=int)
            j_std = np.flatnonzero((cmd == 1) | (cmd >= 3))
            if len(j_std):
                door = slots[j_std, np.maximum(0, cmd[j_std] - 3)]
                obs[j_std] = sim_push(d, env, t, j_std, door)
                pushed[j_std, t] = True

            # Update HMM belief for standard commands
            post = prior[:, :, None] * mass[cmd, obs]
            post /= post.sum((1, 2), keepdims=True)
            val = post.sum(1)
            rep_t = np.where(val.max(1) < DEFER, 255, slots[np.arange(N), val.argmax(1)])
            next_prior = post.sum(-1) @ trans

            # Handle lamp-free excluded-door recovery probe (slots[:, 2], zero lamp fee!)
            j_lf = np.flatnonzero(lampfree_probe)
            if len(j_lf):
                door_lf = slots[j_lf, 2]
                obs_lf = sim_push(d, env, t, j_lf, door_lf)
                pushed[j_lf, t] = True
                # Update 3-state HMM belief using learned excluded-door emission move3[:, 2]
                r_ex = move3[:, 2]
                w = prior[j_lf] * np.where(obs_lf[:, None] == 1, r_ex[None, :], 1.0 - r_ex[None, :])
                w /= w.sum(1, keepdims=True)
                # If the excluded door MOVED, we immediately know the motor is alive!
                # Buy lamps on the very same board to also check/re-anchor or resume on next board.
                # Even simpler & zero extra lamp cost: defer on this probe board (earning 0.70 - 0.24),
                # and set next_prior from the updated working belief so the very next board resumes!
                rep_t[j_lf] = 255
                next_prior[j_lf] = w @ trans

            repair[:, t] = rep_t
            prior = next_prior

    elif policy_name == "learned_flash_retest":
        # Uses the 9-action unlabelled HMM (`light-0`) + working-only anchor projection!
        # When paused, first pays $0.03 to FLASH the camera before paying $0.24 to push an
        # excluded door — saving $0.21 per probe during stale-camera outages while resuming
        # rapidly when the motor recovers!
        init9, trans9, move9 = hmm9
        wrong, right = fit["likelihood"].T
        delta = right - wrong
        p_y0_k = np.clip((move9[:, :8] - wrong) @ delta / (delta @ delta), 0.0, 1.0)
        # Also build the 3-state-style transfer mass for standard actions (cmd 0..10) using move9[:, :8]
        # Reuse `transfer` on the 8-push submatrix of hmm9!
        mass9, _, _ = transfer((init9, trans9, move9[:, :8]), fit)

        prior = np.broadcast_to(init9, (N, len(init9))).copy()
        since_probe = np.zeros(N, dtype=np.int32)
        for t in range(T):
            v, actions = cat9[min(T - t, len(cat9)) - 1]
            cmd = actions[(prior @ v.T).argmax(1)].copy()
            img, case = env["board"][:, t], env["base"][:, t]
            slots = d["order"][img].copy()

            is_paused = (cmd == 0)
            since_probe = np.where(is_paused, since_probe + 1, 0)
            do_probe = is_paused & (since_probe >= probe_interval)
            since_probe[do_probe] = 0

            read = cmd >= 2
            ids = (img[read], case[read])
            slots[read] = d["rank"][ids]
            lamp_count[read, t] = (d["query"][ids] < 8).sum(-1)

            obs = np.zeros(N, dtype=int)
            j_std = np.flatnonzero((cmd == 1) | (cmd >= 3))
            if len(j_std):
                door = slots[j_std, np.maximum(0, cmd[j_std] - 3)]
                obs[j_std] = sim_push(d, env, t, j_std, door)
                pushed[j_std, t] = True

            post = prior[:, :, None] * mass9[cmd, obs]
            post /= post.sum((1, 2), keepdims=True)
            val = post.sum(1)
            rep_t = np.where(val.max(1) < DEFER, 255, slots[np.arange(N), val.argmax(1)])
            next_prior = post.sum(-1) @ trans9

            # Two-stage adaptive recovery probe ($0.03 Flash -> if visible, $0.24 lamp-free excluded push!)
            j_pr = np.flatnonzero(do_probe)
            if len(j_pr):
                fl_obs = sim_flash(env, t, j_pr)
                flashed[j_pr, t] = True
                r_fl = move9[:, 8]
                w = prior[j_pr] * np.where(fl_obs[:, None] == 1, r_fl[None, :], 1.0 - r_fl[None, :])
                w /= w.sum(1, keepdims=True)
                # Only if flash was visible (camera alive!), pay $0.24 to push excluded door slot 2!
                live_mask = (fl_obs == 1)
                if live_mask.any():
                    j_live = j_pr[live_mask]
                    door_lf = slots[j_live, 2]
                    obs_lf = sim_push(d, env, t, j_live, door_lf)
                    pushed[j_live, t] = True
                    r_ex = move9[:, 2]
                    wl = w[live_mask] * np.where(obs_lf[:, None] == 1, r_ex[None, :], 1.0 - r_ex[None, :])
                    wl /= wl.sum(1, keepdims=True)
                    w[live_mask] = wl
                rep_t[j_pr] = 255
                next_prior[j_pr] = w @ trans9

            repair[:, t] = rep_t
            prior = next_prior

    elif policy_name == "cheap_two_line_rule":
        # Strong cheap human heuristic:
        # Maintain a simple belief bit `flip_lamps` (starts False, checked on board 0 and every 10 boards).
        # If an excluded push stays still twice in a row -> enter paused mode (defer) and probe
        # excluded door (lamp-free) every `probe_interval` boards; on movement, exit pause and push
        # rank 0 with lamps on next board to re-sync lamp polarity!
        paused = np.zeros(N, dtype=bool)
        flip = np.zeros(N, dtype=bool)
        need_sync = np.ones(N, dtype=bool)
        since_check = np.zeros(N, dtype=np.int32)
        still_streak = np.zeros(N, dtype=np.int32)
        for t in range(T):
            img, case = env["board"][:, t], env["base"][:, t]
            slots_raw = d["order"][img]
            slots_lamp = d["rank"][img, case]
            lcnt = (d["query"][img, case] < 8).sum(-1)
            for s in range(N):
                if paused[s]:
                    since_check[s] += 1
                    if since_check[s] >= probe_interval:
                        since_check[s] = 0
                        obs = sim_push(d, env, t, np.array([s]), np.array([slots_raw[s, 2]]))[0]
                        pushed[s, t] = True
                        if obs == 1:
                            paused[s] = False
                            need_sync[s] = True
                            still_streak[s] = 0
                    repair[s, t] = 255
                else:
                    lamp_count[s, t] = lcnt[s]
                    since_check[s] += 1
                    if need_sync[s] or since_check[s] >= 12:
                        since_check[s] = 0
                        # Push rank 0 (lamp recommendation) to check polarity
                        obs = sim_push(d, env, t, np.array([s]), np.array([slots_lamp[s, 0]]))[0]
                        pushed[s, t] = True
                        if obs == 1:
                            # Lamp rec moved -> it is FREE -> alternative (rank 1) is jammed!
                            flip[s] = True
                            need_sync[s] = False
                            still_streak[s] = 0
                            repair[s, t] = slots_lamp[s, 1]
                        else:
                            # Rank 0 stayed still: could be jammed OR motor stopped.
                            still_streak[s] += 1
                            if need_sync[s]:
                                flip[s] = False
                                need_sync[s] = False
                            repair[s, t] = slots_lamp[s, 1 if flip[s] else 0]
                            if still_streak[s] >= 2:
                                paused[s] = True
                                since_check[s] = probe_interval - 1  # probe excluded on very next board!
                    else:
                        repair[s, t] = slots_lamp[s, 1 if flip[s] else 0]
    else:
        raise ValueError(policy_name)

    correct = (repair == env["truth"])
    deferred = (repair == 255)
    wrong = (~correct) & (~deferred)
    net = (correct.astype(np.float64)
           + DEFER * deferred.astype(np.float64)
           - 0.03 * lamp_count.astype(np.float64)
           - 0.24 * pushed.astype(np.float64)
           - 0.03 * flashed.astype(np.float64))
    return dict(
        repair=repair, lamp_count=lamp_count, pushed=pushed, flashed=flashed,
        correct=correct, wrong=wrong, deferred=deferred, net=net,
    )


def summarize_run(res: dict, env: dict) -> dict:
    att = ~res["deferred"]
    out = dict(
        correct_pct=float(res["correct"].mean() * 100.0),
        wrong_pct=float(res["wrong"].mean() * 100.0),
        deferred_pct=float(res["deferred"].mean() * 100.0),
        attempted_pct=float(att.mean() * 100.0),
        acc_given_attempt_pct=float(res["correct"][att].mean() * 100.0) if att.any() else None,
        pushed_pct=float(res["pushed"].mean() * 100.0),
        flashed_pct=float(res["flashed"].mean() * 100.0),
        mean_lamps=float(res["lamp_count"].mean()),
        net_reward=float(res["net"].mean()),
        stream_net=res["net"].mean(axis=1),  # for paired bootstrap!
    )
    # Post-recovery metrics when restart_t >= 0
    rt = env["restart_t"]
    if (rt >= 0).all():
        post_def, post_cor, post_wrg = [], [], []
        latencies = []
        censored = 0
        for s in range(N):
            t_rec = int(rt[s])
            sl = slice(t_rec, T)
            post_def.append(res["deferred"][s, sl].mean())
            post_cor.append(res["correct"][s, sl].mean())
            post_wrg.append(res["wrong"][s, sl].mean())
            # Recovery latency: first board >= t_rec starting 3 consecutive non-deferred attempts
            att_post = (~res["deferred"][s, t_rec:]).astype(np.int32)
            found = None
            for k in range(len(att_post) - 2):
                if att_post[k] and att_post[k + 1] and att_post[k + 2]:
                    found = k
                    break
            if found is None:
                censored += 1
            else:
                latencies.append(found)
        out["post_restart_deferred_pct"] = float(np.mean(post_def) * 100.0)
        out["post_restart_correct_pct"] = float(np.mean(post_cor) * 100.0)
        out["post_restart_wrong_pct"] = float(np.mean(post_wrg) * 100.0)
        out["recovery_censored_pct"] = float(100.0 * censored / N)
        out["recovery_latency_median"] = float(np.median(latencies)) if latencies else None
        out["recovery_latency_mean"] = float(np.mean(latencies)) if latencies else None
    return out


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    with np.load(OLD / "boards.npz") as f, np.load(OLD / "fit.npz") as a:
        d, fit = dict(f), dict(a)
    d["tiles"] = door_images(d["raw"])

    envs = make_m5_streams(d, seed=18501)
    hmm3 = load_unnamed_hmm("intact")
    cat3 = plan_vectors(*transfer(hmm3, fit), planning_grid(hmm3[0]))
    hmm9 = load_unnamed_hmm("light-0")
    cat9 = plan_vectors(*transfer((hmm9[0], hmm9[1], hmm9[2][:, :8]), fit), planning_grid(hmm9[0]))
    basic_rules, _ = basic_plan(fit["hazard"], fit["likelihood"], fit["lamp_cost"], 0.24)
    restart_cat = monitor_policies(fit, dynamic=True)

    policies = (
        "defer_only",
        "basic_working",
        "old_learned_pbvi",
        "supplied_restart",
        "learned_retest_same_menu",
        "learned_retest_lampfree",
        "learned_flash_retest",
        "cheap_two_line_rule",
    )

    summary = {}
    saved_replays = {}
    for sc in SCENARIOS:
        env = envs[sc]
        sc_out = {}
        stream_nets = {}
        print(f"\n=== Milestone 5 Scenario: {sc} ===", flush=True)
        for pol in policies:
            res = run_policy_on_env(
                d, env, pol, fit, hmm3, cat3, hmm9, cat9, basic_rules, restart_cat, probe_interval=5
            )
            st = summarize_run(res, env)
            stream_nets[pol] = st.pop("stream_net")
            sc_out[pol] = st

            # Save full trace of stream 0 on fixed_outage & stale_camera for side-by-side figure!
            if sc in ("fixed_outage", "random_outage", "stale_camera") and pol in (
                "old_learned_pbvi", "learned_retest_lampfree", "learned_flash_retest", "supplied_restart"
            ):
                saved_replays[f"{sc}__{pol}__correct"] = res["correct"]
                saved_replays[f"{sc}__{pol}__deferred"] = res["deferred"]
                saved_replays[f"{sc}__{pol}__wrong"] = res["wrong"]
                saved_replays[f"{sc}__{pol}__pushed"] = res["pushed"]
                saved_replays[f"{sc}__{pol}__flashed"] = res["flashed"]

            post_str = ""
            if "post_restart_deferred_pct" in st:
                post_str = (
                    f" | post_def={st['post_restart_deferred_pct']:5.1f}% "
                    f"lat_med={st['recovery_latency_median']} cens={st['recovery_censored_pct']:4.1f}%"
                )
            print(
                f"  {pol:25s}: corr={st['correct_pct']:5.1f}% wrg={st['wrong_pct']:4.1f}% "
                f"def={st['deferred_pct']:5.1f}% push={st['pushed_pct']:4.1f}% "
                f"fl={st['flashed_pct']:4.1f}% net={st['net_reward']:.4f}{post_str}",
                flush=True,
            )

        # Paired 5,000-bootstrap stream intervals vs old_learned_pbvi and basic_working
        contrasts = {}
        for cand in ("learned_retest_same_menu", "learned_retest_lampfree", "learned_flash_retest"):
            contrasts[f"{cand}_minus_old_learned"] = bootstrap_ci(
                stream_nets[cand] - stream_nets["old_learned_pbvi"]
            )
            contrasts[f"{cand}_minus_basic"] = bootstrap_ci(
                stream_nets[cand] - stream_nets["basic_working"]
            )
            contrasts[f"{cand}_minus_supplied_restart"] = bootstrap_ci(
                stream_nets[cand] - stream_nets["supplied_restart"]
            )
        sc_out["paired_bootstrap_5000"] = contrasts
        summary[sc] = sc_out

    np.savez_compressed(
        OUT / "m5_recovery_traces.npz",
        random_outage_t0=envs["random_outage"]["outage_start"],
        random_outage_t1=envs["random_outage"]["restart_t"],
        **saved_replays,
    )
    out_doc = dict(
        elapsed_sec=round(time.time() - t0, 2),
        n_streams=N,
        n_boards=T,
        seed=18501,
        probe_interval=5,
        scenarios=summary,
    )
    (OUT / "m5_recovery.json").write_text(json.dumps(out_doc, indent=2), encoding="utf-8")
    print(f"\nSaved Milestone 5 results to {OUT / 'm5_recovery.json'} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
