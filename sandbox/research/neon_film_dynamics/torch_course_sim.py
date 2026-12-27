"""Exact Differentiable PyTorch Port of sandbox/src/course-run.js (81 lines).

Supports:
  1. Exact parity verification against JS course-run.js (< 0.1 mm on non-bifurcating paths).
  2. Full autograd through per-surface parameters (e, drag, h, w, end_lo, end_hi),
     global parameters (g, turn, bite, grip), AND optional learned per-collision impulse
     corrections (delta_vn_out, delta_vt_out, delta_spin_out) inside the event loop!
  3. Clean separation: surface/world inputs come ONLY from strictly observable JS course fits.
"""
import math
import torch

T_HZ = 60
T_HORIZON = 4.0
T_STEPS = 241
T_GRID_SEC = [i / T_HZ for i in range(T_STEPS)]


def _safe_sqrt(x: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    return torch.sqrt(torch.clamp(x, min=eps))


def _dot2(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return a[0] * b[0] + a[1] * b[1]


def _down_root(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, t_from: float):
    """First time >= t_from where a + b*t + c*t^2 crosses 0 from above (b + 2*c*t < 0).
    Differentiable with respect to (a, b, c).
    """
    c_val = float(c.detach())
    b_val = float(b.detach())
    a_val = float(a.detach())
    best = None
    best_val = None

    if abs(c_val) < 1e-14:
        if abs(b_val) > 1e-14:
            t_cand = -a / b
            tv = float(t_cand.detach())
            if tv >= t_from and b_val < 0.0:
                return t_cand
        return None

    disc = b * b - 4.0 * a * c
    if float(disc.detach()) < 0.0:
        return None
    sdisc = _safe_sqrt(disc, eps=1e-18)
    sign_b = -1.0 if b_val < 0.0 else 1.0
    q = -0.5 * (b + sign_b * sdisc)
    q_val = float(q.detach())

    cands = [q / c]
    if abs(q_val) > 1e-16:
        cands.append(a / q)

    for cand in cands:
        tv = float(cand.detach())
        slope = b_val + 2.0 * c_val * tv
        if tv >= t_from and slope < 0.0:
            if best_val is None or tv < best_val:
                best = cand
                best_val = tv
    return best


def _tip_time(p: torch.Tensor, v: torch.Tensor, g: torch.Tensor, e: torch.Tensor,
              r: float, most: float, off: bool):
    """Port of course-run.js tip(). Uses non-grad bisection + 1 implicit Newton step for exact grad."""
    px0, py0 = float(p[0].detach()), float(p[1].detach())
    vx0, vy0 = float(v[0].detach()), float(v[1].detach())
    gx0, gy0 = float(g[0].detach()), float(g[1].detach())
    ex0, ey0 = float(e[0].detach()), float(e[1].detach())

    def at_f(T: float) -> float:
        x = px0 + vx0 * T + 0.5 * gx0 * T * T - ex0
        y = py0 + vy0 * T + 0.5 * gy0 * T * T - ey0
        return x * x + y * y - r * r

    lo, hi = 0.0, most
    if abs(vx0) > 1e-9:
        a = (ex0 - 1.2 * r - px0) / vx0
        b = (ex0 + 1.2 * r - px0) / vx0
        lo = max(lo, 0.93 * min(a, b))
        hi = min(hi, 1.07 * max(a, b))
    elif abs(px0 - ex0) > 1.2 * r:
        return None
    if not (hi > lo):
        return None

    y0 = py0 + vy0 * lo + 0.5 * gy0 * lo * lo - ey0
    y1 = py0 + vy0 * hi + 0.5 * gy0 * hi * hi - ey0
    up = -vy0 / gy0 if gy0 != 0.0 else -1.0
    y2 = py0 + 0.5 * vy0 * up - ey0 if (lo < up < hi) else y0
    if min(y0, y1, y2) > r or max(y0, y1, y2) < -r:
        return None

    n = 14
    before = lo
    was = at_f(lo)
    free = (not off) or (was > 1e-3 * r * r)
    if free and was <= 0.0:
        free = False

    t_root = None
    for i in range(1, n + 1):
        T = lo + (hi - lo) * i / n
        now = at_f(T)
        if not free:
            free = now > 0.0
            before, was = T, now
            continue
        if now < 0.0:
            a_b, b_b = before, T
            for _ in range(30):
                c_b = 0.5 * (a_b + b_b)
                if at_f(c_b) < 0.0:
                    b_b = c_b
                else:
                    a_b = c_b
            t_root = a_b
            break
        before, was = T, now

    if t_root is None:
        return None

    # Implicit differentiation via 1 Newton step around t_root
    T0 = torch.tensor(t_root, dtype=p.dtype, device=p.device)
    dx = p[0] + v[0] * T0 + 0.5 * g[0] * T0 * T0 - e[0]
    dy = p[1] + v[1] * T0 + 0.5 * g[1] * T0 * T0 - e[1]
    f_val = dx * dx + dy * dy - r * r
    vx_t = v[0] + g[0] * T0
    vy_t = v[1] + g[1] * T0
    df_dt = 2.0 * (dx * vx_t + dy * vy_t)
    if abs(float(df_dt.detach())) > 1e-6:
        return T0 - f_val / df_dt.detach()
    return T0


def build_perturbed_world(world_dict: dict,
                          surf_deltas: dict = None,
                          global_deltas: dict = None,
                          device: torch.device = None,
                          dtype: torch.dtype = torch.float64):
    """Convert serialized observable JS world dict into differentiable torch tensors,
    applying optional learned deltas:
      surf_deltas: {
        'd_e': Tensor[K],          # additive delta to logit/raw e (clamped [0.02, 0.96])
        'd_log_drag': Tensor[K],   # multiplicative exp(d_log_drag) on drag (clamped [0, 0.4])
        'd_h': Tensor[K],          # normal shift in px
        'd_w': Tensor[K],          # angle rotation in rad
        'd_lo': Tensor[K],         # shift of start end a along -t in px
        'd_hi': Tensor[K],         # shift of end b along +t in px
      }
      global_deltas: {
        'd_log_g': scalar, 'd_tilt': scalar, 'd_turn': scalar, 'd_bite': scalar, 'd_grip': scalar
      }
    """
    dev = device or torch.device("cpu")
    g0 = torch.tensor(world_dict["g"], dtype=dtype, device=dev)
    turn = torch.tensor(float(world_dict.get("turn", 0.4)), dtype=dtype, device=dev)
    bite = torch.tensor(float(world_dict.get("bite", 1.0)), dtype=dtype, device=dev)
    grip = torch.tensor(float(world_dict.get("grip", 0.6)), dtype=dtype, device=dev)

    if global_deltas:
        if "d_log_g" in global_deltas:
            g0 = g0 * torch.exp(torch.clamp(global_deltas["d_log_g"], -0.15, 0.15))
        if "d_tilt" in global_deltas:
            dt = torch.clamp(global_deltas["d_tilt"], -0.08, 0.08)
            ct, st = torch.cos(dt), torch.sin(dt)
            g0 = torch.stack([g0[0] * ct + g0[1] * st, -g0[0] * st + g0[1] * ct])
        if "d_turn" in global_deltas:
            turn = torch.clamp(turn + global_deltas["d_turn"], 0.25, 0.95)
        if "d_bite" in global_deltas:
            bite = torch.clamp(bite + global_deltas["d_bite"], 0.35, 1.75)
        if "d_grip" in global_deltas:
            grip = torch.clamp(grip + global_deltas["d_grip"], 0.08, 1.5)

    surfs = []
    for k, s in enumerate(world_dict["surfaces"]):
        a = torch.tensor(s["a"], dtype=dtype, device=dev)
        b = torch.tensor(s["b"], dtype=dtype, device=dev)
        t_vec = torch.tensor(s["t"], dtype=dtype, device=dev)
        n_vec = torch.tensor(s["n"], dtype=dtype, device=dev)
        long_s = torch.tensor(float(s["long"]), dtype=dtype, device=dev)
        drag = torch.tensor(float(s["drag"]), dtype=dtype, device=dev)
        e_val = torch.tensor(float(s["e"]), dtype=dtype, device=dev)

        if surf_deltas is not None:
            if "d_e" in surf_deltas and surf_deltas["d_e"] is not None:
                e_val = torch.clamp(e_val + surf_deltas["d_e"][k], 0.02, 0.96)
            if "d_log_drag" in surf_deltas and surf_deltas["d_log_drag"] is not None:
                # Allow drag to move smoothly even from small base drag
                drag = torch.clamp((drag + 1e-3) * torch.exp(torch.clamp(surf_deltas["d_log_drag"][k], -2.0, 2.5)) - 1e-3, 0.0, 0.40)
            if "d_w" in surf_deltas and surf_deltas["d_w"] is not None:
                dw = torch.clamp(surf_deltas["d_w"][k], -0.12, 0.12)
                cw, sw = torch.cos(dw), torch.sin(dw)
                mid = 0.5 * (a + b)
                t_vec = torch.stack([t_vec[0] * cw - t_vec[1] * sw, t_vec[0] * sw + t_vec[1] * cw])
                n_vec = torch.stack([n_vec[0] * cw - n_vec[1] * sw, n_vec[0] * sw + n_vec[1] * cw])
                a = mid - 0.5 * long_s * t_vec
                b = mid + 0.5 * long_s * t_vec
            if "d_h" in surf_deltas and surf_deltas["d_h"] is not None:
                dh = torch.clamp(surf_deltas["d_h"][k], -12.0, 12.0)
                a = a + dh * n_vec
                b = b + dh * n_vec
            if "d_lo" in surf_deltas and surf_deltas["d_lo"] is not None and float(s["long"]) < 640.0:
                dlo = torch.clamp(surf_deltas["d_lo"][k], -20.0, 20.0)
                a = a + dlo * t_vec
                long_s = torch.clamp(long_s - dlo, 10.0, 2000.0)
            if "d_hi" in surf_deltas and surf_deltas["d_hi"] is not None and float(s["long"]) < 640.0:
                dhi = torch.clamp(surf_deltas["d_hi"][k], -20.0, 20.0)
                b = b + dhi * t_vec
                long_s = torch.clamp(long_s + dhi, 10.0, 2000.0)

        surfs.append({
            "a": a, "b": b, "t": t_vec, "n": n_vec, "long": long_s,
            "drag": drag, "e": e_val,
            "lo": float(s.get("lo", 0.0)), "hi": float(s.get("hi", 0.0)),
            "next": s.get("next", None), "prev": s.get("prev", None),
            "tip": s.get("tip", [False, False]),
            "grip": s.get("grip", None),
        })

    return {
        "surfaces": surfs,
        "g": g0,
        "r": float(world_dict["r"]),
        "turn": turn,
        "bite": bite,
        "grip": grip,
        "hop": float(world_dict.get("hop", 0.7)),
        "loss": float(world_dict.get("loss", 1.0)),
    }


def run_course_torch(world: dict, begin: dict, times_frames: list,
                     collision_fn=None, most: int = 60, until: float = float("inf")):
    """Differentiable PyTorch port of course-run.js `run(world, start, times)`.

    Args:
      world: dict from build_perturbed_world()
      begin: JS begin dict ({on, s, v} or {p, v, spin})
      times_frames: list/array of evaluation times in film frames
      collision_fn: optional callable(hit_idx, surf_idx, vn, vt, spun, is_tip, s_along, surf_long)
                    returning (d_up, d_along, d_spin) additive impulse corrections in px/frame!
    Returns:
      uv: Tensor[len(times_frames), 2] in pixel coordinates (with +0.5 offset matching js_adapter!)
      events: list of hit dicts
    """
    S = world["surfaces"]
    g = world["g"]
    dev = g.device
    dtype = g.dtype
    r = float(world["r"])
    turn = world["turn"]
    bite = world["bite"]
    world_grip = world["grip"]
    G = _safe_sqrt(_dot2(g, g), eps=1e-18)
    soft = _safe_sqrt(2.0 * G * float(world.get("hop", 0.7)), eps=1e-18)

    zero = torch.tensor(0.0, dtype=dtype, device=dev)
    t = zero
    k = 0
    n_times = len(times_frames)
    stop = min(until, float(times_frames[-1]) if n_times > 0 else 0.0)
    out = [None] * n_times
    events = []

    if begin.get("on") is not None:
        mode = "roll"
        j = int(begin["on"])
        s = torch.tensor(float(begin["s"]), dtype=dtype, device=dev)
        v_roll = torch.tensor(float(begin.get("v", 0.0)), dtype=dtype, device=dev)
        p = S[j]["a"] + S[j]["t"] * s
        v_air = torch.zeros(2, dtype=dtype, device=dev)
        u = zero
    else:
        mode = "air"
        j = None
        s = zero
        v_roll = zero
        p = torch.tensor(begin["p"], dtype=dtype, device=dev)
        v_air = torch.tensor(begin["v"], dtype=dtype, device=dev)
        u = torch.tensor(float(begin.get("spin", 0.0)), dtype=dtype, device=dev)

    bored = 0
    left = None
    last_hit_t = -1.0
    hit_count = 0

    def place(idx, s_val):
        return S[idx]["a"] + S[idx]["t"] * s_val

    def give(till_val: float, where_fn):
        nonlocal k
        while k < n_times and times_frames[k] <= till_val + 1e-12:
            dt_t = torch.tensor(float(times_frames[k]), dtype=dtype, device=dev) - t
            out[k] = where_fn(dt_t)
            k += 1

    for _ in range(most):
        t_val = float(t.detach())
        if t_val >= stop:
            break

        if mode == "air":
            hit = None
            hit_T_val = float("inf")
            for i, q in enumerate(S):
                d = p - q["a"]
                h = _dot2(d, q["n"])
                vn = _dot2(v_air, q["n"])
                gn = _dot2(g, q["n"]) * 0.5
                h_val = float(h.detach())
                t_from = 1e-7 if i == left else (float("inf") if h_val < -0.6 else -1e-9)
                if math.isinf(t_from):
                    continue
                T_cand = _down_root(h, vn, gn, t_from)
                if T_cand is None:
                    continue
                tv = float(T_cand.detach())
                if tv >= hit_T_val:
                    continue
                w_pt = p + v_air * T_cand + 0.5 * g * T_cand * T_cand
                along = _dot2(w_pt - q["a"], q["t"])
                av = float(along.detach())
                long_v = float(q["long"].detach())
                if av < -q["lo"] or av > long_v + q["hi"]:
                    continue
                T_clamped = torch.clamp(T_cand, min=0.0)
                hit = {"T": T_clamped, "i": i, "w": w_pt, "along": along, "own": None}
                hit_T_val = max(0.0, tv)

            for i, q in enumerate(S):
                if not q["tip"]:
                    continue
                for kk in (0, 1):
                    if not q["tip"][kk]:
                        continue
                    if (q["next"] if kk else q["prev"]) is not None:
                        continue
                    c_pt = q["b"] if kk else q["a"]
                    e_pt = c_pt - r * q["n"]
                    max_t = min(hit_T_val, stop - t_val)
                    T_cand = _tip_time(p, v_air, g, e_pt, r, max_t, i == left)
                    if T_cand is None:
                        continue
                    tv = float(T_cand.detach())
                    if tv >= hit_T_val:
                        continue
                    w_pt = p + v_air * T_cand + 0.5 * g * T_cand * T_cand
                    n_tip = (w_pt - e_pt) / r
                    sense_f = float((q["n"][0] * q["t"][1] - q["n"][1] * q["t"][0]).detach())
                    sense = 1.0 if sense_f >= 0.0 else -1.0
                    t_tip = torch.stack([-n_tip[1] * sense, n_tip[0] * sense])
                    own_q = dict(q)
                    own_q["n"] = n_tip
                    own_q["t"] = t_tip
                    hit = {"T": T_cand, "i": i, "w": w_pt, "along": q["long"] if kk else zero, "own": own_q}
                    hit_T_val = tv

            P0, V0 = p, v_air
            till_val = min(t_val + hit_T_val, stop) if hit is not None else stop
            give(till_val, lambda dt_q, P0=P0, V0=V0: P0 + V0 * dt_q + 0.5 * g * dt_q * dt_q)

            if hit is None or t_val + hit_T_val >= stop:
                rem = torch.tensor(stop, dtype=dtype, device=dev) - t
                v_air = V0 + g * rem
                p = P0 + V0 * rem + 0.5 * g * rem * rem
                t = torch.tensor(stop, dtype=dtype, device=dev)
                break

            T_hit = hit["T"]
            t = t + T_hit
            q = hit["own"] if hit["own"] is not None else S[hit["i"]]
            w_vel = V0 + g * T_hit
            vn = _dot2(w_vel, q["n"])
            vt = _dot2(w_vel, q["t"])
            sense_f = float((q["n"][0] * q["t"][1] - q["n"][1] * q["t"][0]).detach())
            sense = 1.0 if sense_f >= 0.0 else -1.0
            spun = u * sense

            slip = vt - spun
            q_grip = torch.tensor(float(q["grip"]), dtype=dtype, device=dev) if q["grip"] is not None else world_grip
            most_J = q_grip * (1.0 + q["e"]) * torch.abs(vn)
            need_J = bite * slip * turn / (1.0 + turn)
            # Differentiable clamp of need_J to [-most_J, most_J]
            J = torch.clamp(need_J, -most_J, most_J)
            after = vt - J
            spin0 = spun + J / turn
            up = -q["e"] * vn

            held_mag = torch.minimum(torch.abs(after), q["drag"] * (1.0 + q["e"]) * torch.abs(vn) / (1.0 + turn))
            sign_after = 1.0 if float(after.detach()) >= 0.0 else -1.0
            held = held_mag * sign_after
            along = after - held
            spin = spin0 - held

            # Optional learned per-collision impulse residual (3-tuple or 4-tuple with contact dwell d_tau in frames)!
            d_tau = None
            if collision_fn is not None:
                c_out = collision_fn(
                    hit_count, hit["i"], vn, vt, spun, hit["own"] is not None, hit["along"], q["long"]
                )
                if len(c_out) == 4:
                    d_up, d_along, d_spin, d_tau = c_out
                else:
                    d_up, d_along, d_spin = c_out
                up = torch.clamp(up + d_up, min=0.0)
                along = along + d_along
                spin = spin + d_spin

            p_after = hit["w"]
            if d_tau is not None:
                d_tau_pos = torch.clamp(d_tau, min=0.0, max=2.5)
                dt_val = float(d_tau_pos.detach())
                if dt_val > 1e-6:
                    t_cur_f = float(t.detach())
                    v_slide = 0.5 * (vt + along) * q["t"]
                    give(min(t_cur_f + dt_val, stop), lambda dt_q, W0=hit["w"], VS=v_slide: W0 + VS * dt_q)
                    if t_cur_f + dt_val >= stop:
                        rem = torch.tensor(stop, dtype=dtype, device=dev) - t
                        p = hit["w"] + v_slide * rem
                        t = torch.tensor(stop, dtype=dtype, device=dev)
                        break
                    t = t + d_tau_pos
                    p_after = hit["w"] + v_slide * d_tau_pos

            t_now_f = float(t.detach())
            bored = bored + 1 if (t_now_f - last_hit_t) < 1e-6 else 0
            last_hit_t = t_now_f
            events.append({"t": t_now_f, "on": hit["i"], "tip": hit["own"] is not None})
            hit_count += 1
            p = p_after
            left = hit["i"]

            if hit["own"] is not None:
                go = torch.maximum(up, 0.02 * _safe_sqrt(G * r))
                v_air = along * q["t"] + go * q["n"]
                u = spin * sense
            elif float(up.detach()) < float(soft.detach()) or bored > 6:
                mode = "roll"
                j = hit["i"]
                s = torch.clamp(hit["along"], min=zero, max=q["long"])
                v_roll = along
                u = along
            else:
                v_air = along * q["t"] + up * q["n"]
                u = spin * sense
            continue

        # Rolling mode on surface j
        q = S[j]
        pull = _dot2(g, q["t"]) / (1.0 + turn)
        press = -_dot2(g, q["n"]) / (1.0 + turn)
        if float(press.detach()) <= 0.0:
            mode = "air"
            p = place(j, s)
            v_air = v_roll * q["t"]
            left = j
            continue

        vf = float(v_roll.detach())
        pull_f = float(pull.detach())
        way = 1.0 if vf > 1e-9 else (-1.0 if vf < -1e-9 else (1.0 if pull_f >= 0.0 else -1.0))
        rub = q["drag"] * press
        if abs(vf) <= 1e-9 and abs(pull_f) <= float(rub.detach()):
            w_rest = place(j, s)
            give(stop, lambda _dt, w_rest=w_rest: w_rest)
            break

        a = pull - way * rub
        D = (q["long"] if way > 0.0 else zero) - s
        root = v_roll * v_roll + 2.0 * a * D
        T_ev = None
        T_ev_val = float("inf")
        over = False

        af = float(a.detach())
        if vf * af < 0.0:
            T_stop = -v_roll / a
            T_ev = T_stop
            T_ev_val = float(T_stop.detach())

        if float(root.detach()) >= 0.0:
            Df = float(D.detach())
            if abs(Df) < 1e-9:
                e_t = zero
            else:
                denom = v_roll + way * _safe_sqrt(root, eps=1e-18)
                e_t = 2.0 * D / denom
            ef = float(e_t.detach())
            if ef >= 0.0 and ef <= T_ev_val + 1e-12:
                T_ev = e_t
                T_ev_val = ef
                over = True

        s0, v0 = s, v_roll
        till_val = min(t_val + T_ev_val, stop) if T_ev is not None else stop
        give(till_val, lambda dt_x, j=j, s0=s0, v0=v0, a=a: place(j, s0 + v0 * dt_x + 0.5 * a * dt_x * dt_x))

        if T_ev is None or t_val + T_ev_val >= stop:
            rem = torch.tensor(stop, dtype=dtype, device=dev) - t
            s = s0 + v0 * rem + 0.5 * a * rem * rem
            v_roll = v0 + a * rem
            t = torch.tensor(stop, dtype=dtype, device=dev)
            p = place(j, s)
            break

        t = t + T_ev
        s = s0 + v0 * T_ev + 0.5 * a * T_ev * T_ev
        v_roll = (v0 + a * T_ev) if over else zero
        if not over:
            continue

        on_next = q["next"] if way > 0.0 else q["prev"]
        here = place(j, q["long"] if way > 0.0 else zero)
        if on_next is not None:
            o = S[on_next]
            d_a = float(torch.hypot(o["a"][0] - here[0], o["a"][1] - here[1]).detach())
            d_b = float(torch.hypot(o["b"][0] - here[0], o["b"][1] - here[1]).detach())
            is_near = d_a <= d_b
            dir_v = o["t"] if is_near else -o["t"]
            was_v = way * q["t"]
            c_cos = _dot2(was_v, dir_v)
            rises = float(_dot2(dir_v, q["n"]).detach()) > 0.0
            bend = math.acos(max(-1.0, min(1.0, float(c_cos.detach()))))
            if rises or bend < 0.02 or float((v_roll * v_roll).detach()) < float((G * r).detach()) * math.cos(bend):
                loss_k = 1.0 - float(world.get("loss", 1.0)) * (1.0 - (c_cos + turn) / (1.0 + turn)) if (rises and bend > 0.02) else torch.tensor(1.0, dtype=dtype, device=dev)
                v_roll = torch.abs(v_roll) * torch.clamp(loss_k, min=0.0) * (1.0 if is_near else -1.0)
                j = on_next
                s = zero if is_near else o["long"]
                continue

        # Leave edge
        mode = "air"
        left = j
        p = here
        speed = torch.abs(v_roll)
        flat = way * q["t"]
        sense_f = float((q["n"][0] * q["t"][1] - q["n"][1] * q["t"][0]).detach())
        sense = 1.0 if sense_f >= 0.0 else -1.0
        u = v_roll * sense

        fall = -_dot2(g, q["n"])
        slope = _dot2(g, flat)
        if float((speed * speed).detach()) < float((fall * r).detach()):
            # Slow ball turns over edge (port of lines 74-76; use detached integration for stability + exact endpoint attachment)
            x_e = 1e-3
            w_e = max(1e-4, float(speed.detach()) / r)
            c_e = w_e
            T_e = 0.0
            h_e = 0.02 * math.sqrt(r / max(1e-12, float(G.detach())))
            fall_f = float(fall.detach())
            slope_f = float(slope.detach())
            turn_f = float(turn.detach())
            grip_f = float(q["grip"]) if q["grip"] is not None else float(world_grip.detach())
            way2 = [(0.0, 0.0)]
            for _ in range(4000):
                if x_e >= 1.5:
                    break
                N_f = fall_f * math.cos(x_e) - slope_f * math.sin(x_e) - r * w_e * w_e
                if N_f <= 0.0:
                    break
                along_f = fall_f * math.sin(x_e) + slope_f * math.cos(x_e)
                hold_f = along_f * turn_f / (1.0 + turn_f)
                f_e = hold_f if (c_e >= w_e - 1e-6 * w_e and abs(hold_f) <= grip_f * N_f) else grip_f * N_f
                w_e += h_e * (along_f - f_e) / r
                c_e = w_e if f_e == hold_f else min(w_e, c_e + h_e * f_e / turn_f / r)
                if w_e <= 0.0:
                    break
                x_e += h_e * w_e
                T_e += h_e
                way2.append((T_e, x_e))

            P0 = here
            def angle_of(y_f: float) -> float:
                for idx_w, (tw, xw) in enumerate(way2):
                    if tw >= y_f:
                        if idx_w == 0:
                            return 0.0
                        ta, xa = way2[idx_w - 1]
                        return xa + (xw - xa) * (y_f - ta) / max(1e-12, tw - ta)
                return x_e

            def spot_of(dt_q):
                ang = angle_of(float(dt_q.detach()))
                return P0 + flat * (r * math.sin(ang)) + q["n"] * (-r * (1.0 - math.cos(ang)))

            give(min(t_val + T_e, stop), spot_of)
            t = t + T_e
            p = P0 + flat * (r * math.sin(x_e)) + q["n"] * (-r * (1.0 - math.cos(x_e)))
            v_air = flat * (r * w_e * math.cos(x_e)) + q["n"] * (-r * w_e * math.sin(x_e))
            u_sign = 1.0 if float(u.detach()) >= 0.0 else -1.0
            u = torch.tensor(r * c_e * u_sign, dtype=dtype, device=dev)
        else:
            v_air = speed * flat

    if mode == "roll":
        p = place(j, s)
    while k < n_times:
        out[k] = p
        k += 1

    uv = torch.stack(out, dim=0) + 0.5
    return uv, events
