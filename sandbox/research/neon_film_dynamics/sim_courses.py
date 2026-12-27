"""Leakage-free MuJoCo course simulator, perspective camera, synthetic empty-scene renderer,
realistic track simulator, and optional H.264 clip renderer for paired video validation.

Does NOT modify shipping sandbox/benchmark/course/setup.py or film.py.
Uses exact dt=1/38400 MuJoCo physics verified by check_parity.py.
"""
import importlib.util, json, math, os, subprocess, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from PIL import Image, ImageDraw

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
SETUP_PATH = os.path.join(REPO, "sandbox", "benchmark", "course", "setup.py")

def _load_setup():
    spec = importlib.util.spec_from_file_location("course_setup", SETUP_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

SETUP = _load_setup()
W_FULL, H_FULL = 1280, 800
W_HALF, H_HALF = 640, 400
T_HZ = 60
T_HORIZON = 4.0
T_STEPS = int(round(T_HORIZON * T_HZ)) + 1  # 241 fixed query timestamps: 0.0 .. 4.0s
T_GRID = np.linspace(0.0, T_HORIZON, T_STEPS, dtype=np.float64)


def course_id(seed: int) -> dict:
    """Standard in-distribution course using exact shipping setup.course(seed)."""
    c = SETUP.course(int(seed))
    c["regime"] = "id"
    return c


def course_ood(seed: int) -> dict:
    """Generalization-dev OOD course: held-out topology/geometry and material extremes.
    Simulated with the exact same MuJoCo setup.run() physics.
    """
    r = np.random.default_rng(int(seed))
    u = r.uniform
    size = float(u(0.016, 0.045))
    solid = r.random() < 0.65
    way = 1
    planks = []
    x, z = 0.0, 0.0
    # Hold out 4-plank courses (50%) and steeper/wider-drop 2-3 plank courses (50%)
    ood_kind = int(r.integers(0, 3))
    n = 4 if ood_kind == 0 else int(r.integers(2, 4))
    for k in range(n):
        long = float(u(0.16, 0.44))
        if ood_kind == 1:
            deg = float(u(18.0, 23.0))  # steeper slopes than ID (5..20)
        else:
            deg = float(u(6.0, 20.0)) if (k or n > 1) else float(u(9.0, 21.0))
        a = math.radians(deg)
        x1, z1 = x + way * long * math.cos(a), z - long * math.sin(a)
        if ood_kind == 2:
            # Out-of-range bounce and drag
            e = float(u(0.08, 0.15) if r.random() < 0.5 else u(0.65, 0.78))
            drag = float(u(0.0015, 0.003) if r.random() < 0.5 else u(0.03, 0.05))
        else:
            e = float(u(0.14, 0.68))
            drag = float(np.exp(u(math.log(0.0025), math.log(0.035))))
        planks.append(dict(a=(x, z), b=(x1, z1), e=e, drag=drag))
        turn = r.random() < 0.6
        drop = float(u(0.14, 0.21)) if ood_kind == 1 else float(u(0.06, 0.16))
        gap = float(u(0.0, 0.05))
        if turn:
            x, z, way = x1 + way * float(u(0.08, 0.20)), z1 - drop, -way
        else:
            x, z = x1 + way * gap, z1 - drop
    floor = min(p["b"][1] for p in planks) - float(u(0.08, 0.28))
    xs = [q for p in planks for q in (p["a"][0], p["b"][0])]
    lo, hi = min(xs) - 0.5, max(xs) + 0.5
    f_e = float(u(0.12, 0.78)) if ood_kind == 2 else float(u(0.2, 0.7))
    f_drag = float(u(0.005, 0.075)) if ood_kind == 2 else float(np.exp(u(math.log(0.01), math.log(0.06))))
    planks.append(dict(a=(lo - 1, floor), b=(hi + 1, floor), e=f_e, drag=f_drag))
    grip = float(u(0.25, 0.95)) if ood_kind == 2 else float(u(0.35, 0.9))
    return dict(
        seed=int(seed),
        size=size,
        inertia=0.4 if solid else 0.667,
        planks=planks,
        floor=floor,
        grip=grip,
        fps=int(r.choice([60, 60, 120])),
        regime=["ood_4plank", "ood_steep_drop", "ood_materials"][ood_kind],
    )


def make_view(c: dict):
    """Exact perspective camera projection from benchmark/course/film.py."""
    r = np.random.default_rng(c["seed"] + 5 * 10**6)
    P = c["planks"][:-1]
    xs = [q[0] for p in P for q in (p["a"], p["b"])]
    zs = [q[1] for p in P for q in (p["a"], p["b"])] + [c["floor"]]
    way = 1 if c["planks"][-2]["b"][0] > c["planks"][-2]["a"][0] else -1
    x0 = min(xs) - 0.05 - (0.25 if way < 0 else 0.0)
    x1 = max(xs) + 0.05 + (0.25 if way > 0 else 0.0)
    z0, z1 = min(zs) - 0.05, max(zs) + 0.10
    mx, mz = (x0 + x1) / 2.0, (z0 + z1) / 2.0
    focal = float(r.uniform(1000, 1250))
    far = max((x1 - x0) * focal / W_FULL, (z1 - z0) * focal / H_FULL) * float(r.uniform(1.02, 1.2))
    ang = lambda s: math.radians(float(r.normal(0, s)))
    yaw, pitch, roll = ang(1.5), ang(1.5), ang(0.8)
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cr, sr = math.cos(roll), math.sin(roll)

    def see(p):
        p = np.atleast_2d(np.asarray(p, float))
        X, Z, Y = p[:, 0] - mx, p[:, 1] - mz, p[:, 2]
        X, Y = X * cy - Y * sy, X * sy + Y * cy
        Z, Y = Z * cp - Y * sp, Z * sp + Y * cp
        X, Z = X * cr - Z * sr, X * sr + Z * cr
        s = focal / (far + Y)
        return np.stack([W_FULL / 2.0 + X * s, H_FULL / 2.0 - Z * s, s], 1)

    return see


def render_empty_bg(c: dict, see, half_res: bool = True) -> np.ndarray:
    """Fast PIL+NumPy synthetic background image matching film.py's corrected plank geometry.
    Returns RGBA uint8 array of shape (H, W, 4). Used both for plankEnds/plankAt in track pilot
    and as base frame for the paired H.264 video check.
    """
    W, H = (W_HALF, H_HALF) if half_res else (W_FULL, H_FULL)
    div = 2.0 if half_res else 1.0
    r = np.random.default_rng(c["seed"] + 10**6)
    pick = lambda *q: tuple(int(v) for v in q[int(r.integers(len(q)))])
    wall_col = pick((212, 208, 205), (190, 175, 150), (160, 180, 190), (105, 95, 90))
    img = Image.new("RGB", (W, H), wall_col)
    draw = ImageDraw.Draw(img)

    def proj(pts):
        q = see(pts)[:, :2] / div
        return [(float(u), float(v)) for u, v in q]

    planks = c["planks"]
    lo, hi = planks[0]["a"][0] - 0.6, planks[0]["a"][0] + 1.0
    # Background clutter rectangles (matches film.py)
    for _ in range(int(r.integers(1, 6))):
        x = float(r.uniform(lo, hi))
        z = float(r.uniform(c["floor"], 0.2))
        w = float(r.uniform(0.03, 0.2))
        h = float(r.uniform(0.03, 0.2))
        col = tuple(int(v) for v in r.uniform(30, 230, 3))
        draw.polygon(proj([(x, z, 0.3), (x + w, z, 0.3), (x + w, z + h, 0.3), (x, z + h, 0.3)]), fill=col)

    # Table / floor
    f = planks[-1]
    wood = pick((185, 140, 95), (130, 90, 60), (190, 185, 175), (80, 75, 70), (60, 120, 110))
    a = (max(f["a"][0], lo - 0.6), f["a"][1])
    b = (min(f["b"][0], hi + 0.6), f["b"][1])
    draw.polygon(proj([(*a, 0.3), (*b, 0.3), (*b, -0.25), (*a, -0.25)]), fill=wood)
    wood_dark = tuple(int(v * 0.55) for v in wood)
    draw.polygon(proj([(*a, -0.25), (*b, -0.25), (b[0], b[1] - 0.5, -0.25), (a[0], a[1] - 0.5, -0.25)]), fill=wood_dark)

    # Planks + supports with corrected underside visibility (matches 1fac6e2 film.py)
    card = np.array(pick((160, 110, 60), (210, 205, 200), (160, 60, 60), (40, 80, 120)), dtype=float)
    deep = float(r.uniform(0.004, 0.012))
    for p in planks[:-1]:
        pa, pb = p["a"], p["b"]
        stand = tuple(int(v) for v in r.uniform(40, 200, 3))
        own = np.clip(card + r.normal(0, 12, 3), 0, 255)
        own_t = tuple(int(v) for v in own)
        own_dark = tuple(int(v * 0.55) for v in own)
        for s in (0.15, 0.85):
            sx = pa[0] + (pb[0] - pa[0]) * s
            sz = pa[1] + (pb[1] - pa[1]) * s
            draw.polygon(
                proj([(sx - 0.006, sz - deep, 0.045), (sx + 0.006, sz - deep, 0.045),
                      (sx + 0.006, c["floor"], 0.045), (sx - 0.006, c["floor"], 0.045)]),
                fill=stand,
            )
        c0 = ((pa[0] + pb[0]) / 2.0, (pa[1] + pb[1]) / 2.0 - deep)
        low = deep if see([(*c0, 0.04)])[0][1] > see([(*c0, -0.04)])[0][1] else 0.0
        draw.polygon(
            proj([(pa[0], pa[1] - low, 0.04), (pb[0], pb[1] - low, 0.04),
                  (pb[0], pb[1] - low, -0.04), (pa[0], pa[1] - low, -0.04)]),
            fill=own_t,
        )
        draw.polygon(
            proj([(*pa, -0.04), (*pb, -0.04), (pb[0], pb[1] - deep, -0.04), (pa[0], pa[1] - deep, -0.04)]),
            fill=own_dark,
        )

    arr = np.array(img, dtype=np.float32)
    # Add mild realistic texture + sensor noise
    arr = np.clip(arr + r.normal(0, 3.0, (H, W, 3)), 0, 255).astype(np.uint8)
    rgba = np.empty((H, W, 4), dtype=np.uint8)
    rgba[:, :, :3] = arr
    rgba[:, :, 3] = 255
    return rgba


def render_h264_clip(mp4_path: str, c: dict, see, traj_480: np.ndarray, clip_seed: int, hold: int = 14, after: float = 0.35):
    """Render an actual 1280x800 H.264 MP4 movie for paired real-tracker validation (no cv2 needed)."""
    bg_rgba = render_empty_bg(c, see, half_res=False)
    base_rgb = bg_rgba[:, :, :3].copy()
    r = np.random.default_rng(clip_seed)
    o = np.random.default_rng(c["seed"] + 3)
    shutter = float(o.uniform(0.1, 0.45))
    noise = float(o.uniform(2.0, 5.5))
    fps = c["fps"]
    step = 480 // fps
    R = c["size"] / 2.0
    n_frames = hold + (len(traj_480) - 1) // step + 1 + int(after * fps)
    # Distinct ball color contrasting with background
    ball_palette = [(200, 40, 40), (240, 140, 30), (230, 200, 60), (30, 90, 200),
                    (60, 160, 60), (240, 235, 235), (40, 35, 35), (170, 60, 150)]
    bcol = np.array(ball_palette[int(np.random.default_rng(c["seed"] + 2 * 10**6).integers(len(ball_palette)))], dtype=np.float32)

    cmd = [
        "ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{W_FULL}x{H_FULL}", "-r", str(fps), "-i", "-",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "22", "-pix_fmt", "yuv420p", mp4_path,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    grain_bank = [r.normal(0, noise, (H_FULL, W_FULL, 1)).astype(np.float32) for _ in range(3)]
    yy_full, xx_full = None, None
    for i in range(n_frames):
        k = (i - hold) * step
        spots = []
        for s in np.linspace(0.0, shutter * step, 4):
            f = float(np.clip(k + s, 0, len(traj_480) - 1))
            a_idx, b_idx = int(f), min(int(f) + 1, len(traj_480) - 1)
            q = traj_480[a_idx] + (traj_480[b_idx] - traj_480[a_idx]) * (f - a_idx)
            u, v, s1 = see((q[1], q[2], 0.0))[0]
            spots.append((u, v, s1 * R))
        img = base_rgb.copy()
        x0 = max(0, int(min(s[0] - s[2] for s in spots)) - 4)
        x1 = min(W_FULL, int(max(s[0] + s[2] for s in spots)) + 5)
        y0 = max(0, int(min(s[1] - s[2] for s in spots)) - 4)
        y1 = min(H_FULL, int(max(s[1] + s[2] for s in spots)) + 5)
        if x1 > x0 + 2 and y1 > y0 + 2:
            patch = img[y0:y1, x0:x1].astype(np.float32)
            acc = np.zeros_like(patch)
            yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
            for u, v, rad in spots:
                dx = (xx - u) / max(1.0, rad)
                dy = (yy - v) / max(1.0, rad)
                r2 = dx * dx + dy * dy
                alpha = np.clip((1.0 - np.sqrt(np.clip(r2, 0.0, 4.0))) * rad / 1.5, 0.0, 1.0)[..., None]
                z = np.sqrt(np.clip(1.0 - r2, 0.0, 1.0))
                shade = (0.45 + 0.6 * np.clip(-0.4 * dx - 0.6 * dy + 0.65 * z, 0.0, 1.0))[..., None]
                ball_rgb = np.clip(bcol[None, None, :] * shade, 0, 255)
                acc += patch * (1.0 - alpha) + ball_rgb * alpha
            img[y0:y1, x0:x1] = np.clip(acc / len(spots), 0, 255).astype(np.uint8)
        noisy = np.clip(img.astype(np.float32) + grain_bank[i % 3], 0, 255).astype(np.uint8)
        proc.stdin.write(noisy.tobytes())
    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed with code {rc}")


def simulate_track(c: dict, see, traj_480: np.ndarray, track_seed: int, hold: int = 14) -> list:
    """Realistic noisy tracker output (in 640x400 pixel coords, matching readFilm().points):
    Includes 14-frame hold, shutter motion-blur averaging, Gaussian pixel noise, mild AR(1) drift,
    1-3% dropped frames, rare 1-frame outlier jitter, and radius noise.
    """
    r = np.random.default_rng(track_seed)
    fps = c["fps"]
    step = 480 // fps
    R = c["size"] / 2.0
    shutter = float(r.uniform(0.1, 0.45))
    # Calibrated to real readFilm() H.264 tracker stats (median ~0.22-0.28 px radial error)
    sigma_px = float(r.uniform(0.12, 0.26))
    drop_rate = float(r.uniform(0.003, 0.02))
    n_frames = hold + (len(traj_480) - 1) // step + 1
    drift = np.zeros(2, dtype=np.float64)
    rad_bias = float(r.normal(0.0, 0.15))
    points = []
    for i in range(n_frames):
        k = (i - hold) * step
        spots = []
        for s in np.linspace(0.0, shutter * step, 4):
            f = float(np.clip(k + s, 0, len(traj_480) - 1))
            a_idx, b_idx = int(f), min(int(f) + 1, len(traj_480) - 1)
            q = traj_480[a_idx] + (traj_480[b_idx] - traj_480[a_idx]) * (f - a_idx)
            u, v, s1 = see((q[1], q[2], 0.0))[0]
            spots.append((u / 2.0, v / 2.0, s1 * R / 2.0))
        u_mean = float(np.mean([s[0] for s in spots]))
        v_mean = float(np.mean([s[1] for s in spots]))
        r_mean = float(np.mean([s[2] for s in spots]))
        # Out of picture -> not tracked
        if u_mean < 4.0 or u_mean > W_HALF - 4.0 or v_mean < 2.0 or v_mean > H_HALF - 4.0:
            points.append(None)
            continue
        # Occasional dropped frame (never drop during initial hold so start is visible)
        if i >= hold + 3 and r.random() < drop_rate:
            points.append(None)
            continue
        drift = 0.92 * drift + np.sqrt(1.0 - 0.92**2) * r.normal(0.0, 0.08, 2)
        jitter = r.normal(0.0, sigma_px, 2)
        if i >= hold + 3 and r.random() < 0.002:
            jitter += r.normal(0.0, 1.2, 2)  # rare tracker blip
        # Convert from pixel-center to tracker .x/.y convention (score.mjs adds +0.5)
        points.append({
            "x": round(u_mean - 0.5 + drift[0] + jitter[0], 3),
            "y": round(v_mean - 0.5 + drift[1] + jitter[1], 3),
            "r": round(max(2.0, r_mean + rad_bias + float(r.normal(0.0, 0.12))), 3),
        })
    return points


def resample_truth_on_grid(see, traj_480: np.ndarray, t_grid: np.ndarray = T_GRID):
    """Interpolate MuJoCo 480 Hz trajectory onto fixed T_GRID (0..4.0s @ 60 Hz) in 640x400 px
    and compute visibility mask strictly for target scoring (NEVER passed to inference!).
    """
    t_raw = traj_480[:, 0]
    t_end = float(t_raw[-1])
    x_interp = np.interp(t_grid, t_raw, traj_480[:, 1])
    z_interp = np.interp(t_grid, t_raw, traj_480[:, 2])
    pts_3d = np.stack([x_interp, z_interp, np.zeros_like(x_interp)], axis=1)
    uv = see(pts_3d)[:, :2] / 2.0  # [T, 2] in 640x400 pixels

    # Visible until the ball leaves picture [4, 636] x [-inf, 396] or trajectory stops
    in_bounds = (uv[:, 0] >= 4.0) & (uv[:, 0] <= 636.0) & (uv[:, 1] <= 396.0)
    out_idx = np.flatnonzero(~in_bounds)
    vis = np.ones(len(t_grid), dtype=bool)
    if len(out_idx) > 0:
        vis[out_idx[0]:] = False
    vis &= (t_grid <= t_end + 1e-6)
    return uv.astype(np.float32), vis, t_end


def layout_fingerprint(c: dict) -> str:
    """Rounded geometric signature for near-duplicate base layout detection across splits."""
    parts = [f"n{len(c['planks'])-1}"]
    for p in c["planks"][:-1]:
        ax, az = round(p["a"][0] * 20), round(p["a"][1] * 20)
        bx, bz = round(p["b"][0] * 20), round(p["b"][1] * 20)
        parts.append(f"{ax},{az}:{bx},{bz}")
    return "|".join(parts)


def generate_one_course(args):
    """Worker function: simulates one base course (Demo 1, Demo 2 halfway, 3 unseen starts, 3 moved planks)
    with exact MuJoCo dt=1/38400 physics. Returns strictly separated observable dict and hidden target dict.
    """
    seed, regime = args
    c = course_id(seed) if regime == "id" else course_ood(seed)
    see = make_view(c)
    P = c["planks"]
    L0 = math.dist(P[0]["a"], P[0]["b"])
    share1 = float(np.random.default_rng(seed + 555).uniform(0.75, 0.98))
    scale = float(see((0.0, 0.0, 0.0))[0][2]) / 2.0

    dot = lambda x, z: [round(float(q), 3) for q in see((x, z, 0.0))[0][:2] / 2.0]
    ends = lambda p: [dot(*p["a"]), dot(*p["b"])]

    # Demo 1 (observed)
    t_demo1 = SETUP.run(c, share1 * L0, seconds=4.2, dt=1 / 38400, every=1 / 480)
    pts_demo1 = simulate_track(c, see, t_demo1, track_seed=seed * 10 + 1)

    # Demo 2 (halfway 50% release — only used when acquisition policy requests it; NEVER evaluated!)
    t_demo2 = SETUP.run(c, 0.50 * L0, seconds=4.2, dt=1 / 38400, every=1 / 480)
    pts_demo2 = simulate_track(c, see, t_demo2, track_seed=seed * 10 + 2)

    # Empty background image (640x400 RGBA bytes) for plankEnds/plankAt
    bg_rgba = render_empty_bg(c, see, half_res=True)

    # Noisy user clicks on planks & table (matches film.py: N(0, 3 px))
    r_q = np.random.default_rng(seed + 777)
    mid0 = (P[0]["a"][0] + P[0]["b"][0]) / 2.0
    table_click = [round(float(v + r_q.normal(0, 3.0)), 1) for v in dot(mid0, c["floor"])]
    plank_ends = [ends(p) for p in P[:-1]]
    plank_clicks = [[round(float(v + r_q.normal(0, 3.0)), 1) for v in np.mean(pe, 0)] for pe in plank_ends]

    # Evaluation queries: 3 unseen starts (35%, 65%, 80% — strictly excluding 50% halfway!) + 3 moved planks
    queries_obs = []
    queries_tgt = []

    for q_idx, s_frac in enumerate((0.35, 0.65, 0.80)):
        t_q = SETUP.run(c, s_frac * L0, seconds=4.2, dt=1 / 38400, every=1 / 480)
        uv_true, vis_true, t_end = resample_truth_on_grid(see, t_q)
        # Observable user input: clicked start position on plank 1 (from t=0 ball center)
        start_px = [round(float(uv_true[0, 0]), 3), round(float(uv_true[0, 1]), 3)]
        queries_obs.append({
            "qid": q_idx,
            "kind": "start",
            "share": s_frac,
            "start_px": start_px,
        })
        queries_tgt.append({
            "qid": q_idx,
            "kind": "start",
            "uv_true": uv_true.tolist(),
            "vis_true": vis_true.tolist(),
            "t_end": round(t_end, 4),
        })

    for m_idx in range(3):
        k = int(r_q.integers(0, len(P) - 1))
        a_arr = np.array(P[k]["a"], dtype=float)
        b_arr = np.array(P[k]["b"], dtype=float)
        m_pt = (a_arr + b_arr) / 2.0 + r_q.uniform(-0.05, 0.05, 2)
        d_vec = (b_arr - a_arr) / 2.0
        w_ang = math.radians(float(r_q.uniform(-6.0, 6.0)))
        d_rot = np.array([
            d_vec[0] * math.cos(w_ang) - d_vec[1] * math.sin(w_ang),
            d_vec[0] * math.sin(w_ang) + d_vec[1] * math.cos(w_ang),
        ])
        if k == 0 and d_rot[1] > -0.03 * abs(d_rot[0]):
            d_rot[1] = -0.05 * abs(d_rot[0])
        new_P = [dict(p) for p in P]
        new_P[k]["a"] = tuple(map(float, m_pt - d_rot))
        new_P[k]["b"] = tuple(map(float, m_pt + d_rot))
        t_q = SETUP.run(c, share1 * L0, seconds=4.2, dt=1 / 38400, every=1 / 480, planks=new_P)
        uv_true, vis_true, t_end = resample_truth_on_grid(see, t_q)
        qid = 3 + m_idx
        queries_obs.append({
            "qid": qid,
            "kind": "moved",
            "plank_idx": k,
            "old_ends": ends(P[k]),
            "new_ends": ends(new_P[k]),
        })
        queries_tgt.append({
            "qid": qid,
            "kind": "moved",
            "uv_true": uv_true.tolist(),
            "vis_true": vis_true.tolist(),
            "t_end": round(t_end, 4),
        })

    # Observable package (ZERO hidden truth!)
    obs_pkg = {
        "seed": seed,
        "regime": c["regime"],
        "layout_fp": layout_fingerprint(c),
        "fps": c["fps"],
        "size": c["size"],
        "inside": "hollow" if c["inertia"] > 0.5 else "solid",
        "n_planks_geom": len(P) - 1,
        "points_demo1": pts_demo1,
        "points_demo2": pts_demo2,
        "plank_ends_for_match": plank_ends,  # used ONLY like score.mjs to match user clicks to untouched planks
        "plank_clicks": plank_clicks,
        "table_click": table_click,
        "queries": queries_obs,
    }
    # Hidden target package (kept strictly separate; never enters model inputs)
    tgt_pkg = {
        "seed": seed,
        "regime": c["regime"],
        "scale": scale,
        "true_planks": P,
        "true_grip": c["grip"],
        "true_inertia": c["inertia"],
        "queries": queries_tgt,
    }
    return obs_pkg, tgt_pkg, bg_rgba


if __name__ == "__main__":
    # Quick single-course smoke check
    import time
    t0 = time.perf_counter()
    obs, tgt, bg = generate_one_course((50000, "id"))
    dt_s = time.perf_counter() - t0
    n_valid = sum(1 for p in obs["points_demo1"] if p is not None)
    print(f"Generated seed 50000 in {dt_s:.2f}s | planks={obs['n_planks_geom']} fps={obs['fps']} "
          f"demo1_valid={n_valid}/{len(obs['points_demo1'])} bg={bg.shape} scale={tgt['scale']:.1f}px/m")
