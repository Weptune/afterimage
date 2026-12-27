"""Pass 7 (Priority 3): Calibrated 3D Camera Projection & Real Capture Perturbations.

Fixes two experimental control flaws identified in the independent audit:
  1. `make_calibrated_view(c)` actually uses `c["camera"]` (yaw, pitch, roll, dist, fov, look)
     identically across tracks, renderer, clicks, and scoring (while keeping legacy `make_view` intact!).
  2. `render_h264_clip_controlled(...)` applies genuine, independently verifiable capture
     perturbations (handheld micro-shake via affine shift, Gaussian blur, dropped/frozen frames,
     and H.264 CRF compression) rather than only changing the random grain seed.
"""
import math, os, subprocess
import numpy as np
from PIL import Image, ImageFilter

from sim_courses import H_FULL, W_FULL, make_view, render_empty_bg


def make_calibrated_view(c: dict):
    """Properly calibrated 3D perspective camera using c['camera'] = {yaw, pitch, roll, dist, fov, look}.
    Falls back cleanly to legacy make_view(c) ONLY if 'camera' is absent.
    Also attaches inverse plane-projection `unproject_y0(u_full, v_full) -> (x, z)` so pixel edits
    can be back-projected onto the exact 3D plank plane y=0!
    """
    cam = c.get("camera")
    if not cam:
        return make_view(c)

    mx, mz = float(cam["look"][0]), float(cam["look"][1])
    far = float(cam["dist"])
    if "focal" in cam and cam["focal"] is not None:
        focal = float(cam["focal"])
    else:
        fov_deg = float(cam["fov"])
        focal = (H_FULL / 2.0) / math.tan(math.radians(fov_deg) / 2.0)

    yaw = math.radians(float(cam.get("yaw", 0.0)))
    pitch = math.radians(float(cam.get("pitch", 0.0)))
    roll = math.radians(float(cam.get("roll", 0.0)))

    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cr, sr = math.cos(roll), math.sin(roll)

    # Build exact 3x3 rotation matrix R matching sequential (yaw -> pitch -> roll) in [X, Z, Y] basis
    # Step 1 (yaw):   X1 = X*cy - Y*sy,  Z1 = Z,             Y1 = X*sy + Y*cy
    # Step 2 (pitch): X2 = X1,           Z2 = Z1*cp - Y1*sp, Y2 = Z1*sp + Y1*cp
    # Step 3 (roll):  X3 = X2*cr - Z2*sr,Z3 = X2*sr + Z2*cr, Y3 = Y2
    Ry = np.array([[cy, 0.0, -sy], [0.0, 1.0, 0.0], [sy, 0.0, cy]], dtype=np.float64)
    Rp = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]], dtype=np.float64)
    Rr = np.array([[cr, -sr, 0.0], [sr, cr, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    R = Rr @ Rp @ Ry

    def see(p):
        arr = np.atleast_2d(np.asarray(p, dtype=np.float64))
        rel = np.stack([arr[:, 0] - mx, arr[:, 1] - mz, arr[:, 2]], axis=1)
        cam_p = rel @ R.T
        X3, Z3, Y3 = cam_p[:, 0], cam_p[:, 1], cam_p[:, 2]
        denom = np.maximum(0.1, far + Y3)
        s = focal / denom
        return np.stack([W_FULL / 2.0 + X3 * s, H_FULL / 2.0 - Z3 * s, s], axis=1)

    def unproject_y0(u_half: float, v_half: float):
        """Exact inverse projection from 640x400 half-res pixels onto the y=0 plank plane (x, z)."""
        u_f = float(u_half) * 2.0
        v_f = float(v_half) * 2.0
        xn = (u_f - W_FULL / 2.0) / focal
        zn = (H_FULL / 2.0 - v_f) / focal
        # Solve [X3 - xn*Y3 = xn*far, Z3 - zn*Y3 = zn*far] with [X, Z, 0] -> cam_p = R[:, :2] @ [dx, dz]
        A = np.array([
            [R[0, 0] - xn * R[2, 0], R[0, 1] - xn * R[2, 1]],
            [R[1, 0] - zn * R[2, 0], R[1, 1] - zn * R[2, 1]],
        ], dtype=np.float64)
        rhs = np.array([xn * far, zn * far], dtype=np.float64)
        dx, dz = np.linalg.solve(A, rhs)
        return float(mx + dx), float(mz + dz)

    see.unproject_y0 = unproject_y0
    see.camera_meta = {"mx": mx, "mz": mz, "far": far, "focal": focal, "yaw_deg": math.degrees(yaw), "pitch_deg": math.degrees(pitch), "roll_deg": math.degrees(roll)}
    return see


def unproject_legacy_view_y0(c: dict, u_half: float, v_half: float):
    """Exact inverse projection onto y=0 for legacy make_view(c) (using exact same RNG seed)."""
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
    cam_c = {"camera": {"look": (mx, mz), "dist": far, "focal": focal,
                        "yaw": math.degrees(yaw), "pitch": math.degrees(pitch), "roll": math.degrees(roll)}}
    return make_calibrated_view(cam_c).unproject_y0(u_half, v_half)


def render_h264_clip_controlled(
    mp4_path: str,
    c: dict,
    see,
    traj_480: np.ndarray,
    clip_seed: int,
    hold: int = 14,
    after: float = 0.35,
    perturbation: dict = None,
) -> dict:
    """Render 1280x800 H.264 clip with optional REAL capture perturbations:
      perturbation = {
        'shake_px': float (full-res px std of smooth handheld shake, e.g. 2.2),
        'blur_sigma': float (Gaussian blur sigma in full-res px, e.g. 1.0),
        'drop_rate': float (fraction of moving frames dropped/repeated, e.g. 0.06),
        'crf': int (H.264 CRF, e.g. 30 vs clean 22),
        'extra_noise': float (additional sensor noise std, e.g. 3.0),
      }
    Returns an audit dictionary verifying what perturbations were actually applied!
    """
    pert = perturbation or {}
    shake_px = float(pert.get("shake_px", 0.0))
    blur_sigma = float(pert.get("blur_sigma", 0.0))
    drop_rate = float(pert.get("drop_rate", 0.0))
    crf = int(pert.get("crf", 22))
    extra_noise = float(pert.get("extra_noise", 0.0))

    bg_rgba = render_empty_bg(c, see, half_res=False)
    base_rgb = bg_rgba[:, :, :3].copy()
    r = np.random.default_rng(clip_seed)
    o = np.random.default_rng(c["seed"] + 3)
    shutter = float(o.uniform(0.1, 0.45))
    noise = float(o.uniform(2.0, 5.5)) + extra_noise
    fps = c["fps"]
    step = 480 // fps
    R = c["size"] / 2.0
    n_frames = hold + (len(traj_480) - 1) // step + 1 + int(after * fps)

    ball_palette = [(200, 40, 40), (240, 140, 30), (230, 200, 60), (30, 90, 200),
                    (60, 160, 60), (240, 235, 235), (40, 35, 35), (170, 60, 150)]
    bcol = np.array(ball_palette[int(np.random.default_rng(c["seed"] + 2 * 10**6).integers(len(ball_palette)))], dtype=np.float32)

    cmd = [
        "ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{W_FULL}x{H_FULL}", "-r", str(fps), "-i", "-",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf), "-pix_fmt", "yuv420p", mp4_path,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    grain_bank = [r.normal(0, noise, (H_FULL, W_FULL, 1)).astype(np.float32) for _ in range(4)]

    # Smooth AR(1) handheld camera micro-shake trajectory (only active when shake_px > 0)
    sh_rng = np.random.default_rng(clip_seed + 99991)
    sh_xy = np.zeros((n_frames, 2), dtype=np.float64)
    if shake_px > 0.0:
        cur = np.zeros(2, dtype=np.float64)
        for i in range(n_frames):
            cur = 0.85 * cur + math.sqrt(1.0 - 0.85 ** 2) * sh_rng.normal(0.0, shake_px, 2)
            sh_xy[i] = cur

    n_dropped = 0
    prev_frame_bytes = None
    sample_mid_frame = None

    for i in range(n_frames):
        # Genuine dropped/repeated frame in moving portion (never drop initial hold!)
        if drop_rate > 0.0 and i >= hold + 3 and prev_frame_bytes is not None and sh_rng.random() < drop_rate:
            proc.stdin.write(prev_frame_bytes)
            n_dropped += 1
            continue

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

        # Apply REAL optical/camera perturbations (shake + blur) before sensor grain + H.264 encode!
        if shake_px > 0.0 or blur_sigma > 0.0:
            pil = Image.fromarray(img)
            if shake_px > 0.0:
                dx_s, dy_s = float(sh_xy[i, 0]), float(sh_xy[i, 1])
                pil = pil.transform((W_FULL, H_FULL), Image.AFFINE, (1.0, 0.0, -dx_s, 0.0, 1.0, -dy_s), resample=Image.BILINEAR)
            if blur_sigma > 0.0:
                pil = pil.filter(ImageFilter.GaussianBlur(radius=blur_sigma))
            img = np.asarray(pil, dtype=np.uint8)

        noisy = np.clip(img.astype(np.float32) + grain_bank[i % len(grain_bank)], 0, 255).astype(np.uint8)
        if i == n_frames // 2:
            sample_mid_frame = noisy.copy()
        fb = noisy.tobytes()
        prev_frame_bytes = fb
        proc.stdin.write(fb)

    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed with code {rc}")
    return {
        "n_frames": n_frames,
        "n_frames_dropped": n_dropped,
        "applied_shake_rms_px": round(float(np.sqrt(np.mean(np.sum(sh_xy ** 2, axis=1)))), 3),
        "blur_sigma": blur_sigma,
        "crf": crf,
        "file_size_bytes": os.path.getsize(mp4_path),
        "mid_frame_mean": round(float(sample_mid_frame.mean()), 3) if sample_mid_frame is not None else 0.0,
    }
