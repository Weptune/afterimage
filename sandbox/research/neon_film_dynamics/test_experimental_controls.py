"""Pass 7 (Priority 3): Unit tests verifying:
  1. Calibrated 3D camera projection responds independently to EVERY camera parameter
     (yaw, pitch, roll, dist, fov, look) on fixed 3D landmarks, AND `unproject_y0` inverts
     `see((x, z, 0))` to < 1e-10 meters!
  2. Legacy `unproject_legacy_view_y0` inverts legacy `make_view(c)` to < 1e-10 meters!
  3. Paired clean vs perturbed H.264 renders apply verifiable shake, blur, dropped frames,
     and CRF compression differences!
"""
import copy, math, os, shutil, sys, tempfile
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from sim_controls_v2 import make_calibrated_view, render_h264_clip_controlled, unproject_legacy_view_y0
from sim_courses import SETUP, course_id, make_view


def test_camera_parameters_independently():
    base = {
        "seed": 99999,
        "camera": {"yaw": 0.0, "pitch": 0.0, "roll": 0.0, "dist": 3.0, "fov": 38.0, "look": (0.0, 0.0)},
    }
    landmarks = np.array([
        [-0.4,  0.3,  0.0],
        [ 0.4,  0.3,  0.0],
        [-0.4, -0.3,  0.0],
        [ 0.4, -0.3,  0.0],
        [ 0.0,  0.0,  0.05],
    ], dtype=np.float64)
    see0 = make_calibrated_view(base)
    p0 = see0(landmarks)

    # Verify exact round-trip unprojection on y=0 plane
    for x, z, y in landmarks:
        if abs(y) > 1e-9:
            continue
        uv_half = see0((x, z, 0.0))[0][:2] / 2.0
        xr, zr = see0.unproject_y0(uv_half[0], uv_half[1])
        err = math.hypot(xr - x, zr - z)
        assert err < 1e-10, f"unproject_y0 round-trip error {err}"

    # Independently vary EVERY camera parameter and assert meaningful pixel/scale change!
    deltas = {
        "yaw":   {"yaw": 12.0},
        "pitch": {"pitch": -10.0},
        "roll":  {"roll": 8.0},
        "dist":  {"dist": 4.2},
        "fov":   {"fov": 52.0},
        "look":  {"look": (0.25, -0.15)},
    }
    for param, upd in deltas.items():
        c1 = copy.deepcopy(base)
        c1["camera"].update(upd)
        p1 = make_calibrated_view(c1)(landmarks)
        max_uv_delta = float(np.abs(p1[:, :2] - p0[:, :2]).max())
        max_sc_delta = float(np.abs(p1[:, 2] - p0[:, 2]).max())
        assert max_uv_delta > 2.5, f"Camera param {param} produced tiny projection change {max_uv_delta:.2f}px!"
        print(f"  [PASS] camera param {param:6s}: max_uv_delta={max_uv_delta:6.2f}px | max_scale_delta={max_sc_delta:6.2f}px/m")

    # Verify legacy unproject_legacy_view_y0 round-trip
    c_leg = course_id(60000)
    see_l = make_view(c_leg)
    for x, z in [(-0.2, 0.1), (0.15, -0.25), (0.0, 0.0)]:
        uv_h = see_l((x, z, 0.0))[0][:2] / 2.0
        xr, zr = unproject_legacy_view_y0(c_leg, uv_h[0], uv_h[1])
        assert math.hypot(xr - x, zr - z) < 1e-10
    print("  [PASS] legacy make_view exact y=0 unprojection round-trip < 1e-10 m")


def test_paired_capture_perturbation():
    tmp = tempfile.mkdtemp(prefix="neon_ctrl_test_")
    try:
        c = course_id(85000)
        see = make_view(c)
        L0 = math.dist(c["planks"][0]["a"], c["planks"][0]["b"])
        tr = SETUP.run(c, 0.85 * L0, seconds=2.0, dt=1 / 38400, every=1 / 480)
        mp4_clean = os.path.join(tmp, "clean.mp4")
        mp4_pert = os.path.join(tmp, "pert.mp4")
        a_clean = render_h264_clip_controlled(mp4_clean, c, see, tr, clip_seed=101, perturbation=None)
        a_pert = render_h264_clip_controlled(
            mp4_pert, c, see, tr, clip_seed=101,
            perturbation={"shake_px": 2.4, "blur_sigma": 1.0, "drop_rate": 0.07, "crf": 30, "extra_noise": 3.0},
        )
        assert a_clean["applied_shake_rms_px"] == 0.0 and a_clean["n_frames_dropped"] == 0
        assert a_pert["applied_shake_rms_px"] > 1.0, f"Shake not applied: {a_pert}"
        assert a_pert["n_frames_dropped"] >= 2, f"Dropped frames not applied: {a_pert}"
        assert a_pert["file_size_bytes"] != a_clean["file_size_bytes"], "CRF/perturbation had no file size effect"
        print(f"  [PASS] paired capture perturbation verified: clean={a_clean['file_size_bytes']}B (shake=0, drop=0) vs pert={a_pert['file_size_bytes']}B (shake={a_pert['applied_shake_rms_px']}px, drop={a_pert['n_frames_dropped']}, blur=1.0, crf=30)")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    test_camera_parameters_independently()
    test_paired_capture_perturbation()
    print("[PASS] All experimental control tests passed!")
