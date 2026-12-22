"""Task 1 Simulator Speed & 1,000-Clip Parity Benchmark.

Compares 4 backends with honest end-to-end timing (including host<->device transfers and COM extraction):
  1. Python `mj_step` + Python `mjcb_passive` callback (reference truth)
  2. Native `mujoco.rollout` (no hidden effects, `nthread=1, 6, 12`)
  3. Compiled C `passive_cb.dll` + `mujoco.rollout` (with active compositional effects, `nthread=1, 6, 12`)
  4. `mujoco_warp` on RTX 3050 GPU via isolated `.venv-warp` (`nworld=64, 256, 1024`, including H2D/D2H)

Also runs a clean 1,000-clip parity verification across 5 standard MuJoCo machines + 5 procedural
articulated machines (`machine_gen.py`) with 0..3 compositional terms and random smooth fields,
comparing compiled C `passive_cb.dll + mujoco.rollout` against Python CPU `mj_step + mjcb_passive`.
"""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import mujoco as mj
import mujoco.rollout as mj_rollout
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from blind_panel import excitation, path
from v2_adapter import moving_bodies
from hidden.effects import EffectSet, sample_effect_set
from hidden.fast_sim import build_control_array, load_passive_dll, rollout_tracks_c
from hidden.machine_gen import generate_machine

WORKTREE_ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = WORKTREE_ROOT / "docs" / "evidence" / "afterimage-hidden-mechanisms"
WARP_PY = WORKTREE_ROOT / ".venv-warp" / "Scripts" / "python.exe"


def _rollout_py_ref(
    m: mj.MjModel,
    fx: EffectSet | None,
    ticks: np.ndarray,
    ctrl_dense: np.ndarray,
    body_ids: np.ndarray,
) -> tuple[np.ndarray, bool]:
    """Reference CPU MuJoCo rollout with Python `mjcb_passive` callback."""
    d = mj.MjData(m)
    view = mj.MjData(m)
    use_cb = fx is not None and not fx.is_empty
    if use_cb:
        fx.reset_state()
        mj.set_mjcb_passive(fx)
    try:
        nstep = int(ctrl_dense.shape[0])
        sample_set = {int(t): idx for idx, t in enumerate(ticks)}
        out = np.empty((len(ticks), len(body_ids), 3), dtype=np.float64)
        for s in range(1, nstep + 1):
            d.ctrl[:] = ctrl_dense[s - 1]
            mj.mj_step(m, d)
            if not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all():
                return np.full_like(out, np.nan), False
            if s in sample_set:
                view.qpos[:] = d.qpos
                view.mocap_pos[:] = d.mocap_pos
                view.mocap_quat[:] = d.mocap_quat
                mj.mj_fwdPosition(m, view)
                p = view.xipos[body_ids]
                if not np.isfinite(p).all():
                    return np.full_like(out, np.nan), False
                out[sample_set[s]] = p
        return out, True
    finally:
        if use_cb:
            mj.set_mjcb_passive(None)


def _bench_warp_subprocess(xml_paths: dict[str, str], batch_sizes: tuple[int, ...] = (64, 256, 1024), nstep: int = 150) -> dict:
    """Benchmark `mujoco_warp` on RTX 3050 in isolated `.venv-warp`, including H2D ctrl & D2H xpos transfer."""
    if not WARP_PY.exists():
        return {"available": False, "reason": f"Missing {WARP_PY}"}

    code = r"""
import json, sys
from time import perf_counter
import numpy as np
import mujoco as mj
import warp as wp
import mujoco_warp as mjw

wp.init()
cfg = json.loads(sys.argv[1])
results = {"available": True, "device": str(wp.get_device()), "warp_version": wp.__version__, "machines": {}}
for name, xml_path in cfg["xml_paths"].items():
    m = mj.MjModel.from_xml_path(xml_path)
    d = mj.MjData(m)
    mj.mj_forward(m, d)
    m_res = {}
    for B in cfg["batch_sizes"]:
        nstep = cfg["nstep"]
        rng = np.random.default_rng(12345)
        lo, hi = m.actuator_ctrlrange.T
        ctrl_np = rng.uniform(lo, hi, size=(nstep, B, m.nu)).astype(np.float32)
        try:
            wm = mjw.put_model(m)
            wd = mjw.put_data(m, d, nworld=B)
            # Warmup compile (excluded from steady-state, reported separately)
            t_comp0 = perf_counter()
            for s in range(3):
                wp.copy(wd.ctrl, wp.array(ctrl_np[s], dtype=wp.float32, device="cuda"))
                mjw.step(wm, wd)
            wp.synchronize()
            compile_s = perf_counter() - t_comp0

            # Timed run WITH host->device ctrl upload and final device->host xpos readback
            wd = mjw.put_data(m, d, nworld=B)
            wp.synchronize()
            t0 = perf_counter()
            out_frames = []
            sample_every = max(1, nstep // 18)
            for s in range(nstep):
                wp.copy(wd.ctrl, wp.array(ctrl_np[s], dtype=wp.float32, device="cuda"))
                mjw.step(wm, wd)
                if (s + 1) % sample_every == 0:
                    out_frames.append(wd.xipos.numpy())
            wp.synchronize()
            dt = perf_counter() - t0
            steps_per_s = (B * nstep) / dt

            # Also time GPU-resident ctrl (single H2D before loop, single D2H at end)
            ctrl_gpu = wp.array(ctrl_np, dtype=wp.float32, device="cuda")
            wd = mjw.put_data(m, d, nworld=B)
            wp.synchronize()
            t1 = perf_counter()
            for s in range(nstep):
                wp.copy(wd.ctrl, ctrl_gpu[s])
                mjw.step(wm, wd)
            final_pos = wd.xipos.numpy()
            wp.synchronize()
            dt_res = perf_counter() - t1
            m_res[str(B)] = {
                "ok": True,
                "compile_warmup_s": round(compile_s, 3),
                "wall_s_with_transfers": round(dt, 4),
                "steps_per_s_with_transfers": round(steps_per_s, 1),
                "wall_s_gpu_resident": round(dt_res, 4),
                "steps_per_s_gpu_resident": round((B * nstep) / dt_res, 1),
                "finite": bool(np.isfinite(final_pos).all()),
            }
        except Exception as exc:
            m_res[str(B)] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    results["machines"][name] = m_res
print("JSON_RESULT:" + json.dumps(results))
"""
    payload = json.dumps({"xml_paths": xml_paths, "batch_sizes": list(batch_sizes), "nstep": nstep})
    proc = subprocess.run([str(WARP_PY), "-c", code, payload], capture_output=True, text=True, timeout=240)
    for line in proc.stdout.splitlines():
        if line.startswith("JSON_RESULT:"):
            return json.loads(line[len("JSON_RESULT:"):])
    return {
        "available": False,
        "returncode": proc.returncode,
        "stdout_tail": proc.stdout[-600:],
        "stderr_tail": proc.stderr[-600:],
    }


def run_speed_comparison() -> dict:
    load_passive_dll()
    # Save one procedural XML to a temp file so Warp can also load it
    _, proc_meta = generate_machine(10101, family="serial_arm")
    tmp_xml = WORKTREE_ROOT / "sandbox" / "mujoco_native" / "hidden" / "_build" / "bench_proc_arm.xml"
    tmp_xml.parent.mkdir(parents=True, exist_ok=True)
    tmp_xml.write_text(proc_meta["xml"], encoding="utf-8")

    machines = {
        "inverted_pendulum": str(path("inverted_pendulum")),
        "half_cheetah": str(path("half_cheetah")),
        "hopper": str(path("hopper")),
        "humanoid": str(path("humanoid")),
        "proc_serial_arm": str(tmp_xml),
    }

    speed_rows = {}
    B_cpu = 64
    nstep_bench = 150
    rng = np.random.default_rng(20261222)

    for name, xml_p in machines.items():
        m = mj.MjModel.from_xml_path(xml_p)
        ids = moving_bodies(m)
        ticks = np.linspace(1, nstep_bench, 18, dtype=np.int64)
        lo, hi = m.actuator_ctrlrange.T
        ctrl_batch = rng.uniform(lo, hi, size=(B_cpu, nstep_bench, m.nu)) * 0.4
        fx = sample_effect_set(m, np.random.default_rng(77 + len(name)), n_terms=2)

        # 1. Python mj_step + Python callback (run 16 clips to keep benchmark snappy)
        B_py = 16
        t0 = perf_counter()
        for bi in range(B_py):
            _rollout_py_ref(m, fx, ticks, ctrl_batch[bi], ids)
        dt_py = perf_counter() - t0
        py_sps = (B_py * nstep_bench) / dt_py

        # 2. Native mujoco.rollout (no hidden effect) across nthread=1, 6, 12
        native_res = {}
        c_res = {}
        for nt in (1, 6, 12):
            with mj_rollout.Rollout(nthread=nt) as pool:
                # Warmup 1 call
                rollout_tracks_c(m, None, ticks, ctrl_batch[:4], ids, nthread=nt, rollout_pool=pool)
                t0 = perf_counter()
                _, v_nat = rollout_tracks_c(m, None, ticks, ctrl_batch, ids, nthread=nt, rollout_pool=pool)
                dt_nat = perf_counter() - t0
                native_res[str(nt)] = {
                    "wall_s": round(dt_nat, 4),
                    "steps_per_s": round((B_cpu * nstep_bench) / dt_nat, 1),
                    "valid": int(v_nat.sum()),
                }

                # 3. Compiled C passive_cb.dll + mujoco.rollout (2 active compositional terms)
                rollout_tracks_c(m, fx, ticks, ctrl_batch[:4], ids, nthread=nt, rollout_pool=pool)
                t0 = perf_counter()
                _, v_c = rollout_tracks_c(m, fx, ticks, ctrl_batch, ids, nthread=nt, rollout_pool=pool)
                dt_c = perf_counter() - t0
                c_res[str(nt)] = {
                    "wall_s": round(dt_c, 4),
                    "steps_per_s": round((B_cpu * nstep_bench) / dt_c, 1),
                    "valid": int(v_c.sum()),
                }

        speed_rows[name] = {
            "nq": int(m.nq),
            "nv": int(m.nv),
            "nu": int(m.nu),
            "dt": float(m.opt.timestep),
            "py_cb_steps_per_s": round(py_sps, 1),
            "native_rollout": native_res,
            "c_passive_rollout": c_res,
            "speedup_c12_vs_py": round(c_res["12"]["steps_per_s"] / py_sps, 2),
        }
        print(
            f"[SPEED] {name:18s} | py_cb={py_sps:8.1f}/s | nat12={native_res['12']['steps_per_s']:9.1f}/s | "
            f"c_cb12={c_res['12']['steps_per_s']:9.1f}/s ({speed_rows[name]['speedup_c12_vs_py']:4.1f}x)",
            flush=True,
        )

    print("[WARP] Running mujoco_warp RTX 3050 benchmark via .venv-warp...", flush=True)
    warp_res = _bench_warp_subprocess(machines, batch_sizes=(64, 256, 1024), nstep=nstep_bench)
    return {"cpu_backends": speed_rows, "mujoco_warp_gpu": warp_res}


def run_1000_clip_parity() -> dict:
    """Verify compiled C `passive_cb.dll + mujoco.rollout` vs Python CPU MuJoCo on 1,000 clips."""
    std_names = ["inverted_pendulum", "reacher", "swimmer", "half_cheetah", "hopper"]
    proc_fams = ["serial_arm", "cart_chain", "branch_arm", "planar_walker", "serial_arm"]

    models_spec: list[tuple[str, mj.MjModel]] = []
    for n in std_names:
        models_spec.append((n, mj.MjModel.from_xml_path(str(path(n)))))
    for idx, fam in enumerate(proc_fams):
        pm, _ = generate_machine(30000 + idx, family=fam)
        models_spec.append((f"proc_{fam}_{idx}", pm))

    rng = np.random.default_rng(20261222)
    clips_per_machine = 100
    total_clips = 0
    both_valid = 0
    py_invalid = 0
    c_invalid = 0
    max_abs_err = 0.0
    rms_list: list[float] = []
    per_machine = {}
    t_py_total = 0.0
    t_c_total = 0.0
    total_steps = 0

    with mj_rollout.Rollout(nthread=12) as pool:
        for m_idx, (name, base_m) in enumerate(models_spec):
            ids = moving_bodies(base_m)
            # Shorten hopper dt steps slightly to 120 for 1000-clip parity wall time while testing 100 clips/machine
            nstep = 80 if base_m.opt.timestep < 0.005 else 90
            ticks = np.linspace(5, nstep, 12, dtype=np.int64)
            lo, hi = base_m.actuator_ctrlrange.T
            ctrl_batch = rng.uniform(lo, hi, size=(clips_per_machine, nstep, base_m.nu)) * 0.45

            # Build 100 distinct model copies + distinct EffectSets (0..3 terms + smooth fields)
            m_list = []
            fx_list = []
            for k in range(clips_per_machine):
                from copy import copy
                mc = copy(base_m)
                m_list.append(mc)
                # Mix: 1/3 empty, rest 1..3 terms or smooth field
                fx = sample_effect_set(mc, rng, allow_smooth=True)
                fx_list.append(fx)

            # Reference Python CPU loop
            t0 = perf_counter()
            py_tracks = []
            py_val = []
            for k in range(clips_per_machine):
                tr, ok = _rollout_py_ref(m_list[k], fx_list[k], ticks, ctrl_batch[k], ids)
                py_tracks.append(tr)
                py_val.append(ok)
            t_py_total += perf_counter() - t0

            # Batched C + mujoco.rollout (12 threads, heterogeneous 100 models x 100 effects!)
            t0 = perf_counter()
            c_tracks, c_val = rollout_tracks_c(m_list, fx_list, ticks, ctrl_batch, ids, nthread=12, rollout_pool=pool)
            t_c_total += perf_counter() - t0

            m_max_err = 0.0
            m_both = 0
            m_py_inv = 0
            m_c_inv = 0
            for k in range(clips_per_machine):
                total_clips += 1
                total_steps += nstep
                if not py_val[k]:
                    py_invalid += 1
                    m_py_inv += 1
                if not bool(c_val[k]):
                    c_invalid += 1
                    m_c_inv += 1
                if py_val[k] and bool(c_val[k]):
                    both_valid += 1
                    m_both += 1
                    diff = np.abs(py_tracks[k] - c_tracks[k])
                    me = float(diff.max())
                    rms = float(np.sqrt(np.mean(diff ** 2)))
                    m_max_err = max(m_max_err, me)
                    max_abs_err = max(max_abs_err, me)
                    rms_list.append(rms)

            per_machine[name] = {
                "clips": clips_per_machine,
                "both_valid": m_both,
                "py_invalid": m_py_inv,
                "c_invalid": m_c_inv,
                "max_abs_err_m": m_max_err,
            }
            print(
                f"[PARITY] {name:22s} | valid={m_both:3d}/100 (py_inv={m_py_inv}, c_inv={m_c_inv}) | "
                f"max_err={m_max_err:.3e} m",
                flush=True,
            )

    return {
        "total_clips": total_clips,
        "total_steps": total_steps,
        "both_valid": both_valid,
        "py_invalid": py_invalid,
        "c_invalid": c_invalid,
        "max_abs_err_m": max_abs_err,
        "mean_rms_m": float(np.mean(rms_list)) if rms_list else float("nan"),
        "py_wall_s": round(t_py_total, 3),
        "c_wall_s": round(t_c_total, 3),
        "py_steps_per_s": round(total_steps / t_py_total, 1),
        "c_steps_per_s": round(total_steps / t_c_total, 1),
        "parity_speedup": round(t_py_total / t_c_total, 2),
        "per_machine": per_machine,
    }


if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    speed = run_speed_comparison()
    parity = run_1000_clip_parity()
    out = {"speed": speed, "parity_1000_clips": parity}
    dst = OUT_DIR / "sim_speed_and_parity.json"
    dst.write_text(json.dumps(out, indent=2) + "\n")
    print("\nSaved:", dst)
    print("PARITY SUMMARY:", json.dumps({k: v for k, v in parity.items() if k != "per_machine"}, indent=2))
