# Afterimage Hidden Mechanisms: Gate A Report (Tasks 0 and 1)

**Outcome:** Gate A passed all criteria on 22 December 2026 in the isolated worktree (`exp/hidden-mechanisms`), leaving the main repository (`exp/afterimage-wm-v1`) untouched and all locked/final holdout files intact.

## 1. What Works

### Task 0: Engine-Agnostic Contract, Three Adapters, and Rung 4 Planner
- **Zero-engine core:** `sandbox/mujoco_native/hidden/contract.py` and `sandbox/mujoco_native/hidden/rung4.py` depend only on Python stdlib and NumPy. Both AST inspection and a clean-interpreter subprocess check fail if any physics engine (`mujoco`, `gymnasium`, `warp`, `dm_control`, `torch`) is imported.
- **One unchanged `Rung4Planner` solved and independently verified a real goal through all three adapters:**
  - **MuJoCo (`inverted_pendulum`, "Set slider to 18 cm"):** solved and verified in 22 trials (`0.018 s`, slider = `0.1842 m`).
  - **Rapier WASM editor scene (`sandbox/examples/bank.afterimage`, ordered `Rail` then `Goal`, avoid `Barrier`):** solved and verified via real 120 Hz `@dimforge/rapier3d-compat` in Node in 23 trials (`0.271 s`).
  - **Non-MuJoCo Gymnasium black box (`MountainCarContinuous-v0`, all capabilities `False`, Rung 4 only):** solved and verified via isolated `.venv-gym` subprocess in 30 trials (`0.172 s`, `max_x = 0.5857`).

### Task 1: Compositional Effect Language, Procedural Machines, Fast Simulator, and Fast Fit
- **Compositional effect language (`hidden/effects.py`):** `where in {joint, body, pair, region}` x `when in {always, pos, speed, time, contact}` x `what in {pull, resist, push, twist, field}`, 0 to 3 terms per world (1/3 clean), plus nameless smooth Fourier force fields (`RandomSmoothField`). Verified bit-exact `0.0` diff when empty, exact analytic/energy conservation, and Newton's third law (`|p_total| < 1e-12`) for pair forces.
- **Sealed out-of-language evaluation effects (`hidden/sealed_effects.py`):** `ContactMemoryLatch`, `DelayedResponseEffect`, and `GhostMovingObjectEffect` are isolated behind `SEALED_EVAL_ONLY = True` and excluded from training.
- **Procedural articulated machine generator (`hidden/machine_gen.py`):** generates verified MuJoCo XML across four families (`serial_arm`, `cart_chain`, `branch_arm`, `planar_walker`) with disjoint train/dev/test seed ranges.
- **Example with visual clip (`gate_a_overview.png`, Panels A and B):** On `inverted_pendulum`, a gentle first clip (`u = 0.10`, 30 steps) stays below a hidden 0.20 m cart tether, giving an exact `0.000000 m` recording difference between the free and tethered worlds. A stronger goal push (`u = 0.55`, 45 steps) crosses the threshold and ends `24.1 cm` apart (`1.005 m` vs `0.763 m`).

## 2. Measured Numbers

### Simulator Speed Comparison and 1,000-Clip Parity (`sim_speed_and_parity.json`)
End-to-end throughput in steps/sec (including state copies, host-device transfers, and COM extraction; RTX 3050 Laptop 4 GB, Ryzen 5 6600H 6C/12T):

| Machine | Python `mj_step` + callback | `mujoco_warp` RTX 3050 (`B=64`) | `mujoco_warp` RTX 3050 (`B=1024`) | Native `mujoco.rollout` (12T, no fx) | C `passive_cb.dll` + `rollout` (12T, 2 terms) | Speedup (C 12T vs Py) |
|---|---:|---:|---:|---:|---:|---:|
| `inverted_pendulum` | 20,627 | 2,728 | 25,446 | 305,397 | **241,501** | 11.7x |
| `half_cheetah` | 9,909 | 5,306 | 95,079 | 330,277 | **289,385** | 29.2x |
| `hopper` | 4,853 | 1,386 | 30,155 | 202,107 | **176,546** | 36.4x |
| `humanoid` | 4,240 | unsupported (`mjSOL_PGS`) | unsupported (`mjSOL_PGS`) | 84,011 | **73,900** | 17.4x |
| `proc_serial_arm` | 4,325 | 1,363 | 13,093 | 181,990 | **162,035** | 37.5x |

- **Chosen fast simulator backend:** Compiled C `passive_cb.dll` (MSVC 2022 `/O2 /LD` dynamically hooking `mjcb_passive` with a lock-free `mjModel*` table) + multithreaded `mujoco.rollout` (12 threads). It supports heterogeneous model/effect batches, all MuJoCo solvers including `mjSOL_PGS`, zero per-model compile warmup, and beats `mujoco_warp` by 3x to 12x even against `B=1024` on this 4 GB laptop GPU.
- **1,000-clip parity (5 standard + 5 procedural machines x 100 random clips with 0..3 terms and smooth fields):** `1,000/1,000` valid in both engines (`0` unstable), `max_abs_err = 8.19e-15 m`, `mean_rms = 2.64e-18 m`, `17.61x` faster than Python CPU callbacks (`1.127 s` vs `19.852 s`).

### Faster Batched Physical Fit on the Archived 180-Attempt Panel (`fast_fit_archived.json`)
Compared directly against archived `second_demo.fit` (10 machines x 3 shifts x 2 goals x 3 seeds = 180 attempts; `second_demo.py` left untouched):

| Metric | Archived `second_demo.fit` | New batched `hidden.fast_fit` | Gate A Target |
|---|---:|---:|---|
| Solved attempts | 136 / 180 | **140 / 180** (+4) | Within +/-2 of 136 (>= 134) |
| Median fit time | 0.290 s | **0.107 s** (2.71x faster) | Faster |
| Worst-case fit time | 12.649 s (`humanoid payload`) | **2.945 s** (`humanoid payload`, 4.30x faster) | < 3.0 s |

### Development Worlds and Threshold-Crossing Goals (`dev_panel_gate_a.json`)
48 dev worlds (24 standard MuJoCo + 24 procedural across all 4 families; 16 clean = 1/3, 32 with 1..2 hidden compositional terms = 2/3; layered mass/gravity/friction shifts; free thresholds; 2 public non-leaking goals x 2 planner seeds = 192 attempts):

| Cohort | Worlds (Attempts) | Ignore (Base Model) | Ignore (Exact Mass/Grav/Fric) | Informed (+ Mechanism) | Pure Mechanism Gain |
|---|---:|---:|---:|---:|---:|
| **All mechanism worlds** | **32 (128)** | 41.41% (53/128) | 48.44% (62/128) | **73.44% (94/128)** | **+25.00 pp** (Gate: >= +15 pp) |
| Standard mechanism worlds | 18 (72) | 43.06% (31/72) | 54.17% (39/72) | 72.22% (52/72) | +18.06 pp |
| Procedural mechanism worlds | 14 (56) | 39.29% (22/56) | 41.07% (23/56) | 75.00% (42/56) | +33.93 pp |
| Dormant in first clip | 7 (28) | 42.86% (12/28) | 57.14% (16/28) | 71.43% (20/28) | +14.29 pp |
| Active in first clip | 25 (100) | 41.00% (41/100) | 46.00% (46/100) | 74.00% (74/100) | +28.00 pp |
| Clean worlds (no mechanism) | 16 (64) | 45.31% (29/64) | 79.69% (51/64) | 79.69% (51/64) | 0.00 pp |

## 3. What Failed or Required Fixes
1. **`mujoco_warp` on RTX 3050 failed on `humanoid` (`NotImplementedError: mjSOL_PGS is unsupported`)** and suffered `5.6 s` to `30.0 s` per-model JIT compile warmup plus low throughput at planning batch sizes (`B=64`: 1.4k to 5.3k steps/s). We therefore selected compiled C `passive_cb.dll + mujoco.rollout (12T)` as the production backend.
2. **Initial random effect draws caused 24/1,000 numerical blow-ups** when stiff terms landed on lightweight links (`reacher`). Adding local body-mass/inertia stability caps in `sample_effect_set` brought stability to `1,000/1,000` valid clips while preserving `+25.0 pp` mechanism impact.
3. **Initial `fast_fit` bug on `hopper` and `walker2d_v5`:** calling `mj_getState` after `mj_setConst` read `qpos = 0` instead of `qpos0` (`z = 1.25 m`), and non-contiguous slice views broke `skip_checks=True`. Fixing both and switching COM readout to `mj_kinematics` (bit-exact `0.0` diff) achieved `140/180` and `2.945 s` worst case. Note that `humanoid payload` (`2.945 s`) sits close to the `3.0 s` ceiling on this laptop.
4. **Dormant-in-clip-1 share:** with free thresholds drawn across the first-clip span, `7/32` (22%) of mechanism worlds remained completely dormant during clip 1 (`25/32` fired at least once). For Task 2 and Task 3 training/dev splits, we will monitor both active-in-clip-1 and dormant-in-clip-1 strata separately.

## 4. Exact Commands to Reproduce Gate A

```powershell
$env:OMP_NUM_THREADS="1"
Set-Location .\sandbox\mujoco_native
$py = "..\..\.venv\Scripts\python.exe"

# 1. Verify 4-backend simulator speed (including .venv-warp RTX 3050) and 1,000-clip parity
& $py -m hidden.bench_sim_speed

# 2. Verify batched fast_fit on archived 180-attempt panel
& $py -m hidden.bench_fast_fit

# 3. Verify 48-world dev panel (>= +15 pp mechanism gain)
& $py -m hidden.dev_panel

# 4. Run unified Gate A test suite and regenerate overview figure
& $py -m unittest hidden.test_gate_a -v
& $py -m hidden.make_gate_a_figure
```
