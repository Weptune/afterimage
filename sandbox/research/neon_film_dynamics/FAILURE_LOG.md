# Failure & Diagnostic Log — Neon Film Dynamics Pilot

1. **MuJoCo Timestep Sensitivity (`check_parity.py`):**
   - Attempted testing faster step sizes (`dt = 1/19200`, `1/9600`, `1/4800`) vs reference `1/38400`. Even `1/19200` produced `37.1 mm` median peak drift (`410.7 mm` max) due to stiff contact (`k = 8e6`). Rejected all coarser timesteps and kept exact `dt = 1/38400`.
2. **Initial Track-Noise Calibration (`smoke` run 1):**
   - First smoke draft used `sigma_px ∈ [0.25, 0.65]` + `2.0 px` random outlier spikes, causing `6/16` Demo 1 fits (including `3/3` at `120 fps`) to be rejected by `course-read.js` (`stretches` assumes `noise = 0.3 px`).
   - Audited `NEON/evidence/corrected.log` (real `readFilm()` tracker radial median `0.22–0.26 px`), recalibrated `simulate_track()` to `sigma_px ∈ [0.12, 0.26]`, restoring `fit_ok` to `15/16` (`93.8%`), matching the real H.264 check (`11/12 = 91.7%`) and published `1fac6e2` (`55/60 = 91.7%`).
3. **Key Naming & Device Restore Bugs (Fixed):**
   - `js_adapter.mjs` emitted `{dx_m, dy_m, dtheta}` instead of `{move_dx_m, move_dy_m, move_dtheta}` on first smoke run; fixed cleanly before dataset build.
   - `benchmark_latency()` in `train_and_eval.py` left seed-0 model on CPU before `infer_neural()` ran on CUDA; fixed device restoration and added `--eval-only` to evaluate the saved checkpoints directly.
4. **Coarse 1-Plank Layout Fingerprints (`test_contract.py`):**
   - Zero seed overlaps across all 460 courses (`50000..50239`, `60000..60079`, `65000..65059`, `70000..70079`). Coarse 5-cm rounded endpoint bins collided on 24 1-plank courses (since all 1-plank courses start at `(0, 0)` and span only a small 2D box, though materials, floor height, ball size, and camera pose remain independent).
5. **Second-Film Fusion Failures & Regressions (`learnSecond`):**
   - Safe residual-checked `learnSecond` failed on `26/240` (`train`), `9/80` (`dev_id`), `3/60` (`cal`), `18/80` (`dev_ood`), and `2/12` (H.264 video check); in all failed cases our adapter preserved the Demo 1 forecast.
   - Even when `learnSecond` succeeded, hindsight oracle (`79.4%` `dev_id` at `1.24f`) beat `always_two_halfway` (`76.5%`), proving that fusing a second film occasionally worsens an already-accurate 1-film prediction (~3 pp net drag across courses that did not need a second film).
6. **Model Failure Modes (`dev_id`, `dev_ood`, H.264):**
   - `DirectNeural` (`0.0%` all30): Cannot resolve crisp plank-edge / bounce physics without the analytical rollout (`pk_med 196 mm` ID, `423 mm` OOD, `138 mm` H.264).
   - `AnalyticalResidualLinear` (`64.0%` ID, `51.2%` OOD): Linear corrections over-extrapolate noisy contact residuals and degrade already-accurate trajectories (`pre_contact_med` doubled from `3.1 mm` to `6.1 mm`).
   - `PhysicsResidualNeural` (`69.6%` ID, `58.5%` OOD): Cannot predict unseen restitution `e` on untouched surfaces (`31.8%` ID, `35.9%` OOD) or discontinuous edge bifurcations (e.g., `seed 60072`, `183.8 mm` peak error); converges to near-zero residual (`ablate_shuffled_demo` identical).
