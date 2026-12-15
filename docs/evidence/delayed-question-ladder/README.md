# Delayed-question diagnostics under noisy RGB and unfamiliar controls

[Paper, pages 68–69 and 85](../../../paper/main.pdf) · [Prospective plan](../../DELAYED_QUESTION_LADDER_PLAN.md) · [Preceding study](../adaptive-diagnosis/README.md)

Development experiments, 15 December 2026. Strictly partitions development boards into 6,144 visual-training boards (`joint-training.npz[:6144]`), 2,048 visual-calibration boards (`joint-training.npz[6144:]`), and 2,048 held-out evaluation boards (`physical-audit/boards.npz`, 42 completely disjoint sign patches). `split_audit.json` verifies 0 board overlap across all three splits and 0/42 sign-patch overlap. All historical locked cohorts (`A–D`) and reserved namespaces in `afterimage/splits.py` remain untouched.

## What was tested and what happened

1. **Zero-leakage vision backbone & audits (`scripts/dq_vision.py`, `split_audit.json`, `vision_calibration.json`, `vision_eval.json`, `models/*.pt`):**
   - Trained 3 zero-label PU seeds (`19101–19103`) and 3 supervised seeds (`19201–19203`) of the 46,705-parameter `FullBoardChangeCNN` (800 steps, batch 128) strictly on the 6,144 training boards; all 6 checkpoints archived with SHA-256 hashes under `models/`.
   - Literal stale frames replay the clean pre-action frame plus matched fresh sensor noise (`0.0%` exact pixel eq; $L_1$ noise `15.55 ± 11.75` live unchanged vs. `15.56 ± 11.75` stale).
   - Shortcut audit on the 2,048 calibration boards confirms no "action happened" shortcut (`wait_fp = 0.040` vs. `acted0_fp = 0.038–0.047`).
   - All thresholds (`q96` hard, `[q90, q96, min(q25_pos, 0.90)]` zero-label soft 4-bin, aligned-$L_1$ `q96`) and observation channels frozen strictly on the 2,048 calibration boards (`pooled_id` used on prospectively held-out `combined_ood`).
   - 3-seed held-out test accuracies (2,400 pairs/rung on 42 disjoint sign patches): `clean` `99.3%` PU / `100.0%` sup / `99.3%` aligned-$L_1$; `noise_stale` `99.5%` / `100.0%` / `95.1%` (exact eq `51.0%`); `jitter_illum` `95.8%` / `100.0%` / `95.9%` (eq `50.7%`); `combined_ood` `82.1%` / `86.4%` / `70.1%` (eq `50.1%`).

2. **Four-rung delayed-question ladder (`scripts/dq_ladder.py`, `ladder_results.json`, `matched_visual_traces.npz`):**
   - **Rung 0 (Clean exact reproduction):** Reproduces `m2_delayed_question.json` (`B=2, 3`) to `1.11e-16`; 4-role exact clean bound is `86.3%` adaptive vs. `73.1%` best fixed (`B=2`), `95.8%` vs. `89.1%` (`B=3`).
   - **Rung 1 (Noisy `36×36` RGB, known map, `N=512`):** Frozen calibration-split `PU-soft4` adaptive beats best fixed on `clean` (`85.7% vs 70.8%`, `+14.9 pp`), `noise_stale` (`85.7% vs 74.6%`, `+11.1 pp` `[+2.2, +19.7]`), and `jitter_illum` (`90.3% vs 67.7%`, `+22.6 pp`; beating hard `71.2%` by `+19.1 pp`). On unseen `combined_ood`, frozen `soft4` lifts adaptive over hard (`40.3% vs 11.6%`) yet **loses to fixed** (`40.3% vs 53.4%`, `-13.1 pp` `[-19.2, -6.9]`), whereas a test-labelled oracle channel on seed 0 reaches `61.9% vs 56.0%`, isolating the reversal to calibration shift.
   - **Rung 2 (Clean binary, opaque held-out permutations, `N=512`, equal-price `0.05`):** Eight balanced held-out permutations out of 24 (uniform 24-perm prior). Under `sandbox_cal_c8` (`B=2`), adaptive beats calibration-conditioned fixed (`70.4% vs 61.4%`, `+9.0 pp` `[+1.0, +17.3]`) and independent replay (`50.7%`), while paying `0.40` calibration fee (Q2 raw `0.761`, net `0.261`; `-1.068` at standard `0.24` push fees). Standard `0.03/0.24` pricing leaks `Flash` (lifting `zero_cal` from `30.5%` to `55.7%`). Under `faulty_room_cal_c4`, stale-camera mapping entropy remains `3.178` nats (`log 24 = 3.178`) with `100%` Q2 deferral (`0.0%` wrong) and `99.0%` Q3 accuracy. `wrong_map` (`-67.4%`) and `remap_after_cal` (`-29.8%`) degrade sharply (`17.8–25.0%` wrong repairs).
   - **Rung 3 (Combined noisy `36×36` RGB + opaque held-out buttons, 3 seeds × 256 layouts):** On `noise_stale` (`sandbox_cal_c8`, `B=2`), frozen `PU-soft4` adaptive hits **`78.6%`** (`Q1=0.1035`, `Q2=0.774 / net 0.274`, `Q3=96.6%`, `map_acc=50.7%`) vs. `64.1%` fixed (`+14.5 pp` `[+5.0, +23.5]`), `62.4%` independent replay (`+16.2 pp` `[+8.0, +24.1]`), `70.6%` hand rule, and `25.0%` history-blind. At `B=3`, `PU-soft4` hits **`90.6%`** (`1.0%` wrong, `98.2%` Q3) vs. `78.7%` fixed (`+11.9 pp` `[+5.0, +19.4]`). On `combined_ood` (`B=2`), frozen `soft4` recovers `40.2%` (`1.3%` wrong) vs. frozen `hard` collapse to `4.6%` (`12.4%` wrong).
   - **Rung 4 (Literal frozen-opening-frame audit on 2-bay room):** Distinct Bay A/B tiles (`204/432` px) make turning (`face_B`) leak staleness immediately (`0.5623` nats IG); matched base bays restore `0.000` nats IG (`0/4,096` action-inferred context errors).

## Reproduce without PyTorch

```powershell
$env:OPENBLAS_NUM_THREADS="1"; $env:OMP_NUM_THREADS="1"; $env:MKL_NUM_THREADS="1"
.\.venv-cpu\Scripts\python.exe -m scripts.check_delayed_question_ladder
.\.venv-cpu\Scripts\python.exe -m unittest tests.test_delayed_question_ladder tests.test_adaptive_diagnosis tests.test_unnamed tests.test_physical_audit tests.test_splits
```

To regenerate vision checkpoints, frozen calibration channels, Rungs 0–4, and Figures 40–41 from scratch (uses CUDA `.venv\Scripts\python.exe`):
```powershell
.\.venv\Scripts\python.exe -m scripts.dq_vision
.\.venv\Scripts\python.exe -m scripts.dq_ladder
.\.venv-cpu\Scripts\python.exe -m scripts.check_delayed_question_ladder
.\.venv-cpu\Scripts\python.exe paper/make_delayed_question_ladder.py
```
