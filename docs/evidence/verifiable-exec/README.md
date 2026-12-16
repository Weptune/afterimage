# Afterimage-VE: Verifiable Execution Under Interruption

[Standalone Paper (PDF)](../../../paper_ve/main.pdf) · [Interactive Side-by-Side Web Replay](../../../website/verifiable_exec.html) · [Prospective Plan](../../VERIFIABLE_EXECUTION_PLAN.md)

Development benchmark, 16 December 2026. Standalone tabletop assembly module (`verifiable_exec/`) preserving all historical Afterimage evidence, locked cohorts (`A–D`), reserved split namespaces, and the 89-page historical archive (`paper/main.pdf`) completely untouched.

## Core Thesis

> Standard world models only predict whether an action finishes the job. They never ask whether the action destroys the evidence you will need if something silently goes wrong.

## What Was Built & Verified

- **Zero-leakage procedural splits:** `160` training kits (`10000–10159`), `40` validation kits (`20000–20039`), and `60` completely unseen held-out test kits (`30000–30059`) spanning 3 kit archetypes (`flat_opaque`, `stacked_notched`, `stacked_opaque`).
- **Exact byte-identical occlusion:** Closed opaque covers (and closed notched covers with `seat_fast`) guarantee exact `0`-pixel difference between `SEATED` and `JAMMED` internal states, while `seat_witness` projects a high-contrast alignment tab through notched covers.
- **3-seed Visual World Model (`BenchVisionNet`, 228K params, uncropped `96×96×3` noisy RGB):** Trained strictly on the 160 training kits (16,000 frames; 0 supplied socket risk scalars or occlusion tables), frozen & calibrated strictly on the 40 validation kits (`100.0%` cover occlusion, notch, and stacking accuracy; learned empirical jam risks `33.4%` brass vs. `4.9%` steel; `98.2%` notch TPR under noisy RGB). All 3 checkpoints archived under `models/` with live SHA-256 verification.
- **Single frozen held-out test evaluation (`benchmark_test.json`, 60 unseen kits × 5 trials × 3 seeds = 900 RGB episodes/condition):**
  - **No interruption (`p_int = 0.0`):** `VAWM` ties `Nominal / Recover-Only` cleanly (`+7.87`, `0.00` teardowns).
  - **Crash + command log (`p_int = 1.0`, noisy RGB):** `VAWM` scores **`+6.74`** (`0.06` teardowns, `4.2%` defect), beating `Recover-Only-WM` (`+5.47`, `0.49` td; **`+1.27 [+0.66, +1.84]`**), `Covers-Last` (`+5.54`), `Nominal-Blind` (`+4.13`, `20.2%` real defects), `Always-Verify` (`+1.94`), and even the exact symbolic post-hoc recovery ceiling `Oracle Recover-Only` (`+5.09`; **`+1.64 [+0.97, +2.35]`**), matching exact symbolic `Oracle VAWM` (`+6.77`).
  - **Zero-log pure-visual shift handoff (`p_int = 1.0`):** `VAWM` scores **`+6.73`** (`0.04` td) vs. `Recover-Only-WM` (`+5.49`, `0.43` td; **`+1.24 [+0.66, +1.86]`**), matching `Oracle VAWM` (`+6.72`).
  - **Emergent strategy (Selective Occlusion Deferral):** On flat kits, `VAWM` closes Cover 0 early `19%` of the time (steel bays only, vs. `83%` nominal and `0%` covers-last) and reorders non-occluding stations first on stacked kits so mid-task power cuts strike before irreversible burial.
  - **Honest boundaries (uncalibrated baseline):** Under unseen severe darkening (`dim_ood`, `-34` RGB + 1-px jitter), uncalibrated `VAWM` beats `Recover-Only` (`+2.54` vs. `+1.23`, `+1.31 [+0.66, +2.01]`) yet loses to `Covers-Last` (`+4.26`); under literal stale-camera wake-up, safe escalation holds defects to `2.2%` (`-1.19` vs. `+0.10`).

## Upgrades 1 & 2 (`upgrades_val.json` → Frozen `upgrades_test.json`)

Both upgrades were designed and frozen strictly on the 40 validation kits before a single paired evaluation on all 60 unseen test kits (`× 5 trials × 3 seeds = 900` episodes/condition):

1. **Upgrade 1 — Zero-Label Test-Time Photometric Self-Calibration (`VAWM-SelfCal`, zero retraining):** Aligns per-channel frame mean/std to unlabelled training-kit reference statistics + 5-shift `(0, ±1 px)` TTA.
   - **In-distribution (`noisy_dim`):** zero degradation (`p=0.0: +8.16 -> +8.16`, `p=0.5: +6.85 -> +6.85`, `p=1.0: +6.27 -> +6.22`, `zerolog: +6.42 -> +6.45`).
   - **Unseen darkening (`dim_ood`, `-34` + `1 px`):** **`+3.81 -> +5.71`** (**`+1.90 [+1.28, +2.56]`**), overtaking `Covers-Last` (`+5.50`) and beating `Recover-Only` (`+4.26`) by **`+1.45 [+0.93, +1.95]`**.
   - **Unseen overexposure + blur (`bright_blur_ood`, `+40` + `3×3` blur + `1 px`):** **`-3.01 -> +4.27`** (**`+7.28 [+5.96, +8.52]`**), beating `Covers-Last` (`+3.72`) and `Recover-Only` (`+2.88`).
   - **Honest negative control (`local_stain_ood`, `18×22` dark grease smear over Bay 0):** `-1.58 -> -2.44` (`-0.86 [-1.52, -0.23]`), confirming global photometric calibration cannot undo localized spatial occlusion.
2. **Upgrade 2 — End-to-End Continuous Neural Counterfactual World Model (`Neural-VAWM`, 812,784 params, 3 seeds `4101–4103`):** Removes ALL symbolic planning above frozen `BenchVisionNet` (zero `WorldModelSpec`, zero `VisualChannelCal`, zero Bayesian jam filter, zero 6-state DAG, zero oracle imitation; binary interruption-risk flag only).
   - **No crash (`p=0.0`):** **`+8.37`** (`100.0%` clean, `0.0%` defects).
   - **50% crash (log):** `Neural-Nominal +6.86 -> Neural-VAWM +7.30` (**`+0.44 [+0.19, +0.71]`**), beating `Recover-Only` (`+6.39`) and `VAWM-SelfCal` (`+6.85`).
   - **100% crash (log):** `Neural-Nominal +4.65 -> Neural-VAWM +5.93` (**`+1.28 [+0.81, +1.77]`**), cutting teardowns `4.5×` (`0.20 -> 0.04`).
   - **Zero-log handoff (`p=1.0`):** `Neural-Nominal +5.20 -> Neural-VAWM +6.31` (**`+1.11 [+0.80, +1.42]`**), cutting teardowns `4.6×` (`0.23 -> 0.05`) and beating `Recover-Only` (`+5.25`) by **`+1.06 [+0.41, +1.63]`**.
   - **Unseen darkening (`dim_ood`):** `Neural-Nominal +4.88 -> Neural-VAWM +5.83` (**`+0.94 [+0.59, +1.33]`**), highest score of all comparators (`VAWM-SelfCal +5.71`, `Covers-Last +5.50`).
   - **Honest neural stress limits:** Under heavy `3×3` blur (`bright_blur_ood`), `Neural-VAWM` still beats `Neural-Nominal` (`+2.93` vs. `+2.28`, `+0.65 [+0.20, +1.12]`) yet trails `VAWM-SelfCal` (`+4.27`); under localized Bay-0 grease occlusion (`local_stain_ood`), continuous latent tracking fails sharply (`-8.36`).

### Verified Checkpoint SHA-256 Digests (`models/`)

- `bench_vision_s3101.pt`: `7055b708f77e3d42` · `bench_vision_s3102.pt`: `823fb8d04133e326` · `bench_vision_s3103.pt`: `ef1d2e75d1527804`
- `neural_vawm_s4101.pt`: `bea139cf8bcc0e36` · `neural_vawm_s4102.pt`: `60152d81b3c4c468` · `neural_vawm_s4103.pt`: `a30ca02109873038`

## Reproduce Without PyTorch

```powershell
$env:OPENBLAS_NUM_THREADS="1"
.\.venv-cpu\Scripts\python.exe -m scripts.check_verifiable_exec
.\.venv-cpu\Scripts\python.exe -m unittest tests.test_verifiable_exec -v
$env:PYTHONPATH="."; .\.venv-cpu\Scripts\python.exe paper_ve/make_ve_figures.py
```

## Retrain / Re-evaluate Upgrades on CUDA

```powershell
$env:OPENBLAS_NUM_THREADS="1"; $env:OMP_NUM_THREADS="1"; $env:MKL_NUM_THREADS="1"
.\.venv\Scripts\python.exe -m verifiable_exec.neural_vawm --split=val
.\.venv\Scripts\python.exe -m verifiable_exec.neural_vawm --split=test --eval-only
```
