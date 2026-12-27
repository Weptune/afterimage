# Neon Film Dynamics — Controlled ML Pilot Report

**Date:** 26 December 2026
**Branch / Source:** `research/neon-film-dynamics` branched from reviewed baseline `03ffdfafa532b2c9b140cc6a9fb1c49b37611975` (`next/unsure`) in isolated workspace `<research checkout>`. Zero edits to shipping solver (`sandbox/src/`) or benchmark generator (`sandbox/benchmark/`).
**Hardware:** NVIDIA GeForce RTX 3050 Laptop GPU (4.29 GB VRAM), PyTorch `2.6.0+cu124`, MuJoCo `3.17.0`, Node `v24.5.0`, ffmpeg/ffprobe.

---

## Executive Verdict

1. **Primary Question (Dynamics — Q1): HONEST NEGATIVE RESULT. Keep the frozen analytical solver in charge.**
   - Across 460 disjoint exact-MuJoCo courses (2,760 queries) and 3 training seeds on RTX 3050 CUDA, our 1.23M-parameter physics-conditioned residual model (`PhysicsResidualNeural`) **did not beat** the frozen JS analytical solver on all-request full-path 30 mm success:
     * `dev_id` (80 courses, 480 queries): **69.6%** vs **69.8%** (`-0.21 pp`, 95% clustered CI `[-1.04, +0.62]`)
     * `dev_ood` (80 OOD courses: 4 planks / steep / extreme materials): **58.5%** vs **58.3%** (`+0.21 pp`, 95% CI `[-1.04, +1.46]`)
     * Paired real H.264 + `readFilm()` tracker check (12 courses, 72 queries): **75.0%** vs **75.0%** (`pk_med 6.6 mm` vs `7.2 mm`).
   - Removing the physics prior (`DirectNeural`, matched 1.23M params) collapsed to **0.0%** (`pk_med 196 / 423 mm`), confirming the analytical physics engine carries almost all predictive structure.
   - Linear residual correction (`AnalyticalResidualLinear`) **degraded** accuracy (`64.0%` `dev_id`, `51.2%` `dev_ood`) because post-contact trajectory errors are nonlinear and bimodal.
   - Shuffling Demo 1 observation context (`ablate_shuffled_demo`) left `PhysicsResidualNeural` unchanged (`69.6%` / `58.5%`), proving the tiny ~0.5 mm median improvement was not reading Demo 1 residuals.
   - **Root cause (confirmed empirically):** When the counterfactual stays on surfaces touched in Demo 1, the analytical solver already succeeds **85.7%** (`dev_id`) and **94.1%** (H.264 video check), with pre-contact median peak error **3.1 mm**. The dominant failure mode is **irreducible 1-film physical ambiguity**: landing on an untouched surface (`33.3%` pass on `dev_id`, `n=126`) or crossing a discontinuous plank-tip / bounce-vs-roll threshold (`p90 = 145.7 mm`). No 1-film deterministic predictor can infer an unseen plank's random restitution `e ∈ [0.15, 0.65]`.

2. **Secondary Question (Risk Calibration & Selective Second Film — Q2): CLEAR, PRACTICAL WIN — AND THE LIGHTWEIGHT NON-NEURAL MODEL MATCHES/BEATS THE NEURAL NET.**
   - Adding a fixed halfway (50%) second film (`always_two_halfway`, strictly excluded from evaluation queries) boosts all-request 30 mm accuracy from **69.8% → 76.5%** (`+6.7 pp`) on `dev_id` and **58.3% → 64.2%** (`+5.8 pp`) on `dev_ood`.
   - Crucially, **selecting which ~25–35% of courses need a second film matches or exceeds `always_two_halfway` while saving 65–74% of second films** — easily clearing our pre-registered target (*within 2 pp of always-two while saving ≥ 25% of second films*), and beating both budget-matched random selection and heuristic `sureFor`:
     * **`dev_id`:** `learned_risk_acq` hits **76.7%** at **1.27 films/course (72.5% saved)** (`+6.88 pp [+2.71, +11.46]` vs 1-film, `+0.21 pp` vs 2-film); `nonneural_value_acq` hits **76.5%** at **1.26 films/course (73.8% saved)** (`+6.67 pp [+2.71, +11.25]` vs 1-film, `0.00 pp` vs 2-film); vs `heuristic_surefor` **73.8%** (`1.24f`) and `random_matched` **71.4%** (`1.25f`).
     * **`dev_ood`:** `nonneural_value_acq` hits **64.4%** at **1.31 films/course (68.8% saved)** (`+6.04 pp [+2.29, +10.42]` vs 1-film, `+0.21 pp` vs 2-film) and `learned_risk_acq` hits **64.0%** at **1.35 films/course (65.0% saved)** (`+5.62 pp [+2.29, +9.58]` vs 1-film), vs `heuristic_surefor` **62.3%** (`1.46f`) and `random_matched` **59.9%** (`1.25f`).
   - **Recommendation:** Ship the **22-feature non-neural expected-gain model** (`AnalyticalResidualLinear.value_reg`, `<2 KB`, `<0.05 ms` CPU, zero GPU dependency, top drivers: `nom_hit_untouched`, `sure_frac`, `interv_mag`, `fit_off_m`, `max_ens_spread`) rather than a 4.97 MB neural network, alongside safe `learnSecond` residual-checked fusion.

---

## 1. Provenance, Parity, and Contract Verification

### Source & Dataset Fingerprints (SHA-256 prefixes)
- `sandbox/benchmark/course/setup.py`: `c0e62c5fb3b96aa8`
- `sandbox/src/film-course.js`: `568bcdae10848202`
- `sandbox/src/course-run.js`: `70065da153baa308`
- `sandbox/src/course-more.js`: `91d2408a07b32d7b`
- `sandbox/src/fit.js`: `6713f780d2890637`
- `sandbox/mcp/film.mjs`: `5bc6a7ec9d48480e`

### MuJoCo Timestep Parity Check (`check_parity.py`, 12 courses)
- Coarsening `dt` from `1/38400` to `1/19200` caused **37.07 mm median peak drift** (`410.67 mm` max) because `setup.py` uses stiff spring-damper contact (`k = 8e6`). All 460 courses were therefore simulated at exact **`dt = 1/38400`**.

### Disjoint Splits (Strictly Separated `inputs.npz` / `targets.npz`, Zero Reserved Overlap)
| Split | Seeds | Regime | Courses (Queries) | Fit OK | Safe 2nd Fit OK | `inputs.npz` (MB / SHA-256) | `targets.npz` (MB / SHA-256) |
|---|---|---|---:|---:|---:|---|---|
| `train` | `50000..50239` | ID (200 fit + 40 int-val) | 240 (1,440) | 236 (98.3%) | 210 (87.5%) | 13.62 MB / `9ad8fa096a9bdb57` | 6.84 MB / `f9f7492869105a55` |
| `dev_id` | `60000..60079` | ID (untouched eval) | 80 (480) | 78 (97.5%) | 71 (88.8%) | 4.42 MB / `e2fe892a43539283` | 2.23 MB / `bd532cf96b7b1bdc` |
| `cal` | `65000..65059` | ID (Platt & threshold cal) | 60 (360) | 59 (98.3%) | 57 (95.0%) | 3.36 MB / `dff6421b701a734c` | 1.70 MB / `aca63023ea3d92e7` |
| `dev_ood` | `70000..70079` | OOD (4p / steep / ext. mat.) | 80 (480) | 77 (96.3%) | 62 (77.5%) | 4.35 MB / `e5c5ac624a675d65` | 2.15 MB / `b6c26c0000ed8735` |

All contract tests (`test_contract.py`) passed:
- Zero-leakage invariance under mutated hidden labels/IDs (`max_abs_diff == 0.0`)
- Surface permutation invariance (`< 1e-4`), strict padding invariance (`0.0`), `t=0` zero-anchor (`0.0`), exact analytical identity at zero-init (`0.0`)
- 8-example CUDA overfit & gradient flow for both `physics_residual` and `direct`
- Zero seed overlap across all 460 courses and zero collision with reserved ranges (`<1000`, `2001–2060`, `2101–2160`, `9001–9060`). Every course evaluates 6 queries (`35%`, `65%`, `80%` starts + 3 moved planks), strictly excluding the `50%` halfway demonstration.

---

## 2. Main Comparison Results

### A. Primary Question — Full-Path 30 mm Success & Trajectory Accuracy

| Split | Method | All-Req ≤30mm | Start / Moved | Cond ≤30mm | Touched / Untouched | Peak Med / p90 / p95 (mm) | Mean Med (mm) | Paired Δ vs Analytical (95% Clustered CI) | Risk AUROC / Brier / ECE |
|---|---|---:|---|---:|---|---|---:|---|---|
| **`dev_id`** | `analytical_frozen` | **69.8%** | 68.8 / 70.8% | 71.6% | 85.7 / 33.3% | 12.2 / 145.7 / 232.0 | 2.95 | — | 0.907 / 0.114 / 0.073 |
| **`dev_id`** | `analytical_residual_linear` | 64.0% | 63.7 / 64.2% | 65.6% | 79.8 / 27.0% | 19.3 / 142.0 / 226.8 | 6.01 | −5.83 pp | 0.895 / 0.122 / 0.060 |
| **`dev_id`** | `direct` (3-seed ens) | 0.0% | 0.0 / 0.0% | 0.0% | 0.0 / 0.0% | 195.9 / 502.5 / — | — | −69.79 pp | N/A (all fail) |
| **`dev_id`** | `physics_residual` (3-seed ens) | **69.6%** | 69.2 / 70.0% | 71.4% | 86.0 / 31.8% | **11.7** / 144.8 / 230.3 | 3.32 | **−0.21 pp [−1.04, +0.62]** | **0.913 / 0.106 / 0.043** |
| **`dev_id`** | `ablate_shuffled_demo` | 69.6% | 69.2 / 70.0% | 71.4% | — | 11.7 / 144.8 | — | 0.00 pp vs proposed | 0.910 / 0.108 / 0.046 |
| **`dev_ood`** | `analytical_frozen` | **58.3%** | 54.6 / 62.1% | 60.6% | 74.6 / 35.9% | 17.3 / 198.9 / 385.5 | 4.11 | — | **0.870 / 0.140** / 0.076 |
| **`dev_ood`** | `analytical_residual_linear` | 51.2% | 44.2 / 58.3% | 53.3% | 66.4 / 29.9% | 27.8 / 200.0 / 379.8 | 9.58 | −7.08 pp | 0.854 / 0.152 / 0.055 |
| **`dev_ood`** | `direct` (3-seed ens) | 0.0% | 0.0 / 0.0% | 0.0% | 0.0 / 0.0% | 423.3 / 735.1 / — | — | −58.33 pp | N/A |
| **`dev_ood`** | `physics_residual` (3-seed ens) | **58.5%** | 54.6 / 62.5% | 60.8% | 74.9 / 35.9% | **16.8** / 200.1 / 376.6 | 4.59 | **+0.21 pp [−1.04, +1.46]** | 0.842 / 0.158 / **0.050** |
| **`dev_ood`** | `ablate_shuffled_demo` | 58.5% | 54.6 / 62.5% | 60.8% | — | 16.8 / 200.1 | — | 0.00 pp vs proposed | 0.838 / 0.159 / 0.062 |

- **Training-seed variation (`physics_residual`):**
  - `dev_id`: seed 11 `68.54%`, seed 22 `70.00%`, seed 33 `69.58%` (mean `69.38% ± 0.61%`)
  - `dev_ood`: seed 11 `57.71%`, seed 22 `58.33%`, seed 33 `58.75%` (mean `58.26% ± 0.43%`)
- **Fixed-horizon median errors (`analytical_frozen` vs `physics_residual`):**
  - `dev_id`: `0.5s: 1.0 vs 1.6 mm`, `1.0s: 3.3 vs 3.8 mm`, `1.5s: 7.2 vs 8.3 mm`, `2.0s: 14.9 vs 16.8 mm`
  - `dev_ood`: `0.5s: 1.3 vs 1.8 mm`, `1.0s: 4.1 vs 4.7 mm`, `1.5s: 7.2 vs 8.0 mm`, `2.0s: 13.8 vs 12.7 mm`

### B. Paired Real H.264 Video + Shipping `readFilm()` Tracker Check (12 `dev_id` courses `60000..60011`, 72 queries)
- `fit_ok = 11/12` (`91.7%`), `second_fit_ok = 10/12` (`83.3%`), tracking time `247.1 s`, JS fit time `10.2 s`.
- `analytical_frozen`: **75.0%** (`start 83.3%`, `moved 66.7%`, `touched 94.1%`, `untouched 40.0%`, `pk_med 7.2 mm`)
- `physics_residual` (3-seed ens): **75.0%** (`pk_med 6.6 mm`)
- `analytical_residual_linear`: **72.2%** (`pk_med 12.3 mm`)
- `direct` (3-seed ens): **0.0%** (`pk_med 137.9 mm`)
- `always_two_halfway`: **79.2%** (`+4.2 pp` over 1-film)

### C. Secondary Question — Selective Second-Film Acquisition (Session-Level, Charged Once per Base Course)

Thresholds calibrated strictly on `cal` (`60` courses) at the `25%` acquisition target (~1.25–1.35 films/course):

| Split | Policy | All-Req ≤30mm | Avg Films / Course | 2nd Films Saved | Paired Δ vs Always-1 (95% CI) | Paired Δ vs Always-2 (95% CI) |
|---|---|---:|---:|---:|---|---|
| **`dev_id`** | `always_one` | 69.8% | 1.00 | 100.0% | — | −6.67 pp |
| **`dev_id`** | `always_two_halfway` | 76.5% | 2.00 | 0.0% | +6.67 pp | — |
| **`dev_id`** | `random_matched` (100 draws) | 71.4% | 1.25 | 75.0% | +1.6 pp | −5.1 pp |
| **`dev_id`** | `heuristic_surefor` | 73.8% | 1.24 | 76.2% | +3.96 pp [+0.42, +7.92] | −2.71 pp [−7.08, +1.88] |
| **`dev_id`** | **`nonneural_value_acq` (22 feats)** | **76.5%** | **1.26** | **73.8%** | **+6.67 pp [+2.71, +11.25]** | **+0.00 pp [−3.54, +3.96]** |
| **`dev_id`** | **`learned_risk_acq`** | **76.7%** | **1.27** | **72.5%** | **+6.88 pp [+2.71, +11.46]** | **+0.21 pp [−2.92, +3.96]** |
| **`dev_id`** | `hindsight_oracle` (diag only) | 79.4% | 1.24 | 76.2% | +9.6 pp | +2.9 pp |
| **`dev_ood`** | `always_one` | 58.3% | 1.00 | 100.0% | — | −5.83 pp |
| **`dev_ood`** | `always_two_halfway` | 64.2% | 2.00 | 0.0% | +5.83 pp | — |
| **`dev_ood`** | `random_matched` (100 draws) | 59.9% | 1.25 | 75.0% | +1.6 pp | −4.3 pp |
| **`dev_ood`** | `heuristic_surefor` | 62.3% | 1.46 | 53.8% | +3.96 pp [−0.21, +8.12] | −1.88 pp [−4.79, +0.62] |
| **`dev_ood`** | **`nonneural_value_acq` (22 feats)** | **64.4%** | **1.31** | **68.8%** | **+6.04 pp [+2.29, +10.42]** | **+0.21 pp [−2.51, +3.33]** |
| **`dev_ood`** | `learned_risk_acq` | 64.0% | 1.35 | 65.0% | +5.62 pp [+2.29, +9.58] | −0.21 pp [−3.75, +3.12] |
| **`dev_ood`** | `hindsight_oracle` (diag only) | 67.3% | 1.25 | 75.0% | +9.0 pp | +3.1 pp |

---

## 3. Compute, Latency, and Resource Costs

- **Dataset generation (460 courses, exact `dt=1/38400`):** 405.5 s MuJoCo sim + 159.0 s JS fitting = **9.4 min** total; disk **37.7 MB** (`inputs.npz` + `targets.npz` across all 4 splits).
- **Training (6 models = 2 architectures × 3 seeds × 55 epochs on RTX 3050):** ~**13.2 min** total; peak VRAM **1,097 MB** (25% of 4 GB budget); checkpoint size **4.97 MB** per model.
- **Inference latency (separated from JS setup):**
  - JS analytical fit (once per course): **480.4 ms** median (`second_fit`: **297.7 ms**); single analytical rollout: **4.05 ms**.
  - `PhysicsResidualNeural` forward: **7.31 ms** (batch=1) / **45.18 ms** (batch=128 = `0.35 ms/q`) on **RTX 3050 CUDA**; **52.20 ms** (batch=1) / **500.42 ms** (batch=128 = `3.91 ms/q`) on **CPU**.
  - `AnalyticalResidualLinear` (22-feature expected-gain scorer): **< 0.05 ms** on CPU, **< 2 KB**.

---

## 4. Visuals & Clean Inference Interface

- `outputs/comparison_success_failure.png`: Paired success (`seed 60013`) and failure (`seed 60072`) on identical untouched `dev_id` inputs across all 5 trajectories, error-vs-time with 30 mm threshold, analytical ensemble spread, and calibrated risk / expected-gain outputs.
- `outputs/acquisition_and_calibration.png`: Second-film acquisition frontier and selective accuracy-vs-coverage curves on `dev_id` and `dev_ood`.
- `inference.py`: Clean read-only `NeonFilmPredictor.predict_counterfactual()` wrapper returning explicitly labeled estimates (`is_estimate: True`), verified by `summarize_results.py`.

---

## 5. Reproduction & What Would Change Our Recommendation

Single reproduction command (from `sandbox/research/neon_film_dynamics/`):
```powershell
python run_repro.py
```

**What finding would change our recommendation:**
1. On real phone footage with unmodeled non-rigid physics (plank flex, table tilt, lens distortion, air drag) causing >20–30 mm systematic errors *even on touched surfaces*, a physics-conditioned residual network could provide genuine trajectory gain.
2. Improving joint two-film fusion (`learnSecond`, which failed on `12.5%` of ID and `22.5%` of OOD courses and occasionally degraded good 1-film fits—explaining why hindsight oracle reaches `79.4%` vs `76.5%` always-two) is the highest-leverage engineering investment for the product's next milestone.
