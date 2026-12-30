# Track B v4 — Frozen Training-Approval Protocol (Pre-Training Gate)

> **STATUS: TRAINING PAUSED — ZERO OPTIMIZER STEPS RUN.**
> All measurements below use **untrained, exact zero-output initialized weights** (`is_trained == False`) and report **parity and end-to-end runtime/memory cost only**. No accuracy claims are made for any neural model. Training begins **only after explicit owner approval**.

---

## 1. Compact Architecture Diagram (~5.47M Parameters)

```text
  PUBLIC OBSERVATIONS (up to 4 demos/attempts)       PUBLIC NOMINAL ROLLOUTS (N = 64 or 256)
  [u, p_nom, p_obs, p_obs-p_nom, d(res), mask, g]    [u, p_nom(24x3), v_nom(24x3), ctx4, g]
         [M <= 4, T = 24, D = 33]                             [N, D = 168]
                     │                                             │
                     ▼                                             ▼
    ┌─────────────────────────────────┐           ┌─────────────────────────────────┐
    │      SharedHistoryEncoder       │           │       CachedNominalTrunk        │
    │           (766,592 p)           │           │          (3,241,984 p)          │
    │ • Linear(33->192) + LN + GELU   │           │ • Linear(168->512) + LN + GELU  │
    │ • 2x Pre-LN Transformer (4h)    │           │ • 3x Pre-LN ResBlock (512->1024)│
    │ • Time [mean||max] -> Linear    │           │ • Final LayerNorm(512)          │
    │ • Set-invariant 0.5*mean+0.5*max│           │   (COMPUTED ONCE & CACHED!)     │
    └────────────────┬────────────────┘           └────────────────┬────────────────┘
                     │ e_ctx [1, 256]                              │ H_cache [N, 512]
                     └──────────────────────┬──────────────────────┘
                                            ▼
                           ┌─────────────────────────────────┐
                           │        DenseRevisionHead        │
                           │          (1,465,674 p)          │
                           │ • FiLM(e_ctx) -> (gamma, beta)  │
                           │ • Pre-LN ResBlock (512->1024)   │
                           │ • LN + Linear(512->256) + GELU  │
                           │ • delta_out: ZERO-INIT ->       │
                           │     max_res * tanh(raw) [N,24,3]│
                           │ • unc_out -> sigma_m, p_invalid │
                           └────────────────┬────────────────┘
                                            │
              ┌─────────────────────────────┴─────────────────────────────┐
              ▼                                                           ▼
  revised_path = p_nom + interp(delta_p)                       Goal Re-targeting:
  + Public hazard re-evaluation (forbidden / obstacle)         Re-score cached revised_path
  + Calibrated ranking -> Top-1 & Top-8 -> Native dual-rate    (ZERO neural pass, ZERO sim!)
```

### Parameter Breakdown & Comparators

| Component / Model | Parameters | Notes |
|---|---:|---|
| `SharedHistoryEncoder` | 766,592 | Permutation-invariant over observation order; supports `no_fourth`, `swapped_fourth`, `shuffled_obs` |
| `CachedNominalTrunk` | 3,241,984 | Encodes public nominal rollouts once; reused across Test 4 & goal changes |
| `DenseRevisionHead` | 1,465,674 | FiLM-conditioned; exact zero-output init (`delta_p == 0.0` untrained) |
| **`EvidenceRevisionWorldModel` Total** | **5,474,250** | Single ~5M candidate model (no scaling sweep until gate passes) |
| `SameCapacityFullRecompute` | 5,474,250 | Identical weights, calls `forward_full_recompute()` (no trunk cache) |
| `CheapDenseLateBaseline` | 358,346 | Compact ~0.36M late-conditioned MLP baseline (no temporal attention) |

**Strict Public-Only Input Contract (unit-tested in `track_b_v4/test_model_v4.py`):**
`assert_public_only_dict()` raises `ValueError` if any input dict contains `hidden_mechanism`, `true_world`, `world_id`, `pair_id`, `twin_slot`, `pair_regime`, `hidden_kind`, `goal_new`, `new_goal`, `target_xz`, or `target_xyz`.

---

## 2. End-to-End Untrained Parity & RTX 3050 vs CPU Profiling

Measured via `track_b_v4/profile_v4.py` on **8 existing v3 development worlds (`76001..76036`)**: 4 changed tabletop twins (`rough_patch`, `crosswind_pos`, `crosswind_neg`, `hidden_lane_bumper`) + 4 changed arm twins (`common_motor_limit`, `per_joint_asymmetric_limits`, `high_torque_cross_coupling_compliance`, `load_dependent_latency_drag`).
**288 paired, interleaved trials** (3 repeats with rotated method order × 2 pool sizes `N=64, 256` × 6 methods × 8 worlds) on **NVIDIA GeForce RTX 3050 Laptop GPU** (`torch 2.6.0+cu124`, `cuda 12.4`, `gpu_accessible: true`).

- **Failed requests:** `0 / 288`
- **Untrained nominal parity:** `max_untrained_path_diff_m = 0.000000 m` across all 192 neural trials; `192 / 192` exact Top-1 match with `cached_nominal`.
- **Peak GPU VRAM (`N=256`):** `34.21 MiB` allocated / `52.00 MiB` reserved (`< 1.3%` of 4 GiB RTX 3050 VRAM).
- **Raw artifacts:** `outputs_track_b_v4/e2e_timing_rows.jsonl` (all 288 trials) and `outputs_track_b_v4/e2e_profile_summary.json`.

### Pool `N = 64` (p50 / p95 ms — Includes Obs-4 Nominal Sim, Transfers, `cuda.synchronize()`, Hazard Re-eval, Ranking, & Uncached Dual-Rate Checks)

| Method | Device | Cold Cache p50 | Warm T4→Ranked p50 (p95) | Warm NN+D2H p50 | E2E `k=1` p50 | E2E `k≤8` p50 | New-32 p50 | Goal Retarget p50 | Peak VRAM |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `model_5m_gpu` (cached) | CUDA | 300.03 | **29.39** (60.90) | 4.84 | 48.97 | 151.86 | 157.22 | 0.66 | 50.0 MiB |
| `model_5m_cpu` (cached) | CPU | 300.00 | **33.54** (60.56) | 4.22 | 53.57 | 183.03 | 188.39 | 1.01 | 0.0 MiB |
| `full_recompute_5m_gpu` | CUDA | 318.93 | 37.19 (56.30) | 8.53 | 52.48 | 153.23 | 156.56 | 0.68 | 50.0 MiB |
| `cheap_dense_gpu` (0.36M) | CUDA | 288.37 | 27.66 (59.70) | 1.80 | 49.12 | 148.50 | 153.35 | 0.69 | 50.0 MiB |
| `best_general_v3` | CPU | 301.93 | **446.28** (716.41) | — | 464.24 | 544.18 | 287.14 | 0.66 | 0.0 MiB |
| `refit_4obs_plus_local` | CPU | 319.93 | **680.49** (792.16) | — | 695.40 | 742.04 | 148.55 | 0.69 | 0.0 MiB |

### Pool `N = 256` (p50 / p95 ms — All 8 Worlds + Domain Breakdown)

| Method | Device | Cold Cache p50 | Warm T4→Ranked p50 (p95) | Tabletop Warm p50 | Arm Warm p50 | E2E `k=1` p50 | New-32 p50 | Goal Retarget p50 | Peak VRAM |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `model_5m_gpu` (cached) | CUDA | 1164.24 | **117.88** (191.65) | **161.33** | **31.02** | 135.17 | 155.29 | 2.71 | 52.0 MiB |
| `model_5m_cpu` (cached) | CPU | 1143.96 | **134.52** (247.77) | 189.68 | 32.37 | 151.89 | 172.24 | 3.52 | 0.0 MiB |
| `full_recompute_5m_gpu` | CUDA | 1155.03 | 89.98* (203.15) | 165.68 | 35.38 | 108.52 | 159.18 | 2.66 | 52.0 MiB |
| `cheap_dense_gpu` (0.36M) | CUDA | 1146.14 | 79.43* (195.15) | 157.00 | 22.88 | 95.32 | 146.44 | 2.76 | 52.0 MiB |
| `best_general_v3` | CPU | 1120.12 | **1701.89** (2516.13) | 2439.60 | 839.62 | 1720.35 | 270.68 | 2.66 | 0.0 MiB |
| `refit_4obs_plus_local` | CPU | 1133.90 | **1574.73** (1767.06) | 1660.72 | 1484.83 | 1590.85 | 153.42 | 2.91 | 0.0 MiB |

*\*Note on combined `all_8` median at `N=256`: because `all_8` pools bimodal tabletop (~161 ms) and arm (~31 ms) distributions, the pooled median sits on the split between the 4th arm and 1st tabletop world; within BOTH domains separately (`tabletop_4` and `arm_4`), `model_5m_gpu` is faster than `full_recompute_5m_gpu` (tabletop `161.33` vs `165.68 ms`; arm `31.02` vs `35.38 ms`; pure NN+D2H `6.17` vs `12.85 ms`, a **2.08×** neural speedup from trunk caching).*

### Honest Bottleneck Findings from End-to-End Profiling

1. **Real end-to-end warm speedup vs analytical baselines:** At `N=256`, `model_5m_gpu` achieves **`14.4×`** faster pooled warm Test-4→ranked latency than `best_general_v3` (**`27.1×`** on arm: `31.0 ms` vs `839.6 ms`; **`15.1×`** on tabletop: `161.3 ms` vs `2439.6 ms`), and **`13.4×`** faster than `refit_4obs_plus_local`.
2. **Tabletop hazard-loop bottleneck:** On tabletop `N=256`, `nn+d2h` is only **`6.17 ms`**, whereas Python `_reevaluate_tabletop_hazards_and_contacts` + `rank_with_calibration` takes **`147.57 ms` (91% of warm wall time)**. We intentionally kept the identical Python helper for an apples-to-apples comparison against `best_general_v3`; vectorizing it later will drop tabletop warm revision toward ~20 ms.
3. **CPU-only viability:** At 5.47M parameters and `N=64..256`, CPU-only neural inference (`4.2–6.1 ms`) closely matches RTX 3050 (`4.8–6.2 ms` including transfers), so interactive laptop use works even without a discrete GPU.
4. **New-32 commands cost:** Paying native nominal rollouts + trunk encoding for 32 genuinely new commands takes **`155.3 ms` p50** (dominated by native simulation of the 32 new commands), while **goal-only retargeting takes `0.66 ms` (`N=64`) / `2.71 ms` (`N=256`)** with zero neural forward pass.

---

## 3. Frozen Independent Development Split (`outputs_track_b_v4/v4_frozen_manifest.json`)

- **Frozen at clean harness commit:** `fb0bca55ea0c` (manifest committed at `10b5228`, `source_dirty_at_freeze: false`).
- **Canonical freeze digest:** `371dbfa2a7b9da07...` (`specs_sha256: cae9dcf8fc282d29...`), tracking all 14 source files (harness, scorer, freezer, generators, predictors, Rapier bridge & worker, arm sims) and Python/MuJoCo/NumPy/Node versions. Drift is rejected by `track_b_v4/scorer_v4.py`.
- **Seeds:** `77001..77048` (**48 independent twin pairs = 96 worlds**). Zero overlap with v1 (`71001..72999`), v2 (`74001..75999`), v3 (`76001..76036`, permanently dev), reserved panels (`<1000`, `2001..2060`, `2101..2160`, `9001..9060`), or ungenerated confirmation partition (`>=79000`).
- **Design:**
  - **Tabletop (24 pairs = 48 worlds):** 16 informative pairs crossing 4 in-family + 4 genuinely unseen setups (`TT_UNSEEN_*`) across `rough_patch`, `crosswind_pos`, `crosswind_neg`, and held-out `hidden_lane_bumper`; plus 6 ordinary control pairs + 2 silent-fourth control pairs.
  - **Arm (24 pairs = 48 worlds):** 16 informative pairs crossing 4 in-family + 4 genuinely unseen setups (`ARM_UNSEEN_*`) in a balanced 2×2 matrix across `common_motor_limit`, `per_joint_asymmetric_limits`, `high_torque_cross_coupling_compliance`, and `load_dependent_latency_drag`; plus 6 ordinary control pairs + 2 silent-fourth control pairs.
  - **One pre-declared primary objective (`goal_new`) per independent pair** for inference (extra goals clustered separately); randomized twin slot order; zero geometry-to-mechanism shortcuts; opaque randomized IDs.

---

## 4. Pre-Declared Training Protocol, Comparators & Endpoints

### Training Data & Compute Cap (Pending Approval)
- **Training seeds (strictly disjoint):** `70001..70800` (generated on-the-fly with ONLY in-family training mechanisms and training setups; NEVER touches `76001..76036`, `77001..77048`, reserved ranges, or `>=79000`).
- **Supervision:** Multi-step trajectory residual Huber loss on `delta_p`, Gaussian NLL / Brier calibration loss on `(sigma_m, invalid_prob)`, plus explicit identity-regularization on ordinary pairs and `no_fourth` empty-history batches.
- **Compute cap:** Single bounded run on local RTX 3050 (`<= 2 hours` wall time, 1 seed for initial go/no-go; expand to 3 seeds only if go-gate passes). Zero hyperparameter tuning on `77001..77048`.

### Fixed Rivals & Observation Controls
- **Rivals:** `cached_nominal`, `refit_4obs`, `refit_4obs_plus_local`, `best_general_v3`, `CheapDenseLateBaseline` (~0.36M), `SameCapacityFullRecompute` (~5.47M, uncached). No new mechanism-specific analytical estimator; no scaling sweep.
- **Observation controls:** `no_fourth` (demos 1–3 only), `swapped_fourth` (matched opposite twin from same pair), `shuffled_obs` (random permutation of obs 1–4).

### Pre-Declared Endpoints & Pair-Cluster Inference
1. **Primary Endpoint:** First-choice (`k=1`) dual-rate verified success rate on **unseen mechanisms and unseen setups**, counting **ALL requests** (report `all_worlds`, `feasible_dual_rate >= 1`, and `incompatible_twin_pairs` separately; report `orig64` and `new32` separately).
2. **Secondary Endpoints:**
   - Two-check (`k=2`) dual-rate verified success (plus full `1/2/4/8` check curves)
   - Equal-wall-time dual-rate verified solves (matched against `best_general_v3` and `refit_4obs_plus_local` p50 wall budgets)
   - Changed-twin path RMSE & endpoint RMSE (m)
   - Continuous uncertainty calibration (Brier score & 5-bin ECE against dual-rate pass)
   - Ordinary-world harm on the 12 ordinary control pairs (24 worlds)
3. **Confidence Intervals:** Pair-cluster non-parametric bootstrap (`B = 10,000` resamples over `pair_id`) for all accuracy, RMSE, and harm differences.

---

## 5. Power / Precision Calculation for the 2-Point Ordinary Harm Bound

Before claiming a `<= 2.0 pp` ordinary-world harm bound, we quantify exact statistical precision on the frozen v4 ordinary control subset (`n_pairs = 12` independent pairs, `24` ordinary worlds):

- **Resolution limit:** A single world regression is `1 / 24 = 4.17 pp` — already more than double `2.0 pp`.
- **Zero-error upper 95% confidence bound:** Even if the trained model causes **`0 / 24` regressions**, the exact one-sided 95% Clopper-Pearson upper bound is:
  - Treating worlds as independent (optimistic lower bound): $1 - 0.05^{1/24} = \mathbf{11.73\text{ pp}}$.
  - Accounting for pair clustering (`0 / 12` pairs regressed): $1 - 0.05^{1/12} = \mathbf{22.09\text{ pp}}$.
- **Sample size required to prove `<= 2.0 pp` harm (one-sided 95% CI, 80% power):**
  - Under the Rule-of-Three ($0$ observed regressions): at least **$N \ge 150$ independent ordinary worlds** ($3 / 0.02$).
  - Under paired non-inferiority ($\alpha = 0.05$, $\beta = 0.20$, discordant rate $p_d = 0.02$, margin $\Delta = 0.02$): $N \approx \frac{(1.645 + 0.842)^2 \cdot 0.02}{0.02^2} \approx \mathbf{310}$ independent worlds; with twin-pair clustering ($\text{DEFF} \approx 1.3\text{–}1.6$), roughly **`150–250` ordinary pairs (`300–500` worlds)**.

**Protocol Consequence:** We **do not** claim a statistically proven `<= 2.0 pp` harm bound from 12 dev pairs. On v4 dev we enforce a **strict descriptive sanity gate** (`<= 1` net broken ordinary world out of `24`), and defer any formal `<= 2.0 pp` non-inferiority claim to a dedicated `>= 150`-pair ordinary confirmation run if the model passes the dev gate.

---

## 6. Pre-Declared Go / No-Go Decision Rule & Hard Stop Rule

After the single bounded training run on `70001..70800` and one-shot evaluation on frozen `v4_frozen_manifest.json` (`77001..77048`):

- **GO — Path A (Accuracy Win):** Beats `max(best_general_v3, refit_4obs_plus_local)` on primary unseen-effect + unseen-setup `k=1` dual-rate verified success (all requests) by **`>= +5.0 pp`** (with pair-cluster 95% CI lower bound `> 0` on combined changed twins), breaks **`<= 1 / 24`** ordinary control worlds, AND outperforms `CheapDenseLateBaseline`, `no_fourth`, and `swapped_fourth`.
- **GO — Path B (Pre-Declared Speed-at-Matched-Accuracy Alternative):** Matches `best_general_v3` within **`[-2.0, +∞) pp`** on all-world `k=1` dual-rate verified success (and within `[-2.0, +∞) pp` of `refit_4obs_plus_local` on unseen effects), breaks **`<= 1 / 24`** ordinary control worlds, beats `no_fourth` and `swapped_fourth` on changed twins by **`>= +10.0 pp`** (verifying genuine evidence conditioning), AND achieves **`>= 5×` faster p50 warm Test-4→ranked latency** than `best_general_v3` at `N=256` on the RTX 3050 (untrained end-to-end profile: `14.4×` pooled / `27.1×` arm).
- **HARD STOP (Reject Architecture — Do NOT Scale to 18M):** Stop immediately if:
  1. Neither Path A nor Path B is met after the bounded training budget; OR
  2. `EvidenceRevisionWorldModel` fails to outperform `CheapDenseLateBaseline` (~0.36M) on unseen-effect `k=1` or changed-twin RMSE; OR
  3. `swapped_fourth` scores within `5.0 pp` of true `obs4` on changed twins (evidence ignored); OR
  4. Ordinary-world control regressions exceed `1 / 24` worlds (`> 4.2 pp`).
