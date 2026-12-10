# Round 3 Locked Confirmatory Evaluation — Reserved Cohorts C & D (`confirmatory-r3-cd`)

**Binding Verdict:** **`CONFIRMED`** (`16/16` preregistered criteria passed: `8/8` on Cohort C, `8/8` on Cohort D)  
**Candidate Code Commit:** `516198a0b011352342191309dc391c26a9031740` (`516198a`)  
**Pre-Outcome Lock Commit:** `0343eb8d000a487620867be8bf6a2afffc2e65d5` (`0343eb8`, committed and pushed *before* Cohort C or D execution)  
**Canonical Manifest Lock SHA-256:** `8b433b3b21204db966c89651110ae4fb7ae364f8bdb23c6eb1635b6c737b9136`  
**Manifest:** [`docs/confirmatory_r3_cd_manifest.json`](../../confirmatory_r3_cd_manifest.json) | **Preregistration:** [`docs/preregistration_round3_cd.md`](../../preregistration_round3_cd.md)  
**Reserved World Ranges (100% map-fingerprint disjoint from all 37 dev splits and Cohorts A & B):**  
- **Cohort C:** `4000000..4000399` (`runs/final-r3-cohortC`, `128` paired selective episodes × `7` conditions + `400` recurrence worlds + `200` navigation pairs + `100` degradation worlds × `9` conditions, across `7` model families × `5` seeds = `35` models)
- **Cohort D:** `5000000..5000399` (`runs/final-r3-cohortD`, identical locked protocol on independent worlds)

![Round 3 Locked Confirmatory Evaluation on Cohorts C & D](confirmatory_r3_cd.png)

## 1. Criterion-by-Criterion Binding Scorecard (`verdict.json`)

Verified independently with `sys.modules['torch'] = None` (zero PyTorch imports) from raw per-episode CSVs and live manifest hashes.

| Endpoint & Criterion | Registered Threshold | Cohort C (`4000000+`) | Cohort D (`5000000+`) | Status |
|---|---|---|---|---|
| `ep1_vs_frozen_v2` | Joint AND Route each >=+10.0pp, CI>0, >=4/5 seeds, >=3/5 posCI | Joint `+25.78pp` [16.87, 34.38]pp (5/5 seeds, 5/5 CI>0); Route `+25.78pp` [16.87, 34.84]pp (5/5, 5/5) | Joint `+18.44pp` [8.75, 27.66]pp (5/5 seeds, 4/5 CI>0); Route `+18.44pp` [8.75, 27.81]pp (5/5, 4/5) | **PASS (C & D)** |
| `ep1_vs_enc_conf` | Joint AND Route each >=+10.0pp, CI>0, >=4/5 seeds, >=3/5 posCI | Joint `+26.25pp` [17.19, 34.69]pp (5/5 seeds, 5/5 CI>0); Route `+26.25pp` [17.50, 34.53]pp (5/5, 5/5) | Joint `+23.28pp` [14.69, 31.56]pp (5/5 seeds, 4/5 CI>0); Route `+23.28pp` [14.37, 31.87]pp (5/5, 4/5) | **PASS (C & D)** |
| `ep1_reversal_and_obs_only_floor` | A & B >= 60.0%, joint CI lo > 50% | A-vis `73.12%`, B-vis `75.00%`, Joint CI lo `68.44%` | A-vis `71.88%`, B-vis `71.25%`, Joint CI lo `65.78%` | **PASS (C & D)** |
| `ep1_final_hid_err_and_memory_reliance` | final_hid_err <= -15.0pp (CI<0), cf_hid <= 25.0% | Final hid err `-36.88pp` (CI hi `-27.97pp`); CF hid `13.59%`; Actual ovw `1.25%` (`1.56%` cond, `-27.34pp` vs enc-conf) | Final hid err `-36.09pp` (CI hi `-26.71pp`); CF hid `18.44%`; Actual ovw `1.87%` (`2.23%` cond, `-27.50pp` vs enc-conf) | **PASS (C & D)** |
| `ep2_noise_015` | <= 0.2 and gain >= 0.25 | `0.1323` vs v2 `0.5643` (gain `+0.4320`) | `0.1403` vs v2 `0.5573` (gain `+0.4170`) | **PASS (C & D)** |
| `ep2_heldout_occluder` | gain >= 0.1 AND CI<0 separately vs BOTH frozen-v2 and v2-recal | `0.3315` vs v2 `0.5236` [-0.2482, -0.1326] & recal `0.5232` [-0.2477, -0.1324] | `0.3495` vs v2 `0.5748` [-0.2825, -0.1653] & recal `0.5744` [-0.2820, -0.1650] | **PASS (C & D)** |
| `ep2_fog_static_retention` | >= 85.0% on both | Fog `89.0%`, Static `89.0%` | Fog `88.2%`, Static `88.2%` | **PASS (C & D)** |
| `ep2_nav_safety_guard` | every seed >= 75.0%, |delta| <= 5.0pp | Min seed `79.5%`, |Δ| `1.90pp` | Min seed `80.5%`, |Δ| `1.40pp` | **PASS (C & D)** |

## 2. Endpoint 1 — Selective Epistemic Memory Revision (All 7 Five-Seed Models)

Task validation on both cohorts verified `100.0%` pixel isolation, `100.0%` visible-image and prior-hidden decodability, `100.0%` counterfactual route sensitivity to both facts, `obs_only = 50.0%` joint / `50.0%` route / `50.0%` coll, `mem_only = 0.0%` joint / `50.0%` coll, and `oracle = 100.0%` joint / `100.0%` route / `0.0%` coll (`128` episodes × `5` seeds = `640` model-world trials per condition per cohort).

### Cohort C (`4000000..4000399`)

| Model (5 seeds) | Params | Joint Belief & 2-Leg Route % [95% CI] | Vis % | Hid % | Final Hid Err % | Actual Ovw % (Cond %) | Coll % | A-vis / B-vis % | CF Hid-Wrong % | Both-Right % | Seeds Joint % (`1729..1733`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Epistemic-v3 (Selective)** | 860,037 | **74.06%** [68.4, 79.4] | 85.3% | 85.9% | 14.1% | **1.25%** (1.56%) | **7.03%** | 73.1 / 75.0 | 13.6% | 82.0% | `70.3, 83.6, 75.8, 77.3, 63.3` |
| Ablation: No Motor | 860,037 | 63.28% [58.1, 68.3] | 74.7% | 84.4% | 15.6% | 2.81% (4.10%) | 12.34% | 61.2 / 65.3 | 16.7% | 82.5% | `67.2, 74.2, 74.2, 64.1, 36.7` |
| Ablation: No Content | 860,037 | 54.53% [49.2, 60.0] | 86.7% | 63.4% | 36.6% | 19.53% (32.98%) | 29.84% | 54.7 / 54.4 | 33.3% | 61.6% | `46.9, 53.1, 46.9, 76.6, 49.2` |
| Matched Pixel Gate (r3-v2-seq16) | 854,739 | 50.94% [44.8, 57.0] | 98.8% | 51.2% | 48.8% | 37.97% (47.99%) | 33.75% | 53.4 / 48.4 | 51.2% | 50.9% | `55.5, 49.2, 50.8, 50.0, 49.2` |
| Frozen v2 (Round 2) | 854,739 | 48.28% [41.1, 55.2] | 99.7% | 48.4% | 51.6% | 33.12% (46.68%) | 38.59% | 49.7 / 46.9 | 45.8% | 48.3% | `51.6, 46.1, 50.0, 48.4, 45.3` |
| Recalibrated v2 | 854,739 | 46.25% [39.2, 53.1] | 99.7% | 46.4% | 53.6% | 35.16% (49.71%) | 39.22% | 48.1 / 44.4 | 46.4% | 46.2% | `51.6, 43.8, 44.5, 46.1, 45.3` |
| Whole-Frame Enc-Conf | 855,540 | 47.81% [41.6, 54.4] | 97.7% | 49.1% | 50.9% | 28.59% (50.08%) | 42.03% | 46.9 / 48.8 | 49.1% | 48.1% | `51.6, 50.8, 46.1, 46.1, 44.5` |

### Cohort D (`5000000..5000399`)

| Model (5 seeds) | Params | Joint Belief & 2-Leg Route % [95% CI] | Vis % | Hid % | Final Hid Err % | Actual Ovw % (Cond %) | Coll % | A-vis / B-vis % | CF Hid-Wrong % | Both-Right % | Seeds Joint % (`1729..1733`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Epistemic-v3 (Selective)** | 860,037 | **71.56%** [65.8, 77.0] | 82.7% | 86.4% | 13.6% | **1.87%** (2.23%) | **7.03%** | 71.9 / 71.2 | 18.4% | 80.2% | `64.8, 83.6, 73.4, 68.0, 68.0` |
| Ablation: No Motor | 860,037 | 62.66% [57.8, 67.2] | 72.0% | 86.4% | 13.6% | 3.44% (4.97%) | 10.47% | 60.3 / 65.0 | 22.0% | 81.6% | `66.4, 75.8, 77.3, 57.0, 36.7` |
| Ablation: No Content | 860,037 | 54.53% [49.5, 59.7] | 82.7% | 66.2% | 33.8% | 17.81% (29.88%) | 28.75% | 56.2 / 52.8 | 38.1% | 62.3% | `47.7, 53.1, 50.0, 71.9, 50.0` |
| Matched Pixel Gate (r3-v2-seq16) | 854,739 | 51.25% [45.8, 57.0] | 97.7% | 52.5% | 47.5% | 37.50% (45.34%) | 33.44% | 51.9 / 50.6 | 52.5% | 51.2% | `57.0, 49.2, 50.8, 49.2, 50.0` |
| Frozen v2 (Round 2) | 854,739 | 53.12% [46.2, 60.2] | 99.8% | 53.1% | 46.9% | 30.78% (41.20%) | 33.91% | 52.2 / 54.1 | 50.3% | 52.7% | `56.2, 51.6, 54.7, 50.0, 53.1` |
| Recalibrated v2 | 854,739 | 52.19% [45.5, 59.1] | 99.8% | 52.2% | 47.8% | 31.56% (42.20%) | 34.69% | 52.5 / 51.9 | 52.2% | 52.2% | `55.5, 49.2, 53.1, 50.8, 52.3` |
| Whole-Frame Enc-Conf | 855,540 | 48.28% [41.9, 54.5] | 95.3% | 50.3% | 49.7% | 29.37% (49.35%) | 42.66% | 48.8 / 47.8 | 50.3% | 48.6% | `52.3, 48.4, 46.9, 43.8, 50.0` |

### Paired World-Clustered Gains (`r3-selective` minus each comparator)

| Comparator | Cohort C Joint/Route Δ [95% CI] (pos / posCI) | Cohort C Actual Ovw Δ | Cohort D Joint/Route Δ [95% CI] (pos / posCI) | Cohort D Actual Ovw Δ |
|---|---|---|---|---|
| vs `frozen-v2` | `+25.78pp` [16.87, 34.38]pp (5/5, 5/5) | `-31.87pp` [-37.34, -26.56]pp | `+18.44pp` [8.75, 27.66]pp (5/5, 4/5) | `-28.91pp` [-34.69, -23.44]pp |
| vs `r3-enc-conf` | `+26.25pp` [17.19, 34.69]pp (5/5, 5/5) | `-27.34pp` [-32.81, -22.19]pp | `+23.28pp` [14.69, 31.56]pp (5/5, 4/5) | `-27.50pp` [-33.12, -22.03]pp |
| vs `v2-recal` | `+27.81pp` [18.59, 36.56]pp (5/5, 5/5) | `-33.91pp` [-39.38, -28.44]pp | `+19.38pp` [9.68, 28.59]pp (5/5, 4/5) | `-29.69pp` [-35.47, -24.22]pp |
| vs `r3-v2-seq16` | `+23.12pp` [14.53, 31.25]pp (5/5, 5/5) | `-36.72pp` [-42.34, -31.25]pp | `+20.31pp` [12.97, 27.81]pp (5/5, 4/5) | `-35.62pp` [-41.41, -30.31]pp |
| vs `r3-sel-no-motor` | `+10.78pp` [6.72, 14.54]pp (5/5, 3/5) | `-1.56pp` [-3.12, -0.16]pp | `+8.91pp` [4.84, 12.97]pp (3/5, 2/5) | `-1.56pp` [-3.28, 0.31]pp |
| vs `r3-sel-no-content` | `+19.53pp` [12.34, 26.09]pp (5/5, 4/5) | `-18.28pp` [-22.19, -14.53]pp | `+17.03pp` [10.62, 23.12]pp (4/5, 4/5) | `-15.94pp` [-19.53, -12.34]pp |

## 3. Endpoint 2 — Stress, Held-Out Center Occluder, Natural Recurrence & Single-Corridor Navigation

Degenerate navigation controls on Cohort C: `always_turn = 42.5%` net (`0.0%` open passage), `always_forward = 59.0%` net (`41.0%` collisions). On Cohort D: `always_turn = 38.5%`, `always_forward = 60.5%` (`39.5%` collisions).

### Cohort C (`4000000..4000399`)

| Model | Clean Opp Brier ↓ | Noise σ=0.15 Opp Brier ↓ | Noise σ=0.30 Opp Brier ↓ | Held-Out Occluder Own Brier ↓ | Fog 0% Ret ↑ | Static Ret ↑ | Single-Corridor Rec % (Rec&Fail) | Single-Corridor Nav Own → Donor (Δ, `own1/don0` : `own0/don1`) | Min Seed Own Nav |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| **Epistemic-v3 (Selective)** | 0.136 | **0.132** | 0.154 | **0.332** | 89.0% | 89.0% | 6.85% (40) | 85.7% → 83.8% (`-1.9pp`, `47/28`) | 79.5% |
| Ablation: No Motor | 0.146 | 0.147 | 0.175 | 0.295 | 93.3% | 93.3% | 7.70% (34) | 89.2% → 87.4% (`-1.8pp`, `37/19`) | 85.5% |
| Ablation: No Content | 0.157 | 0.165 | 0.218 | 0.258 | 88.9% | 89.2% | 8.50% (44) | 88.7% → 89.4% (`+0.7pp`, `9/16`) | 87.5% |
| Matched Pixel Gate (r3-v2-seq16) | 0.119 | 0.234 | 0.453 | 0.552 | 85.0% | 85.0% | 5.90% (20) | 87.9% → 87.9% (`+0.0pp`, `0/0`) | 80.5% |
| Frozen v2 (Round 2) | 0.120 | 0.564 | 0.589 | 0.524 | 87.4% | 87.4% | 3.50% (16) | 91.5% → 91.7% (`+0.2pp`, `0/2`) | 87.5% |
| Recalibrated v2 | 0.120 | 0.169 | 0.521 | 0.523 | 87.4% | 87.4% | 3.35% (14) | 91.7% → 91.7% (`+0.0pp`, `0/0`) | 89.0% |
| Whole-Frame Enc-Conf | 0.153 | 0.152 | 0.163 | 0.252 | 86.2% | 85.9% | 5.40% (43) | 89.6% → 90.0% (`+0.4pp`, `11/15`) | 85.5% |

### Cohort D (`5000000..5000399`)

| Model | Clean Opp Brier ↓ | Noise σ=0.15 Opp Brier ↓ | Noise σ=0.30 Opp Brier ↓ | Held-Out Occluder Own Brier ↓ | Fog 0% Ret ↑ | Static Ret ↑ | Single-Corridor Rec % (Rec&Fail) | Single-Corridor Nav Own → Donor (Δ, `own1/don0` : `own0/don1`) | Min Seed Own Nav |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| **Epistemic-v3 (Selective)** | 0.136 | **0.140** | 0.171 | **0.349** | 88.2% | 88.2% | 8.10% (45) | 83.4% → 82.0% (`-1.4pp`, `42/28`) | 80.5% |
| Ablation: No Motor | 0.143 | 0.144 | 0.176 | 0.298 | 92.0% | 92.0% | 10.05% (36) | 85.5% → 85.2% (`-0.3pp`, `27/24`) | 80.0% |
| Ablation: No Content | 0.148 | 0.153 | 0.198 | 0.258 | 89.9% | 89.9% | 10.45% (46) | 83.9% → 83.8% (`-0.1pp`, `13/12`) | 82.5% |
| Matched Pixel Gate (r3-v2-seq16) | 0.095 | 0.203 | 0.448 | 0.608 | 87.8% | 87.8% | 7.15% (22) | 83.8% → 83.8% (`+0.0pp`, `0/0`) | 81.5% |
| Frozen v2 (Round 2) | 0.100 | 0.557 | 0.599 | 0.575 | 90.8% | 90.8% | 4.15% (7) | 89.2% → 89.5% (`+0.3pp`, `0/3`) | 86.5% |
| Recalibrated v2 | 0.099 | 0.149 | 0.502 | 0.574 | 90.8% | 90.8% | 3.90% (5) | 89.6% → 89.6% (`+0.0pp`, `0/0`) | 87.5% |
| Whole-Frame Enc-Conf | 0.144 | 0.143 | 0.155 | 0.258 | 88.0% | 88.0% | 7.70% (52) | 83.4% → 83.0% (`-0.4pp`, `9/5`) | 78.0% |

## 4. Honest Trade-Offs, Secondary Controls & Natural Own-Error Funnel

1. **Selective revision vs. single-corridor hard-wipe trade-off:** `r3-selective` cuts actual hidden-memory overwrites to **`1.25%` (C) / `1.87%` (D)** (`1.56% / 2.23%` conditional on prior-correct hidden memory) vs **`28.6–38.0%`** for all whole-frame models, and slashes 2-leg selective route collisions from **`33.8–42.0%`** down to **`7.03%` (both C & D)**. The honest price of keeping past memory tokens partially accessible is residual donor sensitivity in the single-corridor navigation benchmark: `r3-selective` records `47/28` discordant pairs (`−1.9pp`, `85.7% → 83.8%`) on Cohort C and `42/28` (`−1.4pp`, `83.4% → 82.0%`) on Cohort D, and `6.85%` (C) / `8.10%` (D) unconditional own-error recurrence, compared to `frozen-v2`'s `0/2` (`C`) / `0/3` (`D`) discordant pairs and `3.50% / 4.15%` recurrence (which achieves zero donor bleed only by erasing all prior corridor memory on every clear frame).
2. **Held-out center occluder nuance:** `r3-selective` cleanly beats both pixel-threshold gates on the unseen localized center occluder (`0.332` vs `0.524`/`0.523` on C; `0.350` vs `0.575`/`0.574` on D; both CIs strictly `< 0`). However, the simpler learned whole-frame encoder-confidence baseline `r3-enc-conf` scores even lower on the occluder (`0.252` on C, `0.258` on D). This cleanly separates the two mechanisms: **learned encoder confidence** drives OOD degradation calibration, while **content × motor-odometry selective routing** drives selective multi-fact memory revision (`+26.3pp` on C and `+23.3pp` on D over `r3-enc-conf`).
3. **Both-visible & neither-visible controls:** On `both_visible` (two sequential glimpses in one dark gap), `r3-selective` achieves `33.1%` (C) / `35.0%` (D) joint accuracy vs `frozen-v2`'s `52.2%` (C) / `52.7%` (D) — two sequential glimpses remain harder when each glimpse softly suppresses prior tokens. On `neither_visible`, `r3-selective` falls to floor (`3.0%` C / `2.3%` D), confirming no hidden leak.
4. **Natural two-fact own-error arm (descriptive):** Because all trained models have high initial accuracy on clean corridor views, naturally occurring `vis_wrong_hid_right` cases before recontact are rare across `640` own-history episodes per cohort: `n = 5` (C, hid `100.0%`, joint `40.0%`) and `n = 11` (D, hid `100.0%`, joint `27.3%`) for `r3-selective`, vs `n = 30` (C, joint `46.7%`) and `n = 49` (D, joint `69.4%`) for `frozen-v2`.
5. **2×2 mechanistic ablation replicates on both reserved cohorts:** Removing motor odometry (`r3-sel-no-motor`) drops joint/route accuracy by **`-10.8pp` (C, 5/5 seeds lower) / `-8.9pp` (D, 3/5 seeds lower)** (world-clustered 95% CIs exclude zero on both cohorts), while removing Q/K content matching (`r3-sel-no-content`) drops it by **`-19.5pp` (C, 5/5 seeds) / `-17.0pp` (D, 4/5 seeds)** and spikes actual overwrites from `1.25%/1.87%` to `19.53%/17.81%` (seed `1732` partially compensates via motor-only routing at `76.6%` C / `71.9%` D).

## 5. Independent Zero-PyTorch Reproduction Commands

```powershell
# 1. Independently verify the locked C+D verdict with PyTorch disabled:
& .\.venv-cpu\Scripts\python.exe -c "import sys; sys.modules['torch'] = None; sys.argv = ['confirmatory_r3_cd', 'verify-cd', '--cohort-c', 'runs/final-r3-cohortC', '--cohort-d', 'runs/final-r3-cohortD', '--manifest', 'docs/confirmatory_r3_cd_manifest.json', '--lock-sha256', '8b433b3b21204db966c89651110ae4fb7ae364f8bdb23c6eb1635b6c737b9136']; from scripts.confirmatory_r3_cd import main; main()"

# 2. Regenerate Cohort C & D full summary JSONs (zero PyTorch):
& .\.venv-cpu\Scripts\python.exe -m scripts.reproduce_round3_table --run-dir runs/final-r3-cohortC --out docs/evidence/confirmatory-r3-cd/cohortC_summary.json
& .\.venv-cpu\Scripts\python.exe -m scripts.reproduce_round3_table --run-dir runs/final-r3-cohortD --out docs/evidence/confirmatory-r3-cd/cohortD_summary.json

# 3. Regenerate this report and the 3-panel figure (zero PyTorch):
& .\.venv-cpu\Scripts\python.exe -m scripts.report_confirmatory_r3_cd
```
