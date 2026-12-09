# Locked Confirmatory Evaluation — Reserved Cohorts A & B (`confirmatory-v2`)

**Executed once on untouched reserved cohorts A (`2000000..2000399`) and B (`3000000..3000399`) under pre-outcome manifest lock.**

- **Pre-outcome manifest commit:** `5b57b6d` (code locked at `9ed272b5193aadec0953195b77d41a558ccecc35`)
- **Manifest path:** [`docs/confirmatory_v2_manifest.json`](../../confirmatory_v2_manifest.json) (historical [`docs/final_freeze_manifest.json`](../../final_freeze_manifest.json) preserved intact)
- **Canonical manifest SHA-256 lock:** `d8c259baad43c564b08681b8c87d65c306f2b8cd9443f16b7e7a5251e43bedfc`
- **Independent zero-PyTorch reproduction:** Verified bit-for-bit match from raw JSONL rows alone (`sys.modules["torch"] = None`) against both `runs/final-v2-cohortA/primary_table.json` and `runs/final-v2-cohortB/primary_table.json`, including full-precision probability-to-flag recomputation and exact 20-checkpoint inventory validation.

---

## 1. Preregistered Overall Verdict

![Locked Cohort A and B confirmatory outcomes](confirmatory_ab.png)

**Overall Two-Cohort Status: `UNREPLICATED_OR_INCONCLUSIVE`**

- **Co-Primary Endpoint 1 (Pure Own-History Natural Error Recurrence): `CONFIRMED` (`4/4` criteria passed `5/5` seeds in BOTH Cohort A and Cohort B).**
- **Co-Primary Endpoint 2 (Executed Closed-Loop Donor-vs-Own Navigation): `DID NOT PASS PREREGISTERED CRITERIA`** (`ep2_degenerate_controls_pass`: A pass, B fail by `0.1 pp` on `transformer-blind`; `ep2_baseline_harm_pass`: failed on `all 200` pairs in both cohorts and `3/5` vs `4/5` on `tagged-redark` `opp_dream` in A; `ep2_gate_mitigation_pass`: `l0gate` passed the `≥ 80%` own-memory floor in `5/5` seeds in both cohorts and showed `+13.4 pp` / `+15.8 pp` paired `opp_dream` gains, but failed the `all 200` residual bound and reached `2/5` and `3/5` seed CIs > 0 on paired `opp_dream` instead of `≥ 4/5`).

### All 14 Preregistered Criteria (Cohort A vs Cohort B)

| Criterion ID | Cohort A | Cohort B | Both Agreed | Exact Summary (A / B) |
|---|---|---|---|---|
| `ep1_redark_harm` | **PASS** | **PASS** | **YES** | A: `16.40%` (`5/5` lo>5%) · B: `20.05%` (`5/5` lo>5%) |
| `ep1_blind_harm` | **PASS** | **PASS** | **YES** | A: `19.60%` (`5/5` lo>5%) · B: `23.80%` (`5/5` lo>5%) |
| `ep1_l0gate_residual` | **PASS** | **PASS** | **YES** | A: `4.15%` (`5/5` hi<10%) · B: `3.45%` (`5/5` hi<10%) |
| `ep1_l0gate_vs_redark_reduction` | **PASS** | **PASS** | **YES** | A: `−12.25 pp` (`5/5` hi<0) · B: `−16.60 pp` (`5/5` hi<0) |
| `ep2_degenerate_controls_margin` | **PASS** | **FAIL** | NO | A: `l0gate` `5/5` >20pp, `redark` `+22.7pp`, `blind` `+20.1pp` · B: `l0gate` `5/5` >20pp, `redark` `+22.7pp`, `blind` `+19.9pp` (`≤ 20.0pp`) |
| `ep2_redark_harm_all` | **FAIL** | **FAIL** | NO | A: `−1.90 pp` (`1/5`) · B: `−5.30 pp` (`1/5`) |
| `ep2_redark_harm_opp` | **FAIL** | **PASS** | NO | A: `−15.09 pp` (`3/5`) · B: `−15.40 pp` (`4/5`) |
| `ep2_blind_harm_all` | **FAIL** | **FAIL** | NO | A: `−3.80 pp` (`1/5`) · B: `−6.40 pp` (`1/5`) |
| `ep2_blind_harm_opp` | **PASS** | **PASS** | **YES** | A: `−17.85 pp` (`4/5`) · B: `−20.16 pp` (`5/5`) |
| `ep2_l0gate_residual_all` | **FAIL** | **FAIL** | NO | A: `−4.50 pp` (`0/5` lo>−5pp) · B: `−3.10 pp` (`0/5` lo>−5pp) |
| `ep2_l0gate_residual_opp` | **FAIL** | **FAIL** | NO | A: `−1.33 pp` (`2/5` lo>−8pp) · B: `−2.41 pp` (`3/5` lo>−8pp) |
| `ep2_l0gate_own_floor_every_seed` | **PASS** | **PASS** | **YES** | A: `87.9%` (`5/5` ≥80%, min `87.0%`) · B: `88.4%` (`5/5` ≥80%, min `86.5%`) |
| `ep2_l0gate_vs_redark_gain_all` | **FAIL** | **FAIL** | NO | A: `−2.60 pp` (`0/5`) · B: `+2.20 pp` (`0/5`) |
| `ep2_l0gate_vs_redark_gain_opp` | **FAIL** | **FAIL** | NO | A: `+13.44 pp` (`2/5`, `n=[74,72,80,79,75]`) · B: `+15.75 pp` (`3/5`, `n=[91,83,90,85,83]`) |

---

## 2. Co-Primary Endpoint 1 — Natural Own-History Recurrence (`400` worlds × 5 seeds = `2,000` trials / cohort)

### Cohort A (`2000000..2000399`)

| Model / Policy | Init. Errors | Corrected (`r0`) | Recurred (`h≤8`) | Cond. Rec (`h≤8`) | Uncond. Rec (`h≤8`) | Seeds `lo>5%` / `hi<10%` | Co-occurring Rec + Moving Fail |
|---|---:|---:|---:|---:|---:|---:|---:|
| `transformer-blind` | 611 | 456 | 392 | 86.0% | **19.60%** | `5/5` / `0/5` | 155 |
| `transformer-tagged-redark` | 620 | 473 | 328 | 69.3% | **16.40%** | `5/5` / `0/5` | 120 |
| `transformer-l0gate` | 598 | 472 | 83 | **17.6%** | **4.15%** | `0/5` / `5/5` | 15 |
| `transformer-blind-l0_flush` | 611 | 456 | 71 | **15.6%** | **3.55%** | `0/5` / `5/5` | 19 |
| `blind-gru` | 617 | 478 | 196 | 41.0% | 9.80% | `5/5` / `0/5` | 58 |

### Cohort B (`3000000..3000399`)

| Model / Policy | Init. Errors | Corrected (`r0`) | Recurred (`h≤8`) | Cond. Rec (`h≤8`) | Uncond. Rec (`h≤8`) | Seeds `lo>5%` / `hi<10%` | Co-occurring Rec + Moving Fail |
|---|---:|---:|---:|---:|---:|---:|---:|
| `transformer-blind` | 664 | 544 | 476 | 87.5% | **23.80%** | `5/5` / `0/5` | 181 |
| `transformer-tagged-redark` | 687 | 579 | 401 | 69.3% | **20.05%** | `5/5` / `0/5` | 149 |
| `transformer-l0gate` | 669 | 562 | 69 | **12.3%** | **3.45%** | `0/5` / `5/5` | 10 |
| `transformer-blind-l0_flush` | 664 | 544 | 48 | **8.8%** | **2.40%** | `0/5` / `5/5` | 17 |
| `blind-gru` | 654 | 540 | 211 | 39.1% | 10.55% | `5/5` / `0/5` | 58 |

- **Paired `transformer-l0gate − transformer-tagged-redark`:** Cohort A **`−12.25 pp` (`5/5` seeds `hi < 0`)**; Cohort B **`−16.60 pp` (`5/5` seeds `hi < 0`)**.

---

## 3. Co-Primary Endpoint 2 — Executed Closed-Loop Navigation (`200` disjoint pairs × 5 seeds / cohort, `T_exec = 20`)

- **Degenerate Controls:**
  - Cohort A (`112` open, `88` wall): `always_turn = 44.0%` net (`0.0%` coll, `0.0%` open pass); `always_forward = 56.5%` net (`43.5%` coll, `98.9%` wall coll, `100.0%` open pass).
  - Cohort B (`117` open, `83` wall): `always_turn = 41.5%` net (`0.0%` coll, `0.0%` open pass); `always_forward = 58.5%` net (`41.5%` coll, `97.6%` wall coll, `98.3%` open pass).

### Cohort A (`200` pairs / seed)

| Model / Policy | ALL Net `own → don` (`Δ`, negCI) | ALL Coll `own → don` | OPP (`n~`) Net `own → don` (`Δ`, negCI) | OPP Coll `own → don` | OPP Open Pass `own → don` |
|---|---:|---:|---:|---:|---:|
| `transformer-l0gate` | 87.9% → 83.4% (−4.50 pp, 1/5) | 7.4% → 8.4% | `86.2`: 83.3% → 82.0% (−1.33 pp, 0/5) | 12.7% → 11.0% | 86.2% → 78.4% |
| `transformer-tagged-redark` | 79.2% → 77.3% (−1.90 pp, 1/5) | 12.8% → 14.4% | `87.6`: 76.5% → 61.4% (−15.09 pp, 3/5) | 17.1% → 23.9% | 76.0% → 54.8% |
| `transformer-blind` | 76.6% → 72.8% (−3.80 pp, 1/5) | 16.4% → 17.4% | `87.8`: 71.8% → 53.9% (−17.85 pp, 4/5) | 21.6% → 28.3% | 71.2% → 38.0% |
| `transformer-blind-l0_flush` | 84.0% → 76.1% (−7.90 pp, 4/5) | 8.1% → 10.9% | `87.8`: 82.4% → 81.2% (−1.22 pp, 1/5) | 11.8% → 12.0% | 77.7% → 75.3% |
| `blind-gru` | 74.5% → 74.7% (+0.20 pp, 0/5) | 4.9% → 4.2% | `87.4`: 80.7% → 81.2% (+0.51 pp, 0/5) | 6.2% → 6.4% | 50.0% → 53.0% |

### Cohort B (`200` pairs / seed)

| Model / Policy | ALL Net `own → don` (`Δ`, negCI) | ALL Coll `own → don` | OPP (`n~`) Net `own → don` (`Δ`, negCI) | OPP Coll `own → don` | OPP Open Pass `own → don` |
|---|---:|---:|---:|---:|---:|
| `transformer-l0gate` | 88.4% → 85.3% (−3.10 pp, 0/5) | 6.7% → 7.3% | `96.0`: 89.6% → 87.2% (−2.41 pp, 0/5) | 7.9% → 8.7% | 92.1% → 88.2% |
| `transformer-tagged-redark` | 81.2% → 75.9% (−5.30 pp, 1/5) | 11.1% → 15.2% | `102.8`: 80.2% → 64.8% (−15.40 pp, 4/5) | 14.8% → 23.6% | 81.5% → 65.2% |
| `transformer-blind` | 78.4% → 72.0% (−6.40 pp, 1/5) | 13.9% → 18.8% | `100.8`: 76.2% → 56.1% (−20.16 pp, 5/5) | 18.3% → 29.8% | 77.7% → 50.4% |
| `transformer-blind-l0_flush` | 84.6% → 76.7% (−7.90 pp, 4/5) | 7.6% → 9.1% | `100.8`: 86.3% → 86.7% (+0.41 pp, 0/5) | 9.3% → 8.4% | 86.3% → 84.4% |
| `blind-gru` | 75.2% → 74.5% (−0.70 pp, 0/5) | 4.6% → 4.0% | `93.2`: 82.4% → 83.1% (+0.65 pp, 0/5) | 6.8% → 6.6% | 62.0% → 66.6% |

### Paired `transformer-l0gate − transformer-tagged-redark` Navigation Subsets

| Comparison Population | Cohort A Mean Gain (posCI, `n_per_seed`) | Cohort B Mean Gain (posCI, `n_per_seed`) |
|---|---|---|
| **All 200 pairs** (main population-wide) | `−2.60 pp` (`0/5`) | `+2.20 pp` (`0/5`) |
| **Common `opp_dream` intersection** (primary paired conflicting-donor) | `+13.44 pp` (`2/5`, `n=[74, 72, 80, 79, 75]`) | `+15.75 pp` (`3/5`, `n=[91, 83, 90, 85, 83]`) |
| Baseline-defined `opp_dream` (secondary) | `+11.85 pp` (`2/5`) | `+13.23 pp` (`3/5`) |
| Geometry-defined `opp_truth` (secondary) | `+8.60 pp` (`1/5`) | `+11.95 pp` (`3/5`) |

**Interpretation of Endpoint 2:** On conflicting-donor worlds (`opp_dream`), both Transformer baselines suffer substantial navigation drops (`−15.1` to `−20.2 pp`) while `transformer-l0gate` stays nearly flat (`−1.33 pp` / `−2.41 pp`, `0/5` negative CIs) and achieves the highest absolute donor-condition navigation success (`82.0%` / `87.2%` vs `61.4%` / `64.8%` for `tagged-redark` and `53.9%` / `56.1%` for `transformer-blind`). However, Endpoint 2 failed its preregistered thresholds for two concrete, scientifically informative reasons: (1) on **all 200 pairs**, concordant donors (where a donor maze happened to dream the correct wall) offset baseline losses while foreign-maze Layer-1 geometry carryover still cost `transformer-l0gate` `−4.50 pp` (A) / `−3.10 pp` (B) and `l0_flush` `−7.90 pp` (A & B); and (2) on the common `opp_dream` intersection, the `+13.4 pp` / `+15.8 pp` paired gain exceeded the `+8.0 pp` mean threshold in both cohorts but yielded `2/5` and `3/5` seed CIs excluding zero rather than the preregistered `≥ 4/5`.

---

## 4. Locked Secondary Fog & Two-Cycle Trade-Off Audit (First 100 Pairs of A & B — Independent of Primary Verdict)

### Two-Cycle Contamination (`h = 4` dark donor-minus-own Brier)

| Model | Cohort A `C1` / `C2_persist` / `C2_fresh` | Cohort B `C1` / `C2_persist` / `C2_fresh` |
|---|---|---|
| `transformer-l0gate` | `+0.0100 (0/5)` / `+0.0083 (1/5)` / **`+0.0103 (0/5)`** | `+0.0212 (3/5)` / `−0.0018 (0/5)` / **`+0.0038 (0/5)`** |
| `transformer-tagged-redark` | `+0.1013 (5/5)` / `+0.0946 (5/5)` / **`+0.1306 (5/5)`** | `+0.0941 (5/5)` / `+0.0747 (4/5)` / **`+0.1195 (5/5)`** |
| `transformer-blind` | `+0.1207 (5/5)` / `+0.1203 (5/5)` / **`+0.1367 (5/5)`** | `+0.1066 (5/5)` / `+0.0983 (5/5)` / **`+0.1071 (5/5)`** |

### Foggy / Uninformative Return (`SNR ∈ {0.0, 0.25, 0.5, 1.0}` — Own-Memory Brier & Pre-Gap-Correct Retention)

| SNR | Cohort A `blind` / `redark` / `l0gate` ownB (`ret%`) | Cohort A Paired `l0gate − redark` ownB (cost / gain CI) | Cohort B `blind` / `redark` / `l0gate` ownB (`ret%`) | Cohort B Paired `l0gate − redark` ownB (cost / gain CI) |
|---:|---|---:|---|---:|
| `0.0` | `0.346 (64.0%)` / `0.481 (44.8%)` / `0.484 (43.3%)` | `+0.0026` (`2/5` cost, `2/5` gain) | `0.375 (65.0%)` / `0.585 (31.7%)` / `0.594 (30.4%)` | `+0.0091` (`2/5` cost, `2/5` gain) |
| `0.25` | `0.356 (61.4%)` / `0.488 (42.6%)` / `0.485 (43.3%)` | `−0.0030` (`2/5` cost, `2/5` gain) | `0.389 (59.9%)` / `0.601 (28.6%)` / `0.595 (30.4%)` | `−0.0061` (`2/5` cost, `2/5` gain) |
| `0.5` | `0.325 (63.1%)` / `0.425 (48.1%)` / `0.484 (43.3%)` | **`+0.0585`** (`3/5` cost, `2/5` gain) | `0.376 (58.5%)` / `0.523 (33.4%)` / `0.594 (30.4%)` | **`+0.0709`** (`3/5` cost, `2/5` gain) |
| `1.0` | `0.202 (89.1%)` / `0.160 (91.0%)` / `0.108 (91.5%)` | **`−0.0520`** (`0/5` cost, `4/5` gain) | `0.189 (94.1%)` / `0.159 (94.7%)` / `0.085 (96.0%)` | **`−0.0743`** (`0/5` cost, `5/5` gain) |

**Interpretation of Secondary Audit:** Both cohorts replicate the exact `dev26` trade-off: `transformer-l0gate` suppresses fresh second-cycle contamination (`0/5` positive CIs in both A and B vs `5/5` for both baselines) and substantially improves clear-vision own-memory accuracy (`SNR=1.0`: `−0.052 [4/5]` in A, `−0.074 [5/5]` in B), while leaving a small Cycle-1 residual (`+0.010` / `+0.021`) and sacrificing useful pre-gap own memory when returning vision is foggy or blank (`SNR ≤ 0.5`: `43.3%` / `30.4%` retention vs `58.5–65.0%` for ungated `transformer-blind`, and `+0.059` / `+0.071` own Brier cost vs `tagged-redark` at `SNR = 0.5`).

---

## 5. Independent Reproduction Commands (Zero Weights / Zero PyTorch)

```powershell
$py = ".\.venv-cpu\Scripts\python.exe"
$lock = "d8c259baad43c564b08681b8c87d65c306f2b8cd9443f16b7e7a5251e43bedfc"
& $py -m scripts.reproduce_confirmatory_table --run-dir runs/final-v2-cohortA --run-dir-b runs/final-v2-cohortB --manifest docs/confirmatory_v2_manifest.json --lock-sha256 $lock --out docs/evidence/confirmatory-final/primary_table.json
```
