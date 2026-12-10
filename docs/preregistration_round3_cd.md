# Prospective Preregistration Draft — Round 3 Confirmatory Evaluation on Reserved Cohorts C and D

**Status:** PROSPECTIVE DRAFT — Cohorts C (`4000000..4000399`) and D (`5000000..5000399`) remain **strictly untouched**. No binding manifest has been generated and neither cohort may be evaluated until the project owner explicitly approves this protocol, the candidate commit SHA, and the pre-outcome manifest lock digest.

---

## 1. Scientific Question & Prior Record

Round 1's locked evaluation on Cohorts A and B ([docs/evidence/confirmatory-v2-20261209/README.md](evidence/confirmatory-v2-20261209/README.md)) confirmed own-history error recurrence and its mitigation by the native Layer-0 gate (`5/5` seeds in both A and B), while returning an overall preregistered verdict of **`UNREPLICATED_OR_INCONCLUSIVE`** because donor-navigation criteria were not met. Round 2 introduced the precision-gated all-layer baseline `transformer-epistemic-v2` (`a7ee38c`), which eliminated single-corridor donor flips on `dev28` (`0/1` discordant outcomes across 1,000 comparisons) and preserved fog/static memory, but revealed two structural limits:
1. **Moderate Gaussian noise failure (`σ = 0.15`):** `frozen-v2` opposite-donor Brier error reached `0.561` (vs `0.086` for `l0gate`) because pixel-coherence precision misclassified noisy frames as uninformative.
2. **Whole-frame partial-observation ceiling (`dev29`/`dev30`):** When an agent holds two independent spatial facts (perpendicular corridors `A` and `B`, `90°` apart) and a partial glimpse reveals only one corridor, any whole-frame gate—whether handcrafted (`frozen-v2`, `v2-recal`, `r3-v2-seq16`) or learned (`r3-enc-conf`)—overwrites the unobserved corridor (`~47–53%` joint accuracy, matching the `50%` observation-only ceiling).

**Round 3 asks:** *Can a world model with a lightweight (`+5.3k`-parameter) self-supervised selective supersession gate (`r3-selective`, `epistemic_gate_v3 = "selective"`, `attn_logit_cap = 8.0`, `epistemic_v3_alpha = 32.0`) revise a contradicted visible memory while retaining an unobserved true memory, translate both beliefs into executed two-decision dark navigation, and generalize across moderate Gaussian noise, fog, TV static, and a held-out localized center occluder?*

---

## 2. Registered Models & Exact Fairness Controls

All models are evaluated across the same five training seeds (`1729, 1730, 1731, 1732, 1733`) with zero simulator truth at inference:

| Model ID | Role | Params | Training Protocol | Gate Mechanism |
|---|---|---:|---|---|
| **`r3-selective`** | **Primary Round 3 Candidate** | `860,037` | `mixed_selective` (`seq=16`), 3k updates, disclosed `corrupt_recontact_prob=0.35` (7 corruptions, NEVER center occluder), `partial_mismatch_prob=0.35`, `attn_logit_cap=8.0`, `alpha=32.0` | Self-supervised encoder confidence (`conf_head`) + pairwise selective supersession `s(k, j)` using learned Q/K content + action-integrated relative odometry |
| `r3-enc-conf` | Matched learned whole-frame baseline | `855,540` | **Identical** to `r3-selective` | Same `conf_head`, whole-frame `s ≡ 1` |
| `r3-v2-seq16` | Matched pixel-precision baseline | `854,739` | **Identical** clip protocol & corruptions | Handcrafted `v2` pixel precision, whole-frame hard/soft bias |
| `v2-recal` | Zero-retrain threshold baseline | `854,739` | Frozen `a7ee38c` weights | Recalibrated pixel threshold (`coh_power=0.35, c_lo=0.055, c_hi=0.095`) |
| `frozen-v2` | Historical Round 2 anchor (`a7ee38c`) | `854,739` | Frozen `a7ee38c` weights | Original `v2` pixel precision |
| `r3-sel-no-motor` | Mechanistic ablation (secondary) | `860,037` | **Identical** to `r3-selective` | Zeros relative odometry `(cos Δθ, sin Δθ, Δx, Δy)` |
| `r3-sel-no-content` | Mechanistic ablation (secondary) | `860,037` | **Identical** to `r3-selective` | Zeros `sel_q(h_k) * sel_k(h_j)` |

---

## 3. Reserved Final Cohorts (C & D)

- **Cohort C:** seeds `4,000,000 .. 4,000,399` (`n = 400` worlds).
- **Cohort D:** seeds `5,000,000 .. 5,000,399` (`n = 400` worlds).
- Both cohorts are verified 100% map-fingerprint unique and disjoint from all 37 registered development/probe splits (`scripts/freeze_final.py`) AND from Round 1 Cohorts A (`2,000,000+`) and B (`3,000,000+`).
- Within each cohort (`base ∈ {4_000_000, 5_000_000}`):
  - Two-fact selective-update assay: `n = 128` episodes (`base .. base + 127`, 2 exact 64-cell counterbalanced cycles covering cardinal direction, turn sign, A-vs-B visibility, and `(f_A, f_B) ∈ {0,1}^2`).
  - Generalization suite: `n = 400` single worlds for natural own-history recurrence, `n = 200` disjoint pairs for executed closed-loop single-corridor navigation (reporting absolute rates and both discordant directions `own=1→don=0` and `own=0→don=1`), and `n = 100` disjoint pairs for the 9-condition degradation sweep (clear, fog `0/0.25/0.5`, noise `0.05/0.15/0.30`, TV static `0.30`, and **held-out localized center occluder `frac = 0.55`**).

---

## 4. Uncertainty & Shared-World Inference

Because the same cohort worlds are evaluated across all 5 seeds, primary cross-model contrasts use **world-clustered paired bootstrap 95% confidence intervals** (`2,000` resamples over the `128` shared worlds on the selective-update task or `100` shared pairs on degradations, averaging the paired model difference across the 5 seeds within each world before resampling). In addition, per-seed paired bootstrap 95% CIs are computed on every individual seed (`1729..1733`) and reported as `posCI/5`.

---

## 5. Pre-Specified Co-Primary Endpoints & Practical Margins

All criteria are enforced automatically with zero PyTorch imports by `scripts/confirmatory_r3_cd.py verify-cd`:

### Co-Primary Endpoint R3-EP1 — Selective Partial-Observation Revision (`vis_wrong_hid_right__partial`)
1. **Beat `frozen-v2` (enforced separately for BOTH Joint Belief AND Executed 2-Leg Route Completion):** 5-seed mean gain **≥ +10.0pp**, world-clustered paired 95% CI strictly `> 0`, **≥ 4/5** positive seeds, and **≥ 3/5** individually positive seed CIs — enforced **separately** for Joint Belief AND for Route Completion.
2. **Beat training-matched `r3-enc-conf` (enforced separately for BOTH Joint Belief AND Executed 2-Leg Route Completion):** 5-seed mean gain **≥ +10.0pp**, world-clustered paired 95% CI strictly `> 0`, **≥ 4/5** positive seeds, and **≥ 3/5** individually positive seed CIs — enforced **separately** for Joint Belief AND for Route Completion.
3. **Visibility reversal & observation-only floor:** `r3-selective` achieves **≥ 60.0%** Joint Belief in BOTH `A-visible` and `B-visible` reversal subsets (5-seed mean), and its overall Joint Belief world-clustered 95% CI lower bound is strictly `> 50.0%` (`obs_only` ceiling).
4. **Final hidden error reduction & causal memory reliance:** `r3-selective` reduces **final hidden error (`1 − final hidden accuracy`)** by **≥ 15.0pp** relative to `r3-enc-conf` (world-clustered 95% CI upper bound `< 0`), while retaining its wrong hidden prior in the counterfactual `vis_right_hid_wrong__partial` arm (`hid_correct ≤ 25.0%`, confirming genuine memory reliance rather than shortcutting). Actual **`before-correct → after-wrong` overwrite transitions** (both unconditional and conditional on pre-glimpse-correct episodes) are computed and reported separately alongside final hidden error.

### Co-Primary Endpoint R3-EP2 — Noise Robustness, Held-Out Occluder & Safety Guards
1. **Moderate Gaussian noise (`σ = 0.15`):** `r3-selective` achieves opposite-donor Brier **≤ 0.20** AND improves over `frozen-v2` by **≥ 0.25** Brier.
2. **Held-out localized center occluder (`frac = 0.55`, unseen in training):** `r3-selective` improves own-memory dark Brier by **≥ 0.10** over BOTH `frozen-v2` AND `v2-recal`, with the world-clustered paired 95% CI upper bound strictly `< 0` enforced **separately** against `frozen-v2` AND against `v2-recal`.
3. **Fog & TV static retention:** `r3-selective` retains own-memory accuracy **≥ 85.0%** on BOTH `fog_0.00` and `static_0.30` (5-seed mean).
4. **Single-corridor navigation safety guard:** `r3-selective` achieves **≥ 75.0%** own-memory executed navigation in **every individual seed (`5/5`)**, with `|all_don − all_own| ≤ 5.0pp` (reporting both discordant flip counts explicitly).

### Secondary Endpoints (Reported Alongside, Independent of Primary Verdict)
- Mechanistic 2×2 ablation contrasts (`r3-selective` vs `r3-sel-no-motor`, `r3-sel-no-content`, `r3-enc-conf`).
- Actual `before-correct → after-wrong` hidden overwrite transitions (unconditional and conditional on `p_hid_pre` correct) for every model.
- Separately labeled natural own-history partial-error arm (`selective_dev30_natural`, zero memory swaps).
- Full degradation curve (`fog 0.25/0.50`, `noise 0.05/0.30`), `both_visible`, `neither_visible`, and natural single-corridor recurrence rate.

---

## 6. Both-Cohort Agreement Rule (C and D)

- **`CONFIRMED`:** Cohort C passes BOTH R3-EP1 and R3-EP2, **AND** Cohort D passes BOTH R3-EP1 and R3-EP2, under the same approved pre-outcome manifest lock.
- **`PARTIAL_OR_MIXED`:** Only one of R3-EP1 or R3-EP2 replicates across both cohorts, OR one cohort passes while the other fails (all failing sub-criteria reported verbatim).
- **`NEGATIVE_OR_UNREPLICATED`:** Neither co-primary endpoint passes in both cohorts.

---

## 7. Pre-Outcome Lock & Execution Protocol (After Owner Approval Only)

1. Owner reviews this protocol and the candidate commit SHA.
2. Generate the candidate manifest and record its printed canonical SHA-256 lock digest (`<LOCK_SHA>`):
   ```powershell
   & .\.venv-cpu\Scripts\python.exe -m scripts.confirmatory_r3_cd build-manifest --out docs/confirmatory_r3_cd_manifest.json
   ```
3. Execute Cohort C and Cohort D once each into fresh non-empty output directories under that verified lock (verifying live code, protocol, and all 35 checkpoint SHA-256 hashes before inference):
   ```powershell
   & .\.venv-cpu\Scripts\python.exe -m scripts.confirmatory_r3_cd run-cohort --cohort C --manifest docs/confirmatory_r3_cd_manifest.json --lock-sha256 <LOCK_SHA> --out runs/final-r3-cohortC --workers 4 --allow-final-cohorts-cd
   & .\.venv-cpu\Scripts\python.exe -m scripts.confirmatory_r3_cd run-cohort --cohort D --manifest docs/confirmatory_r3_cd_manifest.json --lock-sha256 <LOCK_SHA> --out runs/final-r3-cohortD --workers 4 --allow-final-cohorts-cd
   ```
4. Verify and publish the independent zero-PyTorch C+D verdict (checking manifest lock, exact model/seed inventory, checkpoint hashes, raw episode IDs and counts for every file, and all R3-EP1/R3-EP2 criteria) regardless of direction:
   ```powershell
   & .\.venv-cpu\Scripts\python.exe -m scripts.confirmatory_r3_cd verify-cd --cohort-c runs/final-r3-cohortC --cohort-d runs/final-r3-cohortD --manifest docs/confirmatory_r3_cd_manifest.json --lock-sha256 <LOCK_SHA>
   ```
