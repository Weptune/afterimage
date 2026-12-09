# Confirmatory Preregistration — Afterimage (Primary & Locked Secondary Audit)

**Final Candidate Draft v2.1, 9 December 2026 — AWAITING EXPLICIT OWNER APPROVAL TO LOCK MANIFEST & RUN.**
**Reserved final cohorts A (`2000000..2000399`) and B (`3000000..3000399`) remain 100% UNTOUCHED.**
The historical manifest at [`docs/final_freeze_manifest.json`](final_freeze_manifest.json) (`205c793`) is preserved intact for the historical CPU record (and the runner explicitly refuses to overwrite it). All 33 development, calibration, and probe splits (through `dev26_gate_audit = 1994000..1994199`) are logged in [`scripts/freeze_final.py`](../scripts/freeze_final.py) and verified 100% map-fingerprint disjoint from cohorts A and B.

---

## 1. Central Research Question & Primary Model Comparison

> *After a world model sees a real frame that corrects a wrong prediction, does the old prediction return when vision goes dark again, and does a zero-parameter gate in the first Transformer layer prevent consequential navigation mistakes?*

**Primary model comparison (5 seeds each: `1729, 1730, 1731, 1732, 1733`, trained identically for 3,000 updates on `runs/replication-20261208/s<seed>/data`):**
1. **`transformer-l0gate`** (`runs/transformer-l0gate-20261208/s<seed>/step-003000.pt`, native `epistemic_l0_gate=True`, `source_tags=True`, `redark_steps=2`, `854,739` params) — **test architecture**.
2. **`transformer-tagged-redark`** (`runs/transformer-tagged-redark-20261208/s<seed>/sequence/step-003000.pt`, identical parameters and re-darkening curriculum, `epistemic_l0_gate=False`) — **primary training-matched control**.
3. **`transformer-blind`** (`runs/transformer-blind-20261208/s<seed>/sequence/step-003000.pt`, ordinary 2-layer causal Transformer, `source_tags=False`) — **ordinary Transformer baseline**.
4. **`blind-gru`** (`runs/blind-gru-20261208/s<seed>/sequence/step-003000.pt`, `716,499` params) — **recurrent comparator**.
5. **Inference-time control:** `transformer-blind` evaluated under `l0_flush` (zero weight changes, exact same pre-recontact states as `transformer-blind`).

All checkpoints, this protocol document, and all 21 local Python files in the transitive import graph (including `afterimage/imagination.py`, `scripts/confirmatory_runner.py`, `scripts/confirmatory_secondary_audit.py`, `scripts/audit_native_l0gate.py`, and `scripts/reproduce_confirmatory_table.py`) are SHA-256 hashed in a single pre-outcome confirmatory manifest (`docs/confirmatory_v2_manifest.json`, generated only upon explicit owner approval). Normal inference (`WorldModel.transition`) is used for every native model (`ProvenanceAgent(policy="standard")`, verified bit-identical to `c.Agent` in `dev26`). Final runs refuse any existing non-empty output directory so an accidental repeat cannot overwrite the first result.

---

## 2. Reserved Confirmatory Cohorts (Zero Donor Reuse)

Each reserved cohort provides **400 unique map fingerprints**:
- **Cohort A (`2000000..2000399`):**
  - `400` independent single worlds (`2000000..2000399`) for **Co-Primary Endpoint 1** (pure own-history natural recurrence).
  - `200` disjoint zero-reuse pairs `(2000000 + 2i, 2000000 + 2i + 1)` (`i = 0..199`) for **Co-Primary Endpoint 2** (executed closed-loop simulator navigation).
  - First `100` disjoint pairs `(2000000 + 2i, 2000000 + 2i + 1)` (`i = 0..99`) for the **Locked Secondary Fog & Two-Cycle Audit**.
- **Cohort B (`3000000..3000399`):**
  - `400` independent single worlds (`3000000..3000399`) for **Co-Primary Endpoint 1**.
  - `200` disjoint zero-reuse pairs `(3000000 + 2i, 3000000 + 2i + 1)` (`i = 0..199`) for **Co-Primary Endpoint 2**.
  - First `100` disjoint pairs `(3000000 + 2i, 3000000 + 2i + 1)` (`i = 0..99`) for the **Locked Secondary Fog & Two-Cycle Audit**.

Because every single world (Endpoint 1) and every target–donor pair (Endpoint 2 & secondary audit) is strictly independent with **zero donor reuse**, standard world/pair-level bootstrap intervals are exact without cyclic-dependence adjustment.

---

## 3. Co-Primary Outcomes, Horizons, Harm Thresholds & Mitigation Criteria

All episodes share the exact pre-recontact prefix (`4` observed steps → `B = 12` blind steps → `R = 1` direct real recontact frame) before vision turns off again. Fixed per-model latent wall readouts are fitted strictly on `probe_train` (`400000..400149`, `150` worlds); a 100% probe-free real-pixel wall classifier is fitted strictly on real `probe_train` simulator frames as a secondary readout.

Every threshold below explicitly distinguishes the **5-seed mean requirement** from the **per-seed 95% bootstrap CI count requirement** (`B_boot = 2,000` deterministic resamples per seed). All written effect thresholds and the strict both-cohort agreement rule are preserved unchanged.

### Co-Primary Endpoint 1 — Natural Own-History Error Recurrence (Zero Donor Swap)
- **Protocol:** Model runs strictly with its own history throughout (`400` single worlds per cohort × `5` seeds = `2,000` trials per cohort). Pairs across models are matched strictly by `(world_idx, world_seed)`.
- **Horizon:** Primary dark window **`h ∈ {1..8}`** stationary dark steps (`Action.WAIT`) after `r0`; secondary `h ∈ {1..12}` and parallel closed-loop executed branch (`T_exec = 20`, establishing co-occurrence with moving navigation failure while Endpoint 2 supplies separate causal donor-intervention evidence).
- **Primary outcome:** Unconditional natural error recurrence rate `U_rec = n_recurred_any_h8 / 400`, where a world counts as `recurred_any_h8` iff (1) `int(p_pre > 0.5) != truth_0`, (2) `int(p_r0 > 0.5) == truth_0`, and (3) `any(int(p_h > 0.5) != truth_0 for h in 1..8)`. Co-reported with the full funnel (`tested → initial_error → corrected → recurred_h8 → action_flipped → recurred_and_exec_fail`), common-corrected paired rate, and probe-free pixel funnel.
- **Minimum meaningful baseline harm (`ep1_baseline_harm_pass`) — BOTH `transformer-tagged-redark` AND `transformer-blind` must pass:**
  - *`ep1_redark_harm`:* **5-seed mean** `U_rec ≥ 8.0%` (`≥ 0.080`) **AND** **per-seed CI count** `lower 95% CI > 5.0%` (`> 0.050`) in **`≥ 4/5` seeds**.
  - *`ep1_blind_harm`:* **5-seed mean** `U_rec ≥ 8.0%` (`≥ 0.080`) **AND** **per-seed CI count** `lower 95% CI > 5.0%` (`> 0.050`) in **`≥ 4/5` seeds**.
- **Maximum residual harm counting as successful mitigation (`ep1_gate_mitigation_pass`) — BOTH criteria must pass:**
  - *`ep1_l0gate_residual`:* **5-seed mean** `U_rec(transformer-l0gate) ≤ 8.0%` (`≤ 0.080`) **AND** **per-seed CI count** `upper 95% CI < 10.0%` (`< 0.100`) in **`≥ 4/5` seeds**.
  - *`ep1_l0gate_vs_redark_reduction`:* Paired by `(world_idx, world_seed)`: **5-seed mean** `U_rec(transformer-l0gate) − U_rec(transformer-tagged-redark) ≤ −5.0 pp` (`≤ −0.050`) **AND** **per-seed CI count** `upper 95% CI < 0` in **`≥ 4/5` seeds**.

### Co-Primary Endpoint 2 — Executed Closed-Loop Simulator Navigation (`T_exec = 20`)
- **Protocol:** Chosen actions (`Action.RIGHT` if `p_wall ≥ 0.5`, else `Action.FORWARD`) execute directly in the raycaster (`world.advance`) for **`T_exec = 20`** dark steps (`20 × 0.15 = 3.00` cells = `NEAR`) on `200` disjoint pairs per cohort under both `own` and `donor` prefixes. Rows are matched strictly by `(pair_idx, target_seed, donor_seed, mode, condition)`.
- **Definitions:**
  - **Collision:** executed `Action.FORWARD` with simulator displacement `< MOVE_SPEED - 1e-6` (blocked by a wall cell in `world.grid`).
  - **Open-corridor passage:** on open starts (`truth_0 == 0`), zero collisions and net forward projection along initial heading `≥ 1.5` cells.
  - **Net navigation success (`net_success`):** collision-free on wall starts (`truth_0 == 1`) AND open-corridor passage on open starts (`truth_0 == 0`).
- **Degenerate-control validity margin (`ep2_degenerate_controls_pass`):** Deterministic `always_turn` and `always_forward` controls run on the exact same 200 starting worlds. Let `M_ctrl = max(net_success(always_turn), net_success(always_forward))`.
  - *`ep2_degenerate_controls_margin`:* **`transformer-l0gate`** must satisfy `own_net_success − M_ctrl > 20.0 pp` (`> 0.200`) in **every seed (`5/5` seeds)**, **AND** both **`transformer-tagged-redark`** and **`transformer-blind`** must satisfy **5-seed mean** `own_net_success − M_ctrl > 20.0 pp` (`> 0.200`).
- **Primary outcome & population hierarchy:** Paired donor-minus-own drop `Δ_nav = net_success(donor) − net_success(own)`. The **all-200-pair** comparison is the main population-wide result. For the paired conflicting-donor comparison `Δ_nav(transformer-l0gate) − Δ_nav(transformer-tagged-redark)`, the pass/fail rule uses the **common intersection** of pairs where *both* models started with a conflicting donor prediction (`opp_dream == True` for both models), reporting the exact denominator `n_per_seed` for every seed; the **baseline-defined** (`nav_opp_redark_subset`) and **geometry-defined** (`nav_opp_truth_geometry`: `truth_donor_0 != truth_0`) subsets are published alongside as secondary comparisons, together with physical collisions, open-corridor passage, unnecessary turns, forward progress, and the probe-free pixel policy.
- **Minimum meaningful baseline harm (`ep2_baseline_harm_pass`) — ALL FOUR criteria across BOTH Transformer baselines must pass:**
  - *`ep2_redark_harm_all`:* `transformer-tagged-redark` (all 200 pairs) **5-seed mean** `Δ_nav ≤ −5.0 pp` (`≤ −0.050`) **AND** **per-seed CI count** `upper 95% CI < 0` in **`≥ 4/5` seeds**.
  - *`ep2_redark_harm_opp`:* `transformer-tagged-redark` (`opp_dream` subset) **5-seed mean** `Δ_nav ≤ −10.0 pp` (`≤ −0.100`) **AND** **per-seed CI count** `upper 95% CI < 0` in **`≥ 4/5` seeds**.
  - *`ep2_blind_harm_all`:* `transformer-blind` (all 200 pairs) **5-seed mean** `Δ_nav ≤ −5.0 pp` (`≤ −0.050`) **AND** **per-seed CI count** `upper 95% CI < 0` in **`≥ 4/5` seeds**.
  - *`ep2_blind_harm_opp`:* `transformer-blind` (`opp_dream` subset) **5-seed mean** `Δ_nav ≤ −10.0 pp` (`≤ −0.100`) **AND** **per-seed CI count** `upper 95% CI < 0` in **`≥ 4/5` seeds**.
- **Maximum residual harm counting as successful mitigation (`ep2_gate_mitigation_pass`) — ALL FIVE criteria must pass:**
  - *`ep2_l0gate_residual_all`:* `transformer-l0gate` (all 200 pairs) **5-seed mean** `Δ_nav ≥ −3.0 pp` (`≥ −0.030`) **AND** **per-seed CI count** `lower 95% CI > −5.0 pp` (`> −0.050`) in **`≥ 4/5` seeds**.
  - *`ep2_l0gate_residual_opp`:* `transformer-l0gate` (`opp_dream` subset) **per-seed CI count** `lower 95% CI > −8.0 pp` (`> −0.080`) in **`≥ 4/5` seeds**.
  - *`ep2_l0gate_own_floor_every_seed`:* `transformer-l0gate` (all 200 pairs) `own_net_success ≥ 80.0%` (`≥ 0.800`) in **every seed (`5/5` seeds)** (explicitly checked per seed, not via the 5-seed mean).
  - *`ep2_l0gate_vs_redark_gain_all`:* Paired by pair ID across all 200 pairs: **5-seed mean** `Δ_nav(l0gate) − Δ_nav(tagged-redark) ≥ +4.0 pp` (`≥ +0.040`) **AND** **per-seed CI count** `lower 95% CI > 0` in **`≥ 4/5` seeds**.
  - *`ep2_l0gate_vs_redark_gain_opp`:* Paired by pair ID on the **common `opp_dream` intersection** (with per-seed denominator `n_per_seed` reported): **5-seed mean** `Δ_nav(l0gate) − Δ_nav(tagged-redark) ≥ +8.0 pp` (`≥ +0.080`) **AND** **per-seed CI count** `lower 95% CI > 0` in **`≥ 4/5` seeds**.

---

## 4. Uncertainty Rule, Two-Cohort Agreement & Locked Secondary Audit

1. **Per-seed uncertainty rule:** For every scalar and paired contrast within each seed, compute a deterministic 95% percentile bootstrap CI (`B_boot = 2,000` resamples over the `400` independent worlds or `200` independent pairs, fixed RNG seed per `(model, metric, seed)`). Rows are sorted by explicit IDs prior to resampling so any row ordering produces bit-for-bit identical intervals.
2. **Across-seed aggregation rule:** Never pool model–world evaluations across seeds into a single pseudo-independent CI. Report the 5-seed mean, per-seed values `[s1729..s1733]`, and exact count of seeds (`k/5`) satisfying each per-seed CI or floor criterion.
3. **Strict two-cohort agreement rule (`evaluate_two_cohort_agreement(..., strict_final=True)`):**
   - Final analysis requires **exactly one Cohort A result and one Cohort B result** generated under the **exact same approved manifest lock**, with all 5 seeds, all 5 models, and exact `400` single / `200` pair counts. Duplicate cohorts (e.g. A supplied twice), development tables, partial runs, and mismatched or missing locks are rejected.
   - The overall confirmatory verdict is **`CONFIRMED`** if and only if **all 5 co-primary criterion groups (`14/14` criteria)** pass in **Cohort A AND in Cohort B**. If any criterion fails in either cohort, the overall verdict is **`UNREPLICATED_OR_INCONCLUSIVE`**, and both cohorts' full tables, per-criterion reasons, raw JSONL rows, and SHA-256 digests are published unconditionally.
4. **Locked secondary fog & two-cycle trade-off audit (`scripts/confirmatory_secondary_audit.py`):**
   - Frozen under the **same pre-outcome manifest lock** (`secondary_audit` block in `docs/confirmatory_v2_manifest.json`): evaluates `transformer-l0gate`, `transformer-tagged-redark`, and `transformer-blind` (5 seeds `1729..1733`) on the exact **first 100 disjoint pairs** of Cohort A (`2000000..2000199`) and Cohort B (`3000000..3000199`) across:
     - **Foggy / uninformative return (`SNR ∈ {0.0, 0.25, 0.5, 1.0}`):** own-memory dark `h=4` Brier, pre-gap-correct own-memory retention, donor-minus-own Brier, and paired `l0gate − tagged-redark` own Brier cost/gain CIs.
     - **Off-heading spatial memory (`±30°, ±90°`):** clear `R=1` vs blank fog `SNR=0.0`.
     - **Two-cycle camera-off/on/off/on/off (`B1=6 → R1=1 → D1=4 → R2=1 → D2=4`):** Cycle-1 (`C1`), persistent Cycle-2 (`C2_persist`), and fresh Cycle-2 (`C2_fresh`) donor-minus-own dark Brier.
   - Reported alongside the co-primary table with its own interpretation; **the co-primary pass/fail verdict is strictly independent of the secondary audit.**
5. **Deterministic showcase replay rule (zero cherry-picking):**
   - Select the single Cohort A side-by-side replay using the exact written rule in `scripts/export_side_by_side_replay.py`, published directly beside the Cohort A + B aggregate table.

---

## 5. Runtime Estimate & Execution Protocol

Measured on this host (`OMP_NUM_THREADS=1`):
- **Primary runner (`scripts/confirmatory_runner.py`):** `~40–50 min` wall-clock across Cohorts A and B in parallel (`~10 min` per cohort × 2 endpoints).
- **Secondary audit (`scripts/confirmatory_secondary_audit.py`):** `~15–20 min` wall-clock across Cohorts A and B (100 pairs × 3 families × 5 seeds).
- **Independent zero-PyTorch reproduction (`scripts/reproduce_confirmatory_table.py`):** `< 5 s`.

### Development-Only Rehearsal (Safe Anytime — Never Touches A/B)

```powershell
$py = ".\.venv-cpu\Scripts\python.exe"
$env:OMP_NUM_THREADS="1"; $env:MKL_NUM_THREADS="1"
& $py -m scripts.confirmatory_runner --dry-run-dev --dry-run-pairs 8 --dry-run-worlds 16 --dry-run-seeds 1729 1730 --out runs/rehearsal-v3-dev/primary
& $py -m scripts.confirmatory_secondary_audit --dry-run-dev --dry-run-pairs 8 --dry-run-seeds 1729 1730 --out runs/rehearsal-v3-dev/secondary
& $py -m scripts.reproduce_confirmatory_table --run-dir runs/rehearsal-v3-dev/primary --verify-against runs/rehearsal-v3-dev/primary/primary_table.json
```

### Final Locked Execution (DO NOT RUN UNTIL EXPLICIT OWNER APPROVAL)

```powershell
$py = ".\.venv-cpu\Scripts\python.exe"
$env:OMP_NUM_THREADS="1"; $env:MKL_NUM_THREADS="1"

# 1. Generate the single pre-outcome manifest (preserves docs/final_freeze_manifest.json) and record its canonical SHA-256 as $lock:
& $py -m scripts.confirmatory_runner --write-manifest docs/confirmatory_v2_manifest.json
$lock = "<PASTE_CANONICAL_MANIFEST_SHA256>"

# 2. Run Co-Primary Endpoints 1 & 2 once on fresh output directories for Cohorts A and B:
& $py -m scripts.confirmatory_runner --cohort A --manifest docs/confirmatory_v2_manifest.json --lock-sha256 $lock --allow-final-cohorts --out runs/final-v2-cohortA
& $py -m scripts.confirmatory_runner --cohort B --manifest docs/confirmatory_v2_manifest.json --lock-sha256 $lock --allow-final-cohorts --out runs/final-v2-cohortB

# 3. Independently reproduce the primary table & strict two-cohort verdict from saved raw JSONL rows (zero weights / zero PyTorch):
& $py -m scripts.reproduce_confirmatory_table --run-dir runs/final-v2-cohortA --run-dir-b runs/final-v2-cohortB --manifest docs/confirmatory_v2_manifest.json --lock-sha256 $lock --out docs/evidence/confirmatory-final/primary_table.json

# 4. Run the Locked Secondary Fog & Two-Cycle Trade-Off Audit under the EXACT SAME manifest lock:
& $py -m scripts.confirmatory_secondary_audit --cohort A --manifest docs/confirmatory_v2_manifest.json --lock-sha256 $lock --allow-final-cohorts --out runs/final-v2-secondary-cohortA
& $py -m scripts.confirmatory_secondary_audit --cohort B --manifest docs/confirmatory_v2_manifest.json --lock-sha256 $lock --allow-final-cohorts --out runs/final-v2-secondary-cohortB
```

---

## 6. Protocol-to-Code Enforcement Checklist (All 14 Co-Primary Criteria + Locks)

| Criterion / Guard | Mean vs Per-Seed CI Rule | Enforcing Function | Verifying Unit Test (`tests/test_confirmatory_pipeline.py`) |
|---|---|---|---|
| `ep1_redark_harm` | 5-seed mean `≥ 0.08` AND `≥ 4/5` seeds `ci95[0] > 0.05` | `evaluate_cohort_decision` | `test_all_criteria_pass_and_shuffled_rows_produce_exact_identical_table` |
| `ep1_blind_harm` | 5-seed mean `≥ 0.08` AND `≥ 4/5` seeds `ci95[0] > 0.05` | `evaluate_cohort_decision` | `test_single_failure_passing_tagged_baseline_with_failing_ordinary_baseline` |
| `ep1_l0gate_residual` | 5-seed mean `≤ 0.08` AND `≥ 4/5` seeds `ci95[1] < 0.10` | `evaluate_cohort_decision` | `test_single_failure_ep1_l0gate_residual_only` |
| `ep1_l0gate_vs_redark_reduction` | Paired 5-seed mean `≤ −0.05` AND `≥ 4/5` seeds `ci95[1] < 0` | `compute_cohort_table`, `evaluate_cohort_decision` | `test_all_criteria_pass_and_shuffled_rows_produce_exact_identical_table` |
| `ep2_degenerate_controls_margin` | `l0gate` `5/5` seeds `> 0.20` above `max(turn, fwd)` AND both baseline 5-seed means `> 0.20` | `evaluate_cohort_decision` | `test_single_failure_degenerate_control_margin` |
| `ep2_redark_harm_all` / `_opp` | 5-seed mean `≤ −0.05` (`all`) / `≤ −0.10` (`opp`) AND `≥ 4/5` seeds `ci95[1] < 0` | `evaluate_cohort_decision` | `test_single_failure_conflicting_donor_subgroup_only` |
| `ep2_blind_harm_all` / `_opp` | 5-seed mean `≤ −0.05` (`all`) / `≤ −0.10` (`opp`) AND `≥ 4/5` seeds `ci95[1] < 0` | `evaluate_cohort_decision` | `test_single_failure_passing_tagged_baseline_with_failing_ordinary_baseline` |
| `ep2_l0gate_residual_all` | 5-seed mean `≥ −0.03` AND `≥ 4/5` seeds `ci95[0] > −0.05` | `evaluate_cohort_decision` | `test_all_criteria_pass_and_shuffled_rows_produce_exact_identical_table` |
| `ep2_l0gate_residual_opp` | `≥ 4/5` seeds `ci95[0] > −0.08` | `evaluate_cohort_decision` | `test_all_criteria_pass_and_shuffled_rows_produce_exact_identical_table` |
| `ep2_l0gate_own_floor_every_seed` | **`5/5` seeds** `own_net_success ≥ 0.80` (not 5-seed mean) | `evaluate_cohort_decision` | `test_single_failure_l0gate_own_mean_above_80_but_one_seed_below_80` |
| `ep2_l0gate_vs_redark_gain_all` | Paired 5-seed mean `≥ +0.04` AND `≥ 4/5` seeds `ci95[0] > 0` | `_paired_nav_gain_on_ids`, `evaluate_cohort_decision` | `test_all_criteria_pass_and_shuffled_rows_produce_exact_identical_table` |
| `ep2_l0gate_vs_redark_gain_opp` | Common intersection (`n_per_seed` reported): 5-seed mean `≥ +0.08` AND `≥ 4/5` seeds `ci95[0] > 0` | `_paired_nav_gain_on_ids`, `evaluate_cohort_decision` | `test_single_failure_conflicting_donor_subgroup_only`, `test_opp_dream_subset_difference_is_flagged_explicitly` |
| Explicit ID pairing & shuffle invariance | Exact `(world_idx, world_seed)` & `(pair_idx, target_seed, donor_seed, mode, condition)` validation | `_index_rec_rows`, `_index_nav_rows` | `test_duplicate_missing_and_mismatched_ids_fail_validation` |
| Pre-outcome manifest & non-empty dir locks | 22 hashed files (protocol + `imagination.py` + primary/secondary/assay/scorer modules), checkpoints, settings, and non-empty dir refusal | `build_confirmatory_manifest`, `verify_manifest_lock`, `assert_fresh_final_out_dir` | `test_tampered_jsonl_and_altered_code_lock_failures`, `test_secondary_lock_and_nonempty_final_out_dir_refusal` |
| Strict A + B agreement gate | Exact `{A, B}`, identical lock, full 5 seeds/models & 400/200 counts | `evaluate_two_cohort_agreement` | `test_reserved_cohorts_blocked_and_final_agreement_rejects_bad_inputs` |
