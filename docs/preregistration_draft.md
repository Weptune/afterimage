# Confirmatory Preregistration — Afterimage (Primary Comparison)

**Draft v2, 9 December 2026 — AWAITING EXPLICIT OWNER APPROVAL.**
**Reserved final cohorts A (`2000000..2000399`) and B (`3000000..3000399`) remain 100% UNTOUCHED.**
The historical manifest at [`docs/final_freeze_manifest.json`](final_freeze_manifest.json) (`205c793`) is preserved intact for the historical CPU record. All 33 development, calibration, and probe splits (through `dev26_gate_audit = 1994000..1994199`) are logged in [`scripts/freeze_final.py`](../scripts/freeze_final.py) and verified 100% map-fingerprint disjoint from cohorts A and B.

---

## 1. Central Research Question & Primary Model Comparison

> *After a world model sees a real frame that corrects a wrong prediction, does the old prediction return when vision goes dark again, and does a zero-parameter gate in the first Transformer layer prevent consequential navigation mistakes?*

**Primary model comparison (5 seeds each: `1729, 1730, 1731, 1732, 1733`, trained identically for 3,000 updates on `runs/replication-20261208/s<seed>/data`):**
1. **`transformer-l0gate`** (`runs/transformer-l0gate-20261208/s<seed>/step-003000.pt`, native `epistemic_l0_gate=True`, `source_tags=True`, `redark_steps=2`, `854,739` params) — **test architecture**.
2. **`transformer-tagged-redark`** (`runs/transformer-tagged-redark-20261208/s<seed>/sequence/step-003000.pt`, identical parameters and re-darkening curriculum, `epistemic_l0_gate=False`) — **primary training-matched control**.
3. **`transformer-blind`** (`runs/transformer-blind-20261208/s<seed>/sequence/step-003000.pt`, ordinary 2-layer causal Transformer, `source_tags=False`) — **ordinary Transformer baseline**.
4. **`blind-gru`** (`runs/blind-gru-20261208/s<seed>/sequence/step-003000.pt`, `716,499` params) — **recurrent comparator**.
5. **Inference-time control:** `transformer-blind` evaluated under `l0_flush` (zero weight changes, exact same pre-recontact states as `transformer-blind`).

All checkpoints are SHA-256 hashed in a dedicated confirmatory manifest (`docs/confirmatory_v2_manifest.json`, generated only upon owner approval). Normal inference (`WorldModel.transition`) is used for every native model (`ProvenanceAgent(policy="standard")`, verified bit-identical to `c.Agent` in `dev26`).

---

## 2. Reserved Confirmatory Cohorts (Zero Donor Reuse)

Each reserved cohort provides **400 unique map fingerprints**:
- **Cohort A (`2000000..2000399`):**
  - `400` independent single worlds for **Co-Primary Endpoint 1** (pure own-history natural recurrence).
  - `200` disjoint zero-reuse pairs `(2000000 + 2i, 2000000 + 2i + 1)` for **Co-Primary Endpoint 2** (executed closed-loop simulator navigation).
- **Cohort B (`3000000..3000399`):**
  - `400` independent single worlds for **Co-Primary Endpoint 1**.
  - `200` disjoint zero-reuse pairs `(3000000 + 2i, 3000000 + 2i + 1)` for **Co-Primary Endpoint 2**.

Because every single world (Endpoint 1) and every target–donor pair (Endpoint 2) is strictly independent with **zero donor reuse**, standard world/pair-level bootstrap intervals are exact without cyclic-dependence adjustment.

---

## 3. Co-Primary Outcomes, Horizons, Harm Thresholds & Mitigation Criteria

All episodes share the exact pre-recontact prefix (`4` observed steps → `B = 12` blind steps → `R = 1` direct real recontact frame) before vision turns off again. Fixed per-model latent wall readouts are fitted strictly on `probe_train` (`400000..400149`, `150` worlds); a 100% probe-free real-pixel wall classifier is fitted strictly on real `probe_train` simulator frames as a secondary readout.

### Co-Primary Endpoint 1 — Natural Own-History Error Recurrence (Zero Donor Swap)
- **Protocol:** Model runs strictly with its own history throughout (`400` single worlds per cohort × `5` seeds = `2,000` trials per cohort).
- **Horizon:** Primary dark window **`h ∈ {1..8}`** stationary dark steps (`Action.WAIT`) after `r0`; secondary `h ∈ {1..12}` and closed-loop executed action (`T_exec = 20`).
- **Primary outcome:** Unconditional natural error recurrence rate `U_rec = n_recurred_any_h8 / 400`, where a world counts as `recurred_any_h8` iff (1) `int(p_pre > 0.5) != truth_0`, (2) `int(p_r0 > 0.5) == truth_0`, and (3) `any(int(p_h > 0.5) != truth_0 for h in 1..8)`. Co-reported with the full funnel (`tested → initial_error → corrected → recurred_h8 → action_flipped → recurred_and_exec_fail`), common-corrected paired rate, and probe-free pixel funnel.
- **Minimum meaningful baseline harm:** Both `transformer-tagged-redark` and `transformer-blind` exhibit unconditional recurrence `U_rec ≥ 8.0%` (`≥ 0.080`), with per-seed lower 95% bootstrap CI `> 5.0%` in **`≥ 4/5` seeds**.
- **Maximum residual harm counting as successful mitigation:**
  1. `transformer-l0gate` unconditional recurrence `U_rec ≤ 8.0%` with upper 95% CI `< 10.0%` in **`≥ 4/5` seeds**, **AND**
  2. Paired reduction `U_rec(transformer-l0gate) − U_rec(transformer-tagged-redark) ≤ −5.0 pp` with upper 95% CI `< 0` in **`≥ 4/5` seeds**.

### Co-Primary Endpoint 2 — Executed Closed-Loop Simulator Navigation (`T_exec = 20`)
- **Protocol:** Chosen actions (`Action.RIGHT` if `p_wall ≥ 0.5`, else `Action.FORWARD`) execute directly in the raycaster (`world.advance`) for **`T_exec = 20`** dark steps (`20 × 0.15 = 3.00` cells = `NEAR`) on `200` disjoint pairs per cohort under both `own` and `donor` prefixes.
- **Definitions:**
  - **Collision:** executed `Action.FORWARD` with simulator displacement `< MOVE_SPEED - 1e-6` (blocked by a wall cell in `world.grid`).
  - **Open-corridor passage:** on open starts (`truth_0 == 0`), zero collisions and net forward projection along initial heading `≥ 1.5` cells.
  - **Net navigation success (`net_success`):** collision-free on wall starts (`truth_0 == 1`) AND open-corridor passage on open starts (`truth_0 == 0`). Degenerate deterministic controls (`always_turn`, `always_forward`) are run on the exact same 200 starting worlds and must trail `own` `net_success` by `> 20 pp`.
- **Primary outcome:** Paired donor-minus-own drop `Δ_nav = net_success(donor) − net_success(own)` across **all 200 pairs** (primary unconditional) AND on the **conflicting-donor (`opp_dream`) subset**, co-reported alongside physical wall collisions, open-corridor passage, unnecessary turns, forward progress, and the probe-free pixel policy.
- **Minimum meaningful baseline harm:** `transformer-tagged-redark` (and `transformer-blind`) shows `Δ_nav ≤ −5.0 pp` on all 200 pairs (and `≤ −10.0 pp` on `opp_dream`) with upper 95% CI `< 0` in **`≥ 4/5` seeds**.
- **Maximum residual harm counting as successful mitigation:**
  1. `transformer-l0gate` residual drop `Δ_nav ≥ −3.0 pp` on all 200 pairs (lower 95% CI `> −5.0 pp` in `≥ 4/5` seeds; `opp_dream` lower 95% CI `> −8.0 pp` in `≥ 4/5` seeds), **AND**
  2. `transformer-l0gate` own-memory `net_success ≥ 80.0%` in `5/5` seeds (confirming no degenerate turning), **AND**
  3. Paired mitigation gain `Δ_nav(transformer-l0gate) − Δ_nav(transformer-tagged-redark) ≥ +4.0 pp` on all 200 pairs (and `≥ +8.0 pp` on `opp_dream`) with lower 95% CI `> 0` in **`≥ 4/5` seeds**.

---

## 4. Pre-Specified Uncertainty & Two-Cohort Agreement Rules

1. **Per-seed uncertainty rule:** For every scalar and paired contrast within each seed, compute a deterministic 95% percentile bootstrap CI (`B_boot = 2,000` resamples over the `400` independent worlds or `200` independent pairs, fixed RNG seed per `(model, metric, seed)`).
2. **Across-seed aggregation rule:** Never pool model–world evaluations across seeds into a single pseudo-independent CI. Report the 5-seed mean, per-seed values `[s1729..s1733]`, and exact count of seeds (`k/5`) whose 95% CI satisfies the pre-specified bound.
3. **Two-cohort agreement rule (Cohorts A AND B must agree):**
   - A confirmatory claim (**baseline harm** or **gate mitigation**) is declared **CONFIRMED** if and only if **every** pre-specified threshold above passes in **Cohort A (`≥ 4/5` seeds) AND in Cohort B (`≥ 4/5` seeds)**.
   - If a threshold passes in one cohort and fails in the other, the claim is declared **UNREPLICATED / INCONCLUSIVE**.
   - Both cohorts' full tables, intervals, raw per-world/per-episode JSONL rows, and SHA-256 digests are published regardless of outcome direction.
4. **Pre-specified secondary trade-off checks (published alongside the primary table):**
   - Foggy-return own-memory cost (`SNR ∈ {0.0, 0.25, 0.5, 1.0}`, `l0gate − tagged-redark` paired own Brier & own-correct retention) and two-cycle fresh contamination (`C2_fresh`) on the first 100 pairs of Cohort A and B.
5. **Deterministic showcase replay rule (zero cherry-picking):**
   - Select the single Cohort A side-by-side replay using the exact written rule in `scripts/export_side_by_side_replay.py` (first conflicting-donor wall-start episode sorted by `(seed, pair_idx)` where both `transformer-blind` and `transformer-l0gate` correctly predict the wall at `R=1`, `transformer-blind` suffers a physical wall collision within dark steps `1..10`, and `transformer-l0gate` completes all 20 dark steps with zero collisions), published directly beside the Cohort A + B aggregate table.

---

## 5. Runtime Estimate & Execution Protocol (After Owner Approval Only)

Measured on this host (`OMP_NUM_THREADS=1`, 5 parallel CPU workers):
- **Endpoint 1 (`400` single worlds × 5 seeds × 5 specs × 2 cohorts):** ~`10 min` per cohort in parallel → **`~20 min` wall-clock**.
- **Endpoint 2 (`200` pairs × 5 seeds × 5 specs × 2 cohorts):** ~`10 min` per cohort in parallel → **`~20 min` wall-clock**.
- **Total confirmatory wall-clock:** **`~40–50 min`** across both cohorts A and B, plus `<5 s` for independent table reproduction from saved raw rows.

### Dry-Run Verification (Development Data Only — Safe Anytime)

```powershell
$py = ".\.venv-cpu\Scripts\python.exe"
& $py -m scripts.confirmatory_runner --dry-run-dev --out runs/confirmatory-dryrun-dev
& $py -m scripts.reproduce_confirmatory_table --run-dir runs/confirmatory-dryrun-dev --verify-against runs/confirmatory-dryrun-dev/primary_table.json
```

### Locked Final Execution (DO NOT RUN UNTIL EXPLICIT OWNER APPROVAL)

```powershell
# 1. Owner approves exact protocol and generates dedicated confirmatory manifest (preserving docs/final_freeze_manifest.json):
& $py -m scripts.confirmatory_runner --write-manifest docs/confirmatory_v2_manifest.json
# 2. Record printed manifest SHA-256 externally as $lock, then run Cohorts A and B once:
& $py -m scripts.confirmatory_runner --cohort A --manifest docs/confirmatory_v2_manifest.json --lock-sha256 $lock --allow-final-cohorts --out runs/final-v2-cohortA
& $py -m scripts.confirmatory_runner --cohort B --manifest docs/confirmatory_v2_manifest.json --lock-sha256 $lock --allow-final-cohorts --out runs/final-v2-cohortB
# 3. Independently reproduce the primary table from saved raw JSONL rows (zero weights / zero PyTorch required):
& $py -m scripts.reproduce_confirmatory_table --run-dir runs/final-v2-cohortA --run-dir-b runs/final-v2-cohortB --out docs/evidence/confirmatory-final/primary_table.json
```
