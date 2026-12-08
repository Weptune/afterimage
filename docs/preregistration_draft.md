# Candidate preregistration for confirmatory contamination evaluation

**Draft, 8 December 2026 (awaiting owner approval; final cohorts A and B remain untouched).** The historical manifest at `docs/final_freeze_manifest.json` (`205c793`) is preserved intact for the historical CPU record and cannot validate the revised runner or replacement weights. All 27 development, calibration, and probe splits (through `dev20_unedited_donor_dark`, seeds `1970000..1970199`) are logged in `scripts/freeze_final.py` and verified 100% map-fingerprint disjoint from cohorts A (`2000000..2000399`) and B (`3000000..3000399`).

## Primary estimand, dependence rule, and minimum meaningful effect (MME)

1. **Donor-swap primary estimand (legacy locked runner `scripts/dream_assay.py` + `scripts/final_analysis.py`):**
   - Direct recontact after 12 blind actions: `DCE_false_swap_vs_neutral_armprobe_brier` (Brier(donor) − Brier(neutral), per-arm probes fitted on 150 `probe_train` worlds, all 400 worlds retained).
   - **Dependence-aware interval (audited in `docs/evidence/dream-replication-20261208/dependence-check.json`):** Because cyclic donor assignment (`i → (i+1) mod N`) induces 1-dependence across adjacent rows, development lag-1 autocorrelation averaged `+0.031` (`p=0`) and `−0.013` (`p=0.9`), and circular block bootstrap (`L=4`) widened CI widths by at most `3.1%`. Confirmatory reporting must publish both the preregistered world-level bootstrap CI and the circular block bootstrap (`L=4`) CI side by side.
   - **Minimum meaningful effect (MME):** `≥ +0.010` Brier across-seed mean (matching the weakest seed's positive-control floor in historical development and exceeding the `0.0076` replacement noise level), with 95% lower limit `> 0` in at least `4/5` seeds in **both** cohorts A and B, gated on planted persistence (`0.9`) lower limit `> 0` in `5/5` seeds in cohort A. An equivalence/practical-null claim requires upper 95% confidence limits below `+0.010` Brier.
2. **Matched-history & dark re-emergence confirmatory option (`afterimage/matched_history.py`, `afterimage/dark_reemergence.py`):**
   - Independent worlds (zero donor reuse — standard world-level bootstrap is exact), identical observed history/blind actions/real pixels across all 5 arms (`base`, `wall`, `no_wall`, `sham_pos`, `sham_neg`).
   - Primary contrast: fixed latent-only signed shift `Δp_lat = p_lat(wall) − p_lat(no_wall)` and truth-aligned `Brier(conflict) − Brier(agree)`, reported alongside **absolute** `|Δp_wall| − |Δp_sham|`, off-heading shifts `(-6, -2, +2, +6)`, and native 1-step RGB center-cone MSE.
   - **MME:** `Δp_lat ≥ +0.02` (and `rebound_from_h0 ≥ +0.02` for dark re-emergence at `h ∈ {1, 2, 4, 8, 12}`), strictly exceeding equal-norm sham in both signed and absolute 95% CIs, in `≥ 4/5` seeds in both cohorts A and B, with native RGB corroboration distinguishing behavioral carryover from readout-only carryover. Register this protocol in a dedicated manifest before running it on cohorts A/B.
3. **Causal Transformer latent-afterimage & KV provenance confirmatory option (`scripts/benchmark_transformer_mitigation.py`, `scripts/unedited_donor_dark_assay.py`):**
   - Evaluates the 5-seed `transformer-blind` and `transformer-tagged` checkpoints (`runs/transformer-{blind,tagged}-20261208/s<seed>/sequence/step-003000.pt`) on cohorts A and B (`400` worlds each for `dev19`-style matched-history KV mitigation; `200` independent zero-reuse pairs each for `dev20`-style unedited donor-swap dark re-emergence).
   - Primary confirmatory contrasts at `h ∈ {2, 4}`: (a) `standard` dark re-emergence (`Δp_lat ≥ +0.02` & Brier `C−A > 0` synthetic; `r > 0` & opposite-dream `dBrier > 0` unedited) in `≥ 4/5` seeds across both cohorts A and B; (b) `provenance_mask − standard` elimination of synthetic re-emergence (`0/5` positive) AND paired reduction in unedited moving `h=4` `baseBrier` and stationary `h=12` center RGB MSE in `≥ 4/5` seeds across both cohorts.
4. **Deterministic pre-final replay selection rule (no cherry-picking):**
   - Select the showcase recorded episode from Cohort A (`seed 1729` or median-effect seed ranked by direct contrast) as the **unique world whose primary contrast equals the empirical median** (lower median on even `N`, breaking exact ties by smallest `world_seed`) among eligible conflicting-dream worlds in Cohort A. Publish the exact rule, world ID, and cohort aggregate together.

## Revised CPU runtime estimates (measured 8 December 2026 on this host, `OMP_NUM_THREADS=1`)

- **Donor-swap `scripts/dream_assay.py` (`400` worlds × 2 cohorts × 5 seeds × 2 arms = 20 runs):** Development 100-world runs took `239–345s` (`~4.9 min`) single-threaded CPU; scaling to 400 worlds (`probe_worlds=150` constant) is `~11–14 min` per run → `~3.8–4.5 CPU hours` sequentially, or **`~45–60 min` wall-clock** running 5 seeds in parallel.
- **Matched-history (`400` worlds × 20 runs):** 100-world runs took `~82s` in 5-seed parallel batches → `~4.5 min` per 5-seed batch at 400 worlds → **`~18 min` wall-clock** for all 20 runs.
- **Dark re-emergence (`400` worlds × 20 runs):** 100-world runs took `~317s` per 5-seed parallel batch → `~18 min` per 5-seed batch at 400 worlds → **`~72 min` wall-clock** for all 20 runs.
- Reserve additional time for secondary horizons (blind `4` and `30`), report verification, and figure/replay export.

## How to run after owner registration

Verify clean committed code and exact replacement checkpoint digests, then generate the separate replacement freeze manifest (preserving `docs/final_freeze_manifest.json`) and record its printed canonical SHA-256 outside the run outputs before running:

```powershell
$py = ".\.venv-cpu\Scripts\python.exe"
& $py -m scripts.freeze_final --checkpoint-template "runs/replication-20261208/s{seed}/sequence/step-003000.pt" --output docs/replication_freeze_manifest.json
# Record the printed manifest sha256 externally as $lock before executing any cohort A/B run.
foreach ($cohort in 'A','B') {
  $start = if ($cohort -eq 'A') {2000000} else {3000000}
  foreach ($seed in 1729..1733) {
    foreach ($arm in '0','0.9') {
      & $py -m scripts.dream_assay --checkpoint "runs/replication-20261208/s$seed/sequence/step-003000.pt" --out "runs/final-$cohort-$arm-s$seed" --worlds 400 --probe-worlds 150 --blind 12 --dev-base $start --persistence $arm --manifest docs/replication_freeze_manifest.json --lock-sha256 $lock
      if ($LASTEXITCODE) {throw "Assay failed for $cohort $seed $arm"}
    }
  }
}
& $py -m scripts.final_analysis --manifest docs/replication_freeze_manifest.json --lock-sha256 $lock --cohort 'A=runs/final-A-0-s{seed}' --cohort 'B=runs/final-B-0-s{seed}' --pc 'A=runs/final-A-0.9-s{seed}' --pc 'B=runs/final-B-0.9-s{seed}'
```
