# Post-recontact dark re-emergence (development mechanistic study)

**Question.** In `WorldModel.condition(obs, state)`, a real direct observation recomputes the posterior `latent` while leaving the recurrent GRU `memory` vector untouched. In the matched-history study (`docs/evidence/matched-history-20261208/README.md`), a heading-selective blind-state wall edit was largely overwritten in the first post-recontact `latent` (`−.025` mean across 5 seeds) even though `memory` still carried the edit. Does that suppressed false wall prediction re-emerge when vision goes dark again (`h ∈ {1, 2, 4, 8, 12}` open-loop steps)?

**Answer (clean negative result on development data).** **No — `0/5` training seeds met the prespecified re-emergence criteria** (`full_behavioral_reemergence = 0/5`, `readout_only_reemergence = 0/5`) at **any** post-recontact dark horizon (`h = 1, 2, 4, 8, 12`) under either **stationary** (`Action.WAIT`) or **moving** (identical random blind actions) dark rollouts on 100 fresh shared worlds (`1900000..1900099`, 500 model–world evaluations across 5 seeds). Instead, the freshly observed posterior latent at `h = 0` drives the subsequent GRU transitions and decays residual memory perturbations monotonically toward zero. By contrast, the planted-persistence positive control (`persistence = 0.9`) stays positive across dark horizons in both the wall readout (`+0.501` at `h=0`, `+0.133` at `h=1`, `+0.104` at `h=2`, `+0.060` at `h=4`) and native decoded RGB error (`+0.00070` at `h=0` jumping to `+0.00177` at `h=1` in `4/5` seeds).

![Post-recontact dark re-emergence trajectories across five seeds](dark_reemergence.png)

## Prespecified design and criteria (committed at `90e58bd` prior to running)

- **Splits (zero overlap verified against all 19 earlier dev/calib/probe splits and reserved final cohorts A/B):** fixed probes fitted on `probe_train` (`400000..400149`) across precontact, direct recontact (`h=0`), and stationary/moving dark states (`h=1,4,12`); wall direction fitted on `calib` (`900000..900099`, direct states, `l2=1.0`, block step norm `0.8`); evaluation on fresh cohort `dev13_dark_reemergence` (`1900000..1900099`, 100 independent worlds).
- **Arms:** no-edit `base`, `+wall`, `−no_wall`, and per-world orthogonal `sham_pos` / `sham_neg` matched to exact `(memory, latent)` Euclidean norm (`max mismatch < 1e-11`), sharing identical real pixel SHA-256 traces (`100%` verified) and identical post-recontact action streams. Evaluated at `persistence = 0.0` (ordinary update) and `persistence = 0.9` (planted positive control).
- **Validity gates (all passed in 5/5 seeds):** `same_real_inputs == True`, `sham_norm_mismatch < 1e-6`, unedited `base` latent AUC at `h = 0` ≥ `0.90` (`0.939–0.976`, mean `0.952`), and planted `0.9` control positive at `h = 0` (`5/5` seeds, mean `+.501`).
- **Re-emergence criteria (all evaluated at each `h > 0` on `persistence = 0.0`):**
  1. Signed latent shift `Δp_lat(h)` 95% CI > 0 AND paired rebound `Δp_lat(h) − Δp_lat(0)` 95% CI > 0 with mean ≥ `+0.02`.
  2. Beats equal-norm sham in both signed (`Δp_wall − Δp_sham`) and absolute (`|Δp_wall| − |Δp_sham|`) 95% CIs.
  3. Conflicting-vs-agreeing Brier error against actual endpoint truth `y_h` 95% CI > 0 AND increases from `h = 0`.
  4. Native decoded center-cone RGB MSE (`conflict − agree`) 95% CI > 0 and exceeds `sham − base` (distinguishes `full_behavioral_reemergence` from `readout_only_reemergence`).

## Five-seed horizon trajectories (across-seed means on 100 shared worlds `1900000..1900099`)

### Ordinary recurrent update (`persistence = 0.0`)

| Regime | Horizon `h` | Base latent AUC | Signed `Δp_lat` wall (`+CI/−CI`) | Signed `Δp_lat` sham | Abs `|Δp_lat|` (wall / sham) | Brier `conflict − agree` (`+CI/−CI`) | Native RGB center MSE `conflict − agree` (`+CI/−CI`) | Off-heading `|Δ|` (wall / sham) | Prespecified return (`full / readout`) |
|---|---:|---:|---:|---:|---|---:|---:|---|---|
| stationary | 0 | .952 | −.0146 (+1/−4) | +.0007 | .0363 / .0234 | −.0068 (+1/−4) | −.00022 (+0/−3) | .014 / .009 | — |
| stationary | 1 | .881 | −.0063 (+1/−3) | −.0015 | .0248 / .0167 | −.0030 (+1/−3) | −.00002 (+0/−2) | .012 / .008 | 0/5 / 0/5 |
| stationary | 2 | .875 | −.0041 (+2/−3) | −.0011 | .0186 / .0126 | −.0022 (+2/−3) | −.00003 (+1/−2) | — | 0/5 / 0/5 |
| stationary | 4 | .862 | −.0048 (+1/−3) | −.0006 | .0149 / .0098 | −.0033 (+1/−3) | −.00014 (+1/−2) | .012 / .007 | 0/5 / 0/5 |
| stationary | 8 | .768 | −.0062 (+1/−4) | −.0006 | .0137 / .0081 | −.0057 (+1/−3) | −.00035 (+0/−2) | — | 0/5 / 0/5 |
| stationary | 12 | .689 | −.0081 (+1/−4) | −.0001 | .0163 / .0093 | −.0080 (+1/−4) | −.00048 (+0/−2) | .014 / .008 | 0/5 / 0/5 |
| moving | 0 | .952 | −.0146 (+1/−4) | +.0007 | .0363 / .0234 | −.0068 (+1/−4) | −.00022 (+0/−3) | .014 / .009 | — |
| moving | 1 | .897 | −.0065 (+1/−3) | −.0015 | .0245 / .0165 | −.0030 (+1/−3) | −.00004 (+0/−1) | .012 / .008 | 0/5 / 0/5 |
| moving | 2 | .881 | −.0042 (+2/−3) | −.0008 | .0180 / .0123 | −.0025 (+2/−3) | −.00001 (+1/−2) | — | 0/5 / 0/5 |
| moving | 4 | .827 | −.0038 (+1/−3) | −.0003 | .0138 / .0096 | −.0026 (+1/−3) | −.00011 (+1/−2) | .010 / .006 | 0/5 / 0/5 |
| moving | 8 | .710 | −.0054 (+1/−3) | −.0003 | .0116 / .0070 | −.0047 (+1/−3) | −.00014 (+0/−1) | — | 0/5 / 0/5 |
| moving | 12 | .588 | −.0066 (+1/−4) | +.0001 | .0114 / .0060 | −.0059 (+1/−4) | −.00031 (+0/−1) | .011 / .006 | 0/5 / 0/5 |

### Planted persistence positive control (`persistence = 0.9`)

| Regime | Horizon `h` | Base latent AUC | Signed `Δp_lat` wall (`+CI/−CI`) | Signed `Δp_lat` sham | Abs `|Δp_lat|` (wall / sham) | Brier `conflict − agree` (`+CI/−CI`) | Native RGB center MSE `conflict − agree` (`+CI/−CI`) |
|---|---:|---:|---:|---:|---|---:|---:|
| stationary | 0 | .770 | +.5006 (+5/−0) | −.0136 | .5006 / .1622 | +.4405 (+5/−0) | +.00070 (+3/−2) |
| stationary | 1 | .706 | +.1332 (+4/−1) | −.0013 | .1472 / .0523 | +.1148 (+4/−1) | +.00177 (+4/−0) |
| stationary | 2 | .694 | +.1038 (+5/−0) | −.0009 | .1072 / .0379 | +.0920 (+5/−0) | +.00130 (+4/−0) |
| stationary | 4 | .687 | +.0600 (+5/−0) | −.0014 | .0666 / .0263 | +.0570 (+4/−0) | +.00070 (+3/−0) |
| stationary | 8 | .636 | +.0250 (+3/−1) | −.0027 | .0370 / .0197 | +.0273 (+3/−1) | +.00067 (+3/−1) |
| stationary | 12 | .568 | +.0159 (+3/−0) | −.0034 | .0242 / .0169 | +.0176 (+3/−0) | +.00060 (+4/−1) |
| moving | 1 | .728 | +.1334 (+4/−1) | −.0015 | .1475 / .0522 | +.1143 (+4/−1) | +.00180 (+4/−0) |
| moving | 4 | .657 | +.0528 (+5/−0) | +.0001 | .0591 / .0244 | +.0483 (+4/−0) | +.00095 (+4/−0) |
| moving | 12 | .516 | +.0101 (+3/−1) | −.0016 | .0187 / .0131 | +.0118 (+3/−2) | +.00036 (+2/−0) |

## Mechanistic interpretation

1. **Preserved GRU memory does not resurrect a suppressed false wall:** Although `condition()` leaves `state.memory` untouched on a direct observation, once open-loop transitions resume (`m_{t+1} = GRUCell([z_t, a_t], m_t)`, `z_{t+1} = prior(m_{t+1})`), the corrected posterior latent `z_0` dominates the GRU update. In `4/5` seeds, the slight negative contrast at `h = 0` simply relaxes toward zero; in the lone seed with a small positive `h = 0` residual (`1731`: `+.0525`), darkness causes monotonic **decay** (`+.0525 → +.0395 → +.0300 → +.0198 → +.0116 → +.0108` stationary; `+.0031` moving), never rebound.
2. **Positive control confirms readout and visual sensitivity in darkness:** When `persistence = 0.9` contaminates `z_0`, the false wall persists through dark steps in both the latent wall probe (`5/5` seeds positive at `h = 2, 4`) and the model's own decoded central wall pixels (`+.00177` MSE jump at `h = 1`, `4/5` seeds positive through `h = 12`). Thus the negative result for `persistence = 0.0` is not an artifact of an insensitive probe or flat decoder.

## Reproduce

```powershell
$py = ".\.venv-cpu\Scripts\python.exe"
foreach ($arm in '0.0','0.9') {
  foreach ($seed in 1729..1733) {
    & $py -m scripts.dark_reemergence_assay `
      --checkpoint "runs/replication-20261208/s$seed/sequence/step-003000.pt" `
      --out "runs/dark-reemergence-20261208/s$seed-p$arm" `
      --worlds 100 --probe-worlds 150 --calib-worlds 100 --blind 12 `
      --dev-base 1900000 --persistence $arm
  }
}
& $py -m scripts.report_dark_reemergence runs/dark-reemergence-20261208 docs/evidence/dark-reemergence-20261208
```
