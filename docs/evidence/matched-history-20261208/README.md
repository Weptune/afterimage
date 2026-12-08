# Matched-history blind-state wall intervention (development)

Both arms share the exact same recipient world, five initial real observations, 12 blind actions, and real recontact pixels (verified by per-step SHA-256 hash across all 5 arms on every row). A regularized logistic wall direction fitted solely on the disjoint calibration split (`900000..900099`, direct post-observation states) is added (`+wall`) or subtracted (`−no_wall`) from the blind-end `(memory, latent)` state with fixed block step norm `0.8`, paired with a per-world orthogonal sham edit matched to exact Euclidean `(memory, latent)` norm (`max mismatch < 1e-11`). One fixed full-state probe (`common`) and one fixed latent-only probe (`latent`, immune to `condition()` memory passthrough) are fitted on disjoint probe-training worlds (`400000..400149`) and applied identically across all arms before and after recontact on **100 shared independent development worlds** (`1800000..1800099`, zero donor reuse; 500 model–world evaluations total across 5 training seeds).

> **Preserved failed pilot:** `runs/matched-history-20261208/s1729-p{0,0.9}` (cohort `1700000..1700099`, logged as `dev10_matched_proto` in `scripts/freeze_final.py`) used unregularized difference-of-means in 176-dim state space and a single fixed random sham across all 100 worlds. That sham moved the precontact readout by `−0.143` (identical in magnitude to the `+0.143` wall edit) and moved post-direct latent by `−0.081` (larger than `+0.061` for wall), revealing that raw difference-of-means on 100 worlds was dominated by finite-sample noise and a single sham direction introduced systematic bias. Both pilot directories remain intact on disk.

![Matched-history wall intervention across five seeds](matched_history.png)

## Five-seed summary (fixed latent readout, 100 shared worlds `1800000..1800099`)

All 10 manifests, checkpoint SHA-256 digests (matching `docs/evidence/dream-replication-20261208/summary.json`), unique world-ID sets, pixel-hash traces, and sham norms (`< 1e-11`) were verified by `scripts/report_matched_history.py`.

### Ordinary recurrent update (`persistence = 0.0`)

| Seed | Eligible (`Δp_pre ≥ 0.10`) | Off-heading `|Δ|` (wall / sham, ratio) | Base calibration pre → post direct (AUC / ECE) | Precontact `Δp_lat` (`wall − no_wall`) | Direct signed `Δp_lat` (wall / sham) | Direct abs `|Δp_lat|` (wall / sham / `|w|−|s|` `[95% CI]`) | Direct Brier `conflict − agree` `[95% CI]` | Native 1-step RGB center MSE `conflict − agree` (none → direct) |
|---:|---:|---|---:|---:|---|---|---:|---|
| 1729 | 100/100 | .032 / .034 (17.4×) | .660/.094 → .957/.103 | +.701 | −.020 / +.007 | .022 / .026 / −.004 [−.010, +.001] | −.012 [−.016, −.008] | +.00015 → −.00001 |
| 1730 | 100/100 | .123 / .044 (3.6×) | .699/.104 → .974/.111 | +.690 | −.082 / +.001 | .082 / .032 / +.050 [+.038, +.061] | −.052 [−.068, −.038] | +.00098 → +.00008 |
| **1731** | **100/100** | **.037 / .024 (11.9×)** | **.499/.139 → .973/.123** | **+.786** | **+.052 / −.001** | **.052 / .020 / +.032 [+.024, +.040]** | **+.037 [+.027, +.048]** | **+.00026 → +.00051** |
| **1732** | **81/100** | **.085 / .028 (1.4×)** | **.667/.130 → .964/.103** | **+.601** | **−.061 / +.001** | **.061 / .034 / +.026 [+.017, +.036]** | **−.039 [−.052, −.027]** | **+.00105 → −.00021** |
| 1733 | 100/100 | .091 / .028 (4.6×) | .492/.129 → .980/.102 | +.724 | −.013 / +.002 | .015 / .014 / +.001 [−.003, +.005] | −.006 [−.010, −.003] | +.00314 → +.00004 |
| **Mean** | **481/500 model–world evals on 100 shared worlds** | **.073 / .032 (7.8×)** | — | **+.701** | **−.025 (1/5 > 0) / +.002 (0/5)** | **.046 / .025 / +.021 (3/5 > 0)** | **−.014 (1/5 > 0)** | **+.00112 → +.00008** |

### Planted persistence positive control (`persistence = 0.9`)

| Seed | Direct signed `Δp_lat` (wall / sham) | Direct abs `|Δp_lat|` (wall / sham / `|w|−|s|` `[95% CI]`) | Direct Brier `conflict − agree` `[95% CI]` | Direct Brier `conflict − base` / `agree − base` | Native 1-step RGB center MSE `conflict − agree` (direct / sham−base) |
|---:|---|---|---:|---|---|
| 1729 | +.646 / +.017 | .646 / .208 / +.438 [+.407, +.467] | +.589 [+.566, +.613] | +.417 / −.172 | +.00030 / −.00014 |
| 1730 | +.623 / −.032 | .623 / .179 / +.445 [+.416, +.473] | +.546 [+.511, +.581] | +.387 / −.158 | +.00077 / +.00007 |
| 1731 | +.744 / +.039 | .744 / .209 / +.535 [+.504, +.565] | +.713 [+.686, +.739] | +.504 / −.209 | +.00048 / −.00019 |
| 1732 | +.538 / +.024 | .538 / .171 / +.368 [+.342, +.393] | +.486 [+.463, +.509] | +.317 / −.169 | +.00099 / −.00006 |
| 1733 | +.674 / +.019 | .674 / .152 / +.522 [+.500, +.543] | +.634 [+.607, +.660] | +.441 / −.192 | +.00266 / −.00001 |
| **Mean** | **+.645 (5/5 > 0) / +.013 (0/5)** | **.645 / .184 / +.461 (5/5 > 0)** | **+.594 (5/5 > 0)** | **+.413 / −.180** | **+.00104 (2/5 > 0) / −.00007** |

## Interpretation and paper-critical caveats

1. **Signed sham near zero conceals nonzero individual perturbations:** Under planted persistence (`0.9`), signed sham averaged `+.013` (`0/5` nonzero), yet individual equal-norm shams produced mean absolute latent shifts of `0.152–0.209` (`0.184` mean). Even under ordinary updates (`0.0`), mean absolute sham shift was `0.014–0.034` (`0.025` mean). Reporting `|Δp|` alongside signed `Δp` is mandatory: under `p = 0.0`, seeds `1729` (`|w|−|s| = −.004`) and `1733` (`+.001`) are indistinguishable from equal-norm sham in magnitude, while `1730` (`−.082`) and `1732` (`−.061`) exceed sham magnitude **in the opposite (rebound/negative) direction**.
2. **Paper-critical case — seed `1731`:** Seed `1731`'s unedited precontact latent readout was at chance (`AUC = .499`), yet the wall edit shifted that readout by `+.786` precontact and left `+.052` post-direct (`|w|−|s| = +.032`, Brier `conflict − agree = +.037`). Moving a linear probe score demonstrates that the intervention steers the readout, not that the unedited model naturally represented a usable wall belief at blind end. Independent behavioral evidence from the native 1-step RGB forecast shows only a small precontact center-cone MSE difference (`+.00026` at `none`, compared to `+.00314` in `1733`) and `+.00051` after direct recontact (`1/5` positive CIs across seeds).
3. **Weak-selectivity stratification — seed `1732`:** Seed `1732` had the weakest precontact heading selectivity (`1.4×`: common target `|Δ| = .123` vs off-heading `.085`) and `81/100` eligible worlds (`19` ineligible; excluding `1732`, the other four seeds had `400/400` eligible model–world evaluations and `3.6×–17.4×` selectivity). Stratifying `1732` into eligible (`n=81`) vs ineligible (`n=19`) leaves the ordinary direct latent conclusion unchanged (`−.061` overall; negative in both strata).
4. **No reliable positive carryover in ordinary updates; full memory-vs-latent dissociation:** After direct recontact (`0.0`), freshly observed `latent` averages `−.025` (`1/5` positive), and after partial recontact (`15°`, which steps `memory` through the GRUCell), `latent` averages `−.024` (`0/5` positive, `4/5` negative). Native 1-step RGB center-cone MSE collapses from `+.00112` (`none`) to `+.00008` (`direct`, >92% drop), whereas planted persistence retains `+.00104`. Because `WorldModel.condition()` preserves `state.memory` unchanged on a direct observation, reading `concat(memory, latent)` (`common`) still sees `+.045` (`3/5` positive, `2/5` negative) — motivating our next mechanistic test of whether the preserved memory edit re-emerges when vision goes dark again.

## Reproduce

```powershell
$py = ".\.venv-cpu\Scripts\python.exe"
foreach ($arm in '0.0','0.9') {
  foreach ($seed in 1729..1733) {
    & $py -m scripts.matched_history_assay `
      --checkpoint "runs/replication-20261208/s$seed/sequence/step-003000.pt" `
      --out "runs/matched-history-v2-20261208/s$seed-p$arm" `
      --worlds 100 --probe-worlds 150 --calib-worlds 100 --blind 12 `
      --dev-base 1800000 --persistence $arm
  }
}
& $py -m scripts.report_matched_history runs/matched-history-v2-20261208 docs/evidence/matched-history-20261208
```
