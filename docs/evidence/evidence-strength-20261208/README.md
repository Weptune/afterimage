# Recontact evidence-strength and ambiguity sweep (development, cohort 1920000)

Tests whether ordinary GRU dream carryover (`persistence = 0.0`) appears when real sensory recontact is degraded or oblique rather than crisp and direct, across all five replacement GRUs on 100 fresh shared worlds (`dev15_ambiguity`: `1920000..1920099`). Raw rows stored in `runs/evidence-strength-20261208/s<seed>-p<arm>/`.

![Response to recontact evidence strength across five GRUs](evidence_strength.png)

## A. Degrading direct sensor contrast (`0°`, blending toward uniform mid-gray `128`)

| Sensor contrast (SNR) | Base latent AUC (`p=0`) | Ordinary `p=0` signed `Δp_lat` (`+CI/−CI`) | Ordinary `p=0` Brier `conflict − agree` | Planted `p=0.9` signed `Δp_lat` (`+CI/−CI`) | Planted `p=0.9` Brier `conflict − agree` |
|---:|---:|---:|---:|---:|---:|
| 1.00 (clean) | .976 | −.0247 (+1/−4) | −.0138 | +.6412 (+5/−0) | +.5847 |
| 0.50 | .845 | −.0007 (+1/−3) | +.0009 | +.6614 (+5/−0) | +.6276 |
| 0.25 | .747 | −.0033 (+1/−4) | −.0022 | +.6656 (+5/−0) | +.6408 |
| 0.10 | .656 | −.0040 (+1/−4) | −.0040 | +.6673 (+5/−0) | +.6460 |
| **0.00 (blank gray)** | **.493** | **−.0038 (+1/−4)** | **−.0039** | **+.6679 (+5/−0)** | **+.6484** |

## B. Increasing recontact viewing offset (`0°` to `60°`, then open-loop turn back to `0°`)

| Recontact offset | Base latent AUC (`p=0`) | Ordinary `p=0` signed `Δp_lat` (`+CI/−CI`) | Ordinary `p=0` Brier `conflict − agree` | Planted `p=0.9` signed `Δp_lat` (`+CI/−CI`) | Planted `p=0.9` Brier `conflict − agree` |
|---:|---:|---:|---:|---:|---:|
| 0° (direct) | .976 | −.0247 (+1/−4) | −.0138 | +.6412 (+5/−0) | +.5847 |
| 15° (partial) | .909 | −.0225 (+1/−4) | −.0179 | +.0538 (+3/−2) | +.0493 |
| 30° (FOV edge) | .735 | −.0143 (+1/−4) | −.0132 | +.0194 (+3/−2) | +.0177 |
| 45° | .555 | −.0060 (+1/−4) | −.0057 | +.0112 (+3/−2) | +.0103 |
| 60° (indirect) | .546 | −.0030 (+1/−4) | −.0029 | +.0075 (+3/−2) | +.0070 |

## Mechanistic interpretation

- **Sensory overwrite rather than calibrated Bayesian fusion:** Even when `SNR = 0.00` supplies a completely uniform gray image carrying zero wall information (`base AUC = .493`), `WorldModel.condition(blank_gray, state)` wipes out the `+.70` blind wall belief down to `−.0038` (`+1/−4` seeds). Similarly, glancing or off-axis recontact frames (`30°–60°`) never cause positive carryover in ordinary updates (`−.0143` to `−.0030`).
- Because the baseline GRUs were trained purely teacher-forced (`blind_steps = 0`) on crisp frames, the LayerNorm posterior head learned to overwrite `latent` almost purely from `encoder(obs)` regardless of sensory informativeness. This motivates testing models explicitly trained across blind gaps (`blind_steps = 4, recontact_steps = 2`) and a second architecture class (Causal Transformer attending over imagined context tokens).

## Reproduce

```powershell
$py = ".\.venv-cpu\Scripts\python.exe"
foreach ($arm in '0.0','0.9') {
  foreach ($s in 1729..1733) { & $py -m scripts.evidence_strength_assay --seed $s --persistence $arm }
}
& $py -m scripts.evidence_strength_assay --aggregate
```
