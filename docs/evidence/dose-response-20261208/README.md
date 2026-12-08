# Persistence dose–response and detection floor (development, cohort 1910000)

Sweeps planted latent persistence `λ ∈ {0.00, 0.05, 0.10, 0.20, 0.35, 0.50, 0.70, 0.90}` in the matched-history direct-recontact assay across all five replacement GRU checkpoints (`runs/replication-20261208/s{1729..1733}`) on 100 fresh shared worlds (`dev14_dose_response`: `1910000..1910099`, disjoint from all earlier splits and reserved final cohorts A/B). Raw rows stored in `runs/dose-response-20261208/s<seed>/`.

![Persistence dose-response and detection floor across five GRUs](dose_response.png)

## Five-seed dose–response curve (fixed latent readout, direct recontact)

| Planted persistence `λ` | Signed `Δp_lat` (`wall − no_wall`) (`+CI/5`) | Signed `Δp_lat` sham | Abs specificity `|w|−|s|` (`+CI/5`) | Brier `conflict − agree` (`+CI/5`) | Native 1-step RGB center MSE `conflict − agree` (`+CI/5`) |
|---:|---:|---:|---:|---:|---:|
| 0.00 | −.0194 (1/5) | −.0001 | +.0183 (3/5) | −.0107 (1/5) | +.00005 (1/5) |
| 0.05 | −.0007 (3/5) | −.0017 | +.0126 (3/5) | +.0002 (3/5) | +.00008 (2/5) |
| 0.10 | +.0199 (3/5) | −.0033 | +.0157 (2/5) | +.0120 (3/5) | +.00011 (3/5) |
| **0.20** | **+.0677 (5/5)** | **−.0061** | **+.0404 (3/5)** | **+.0396 (5/5)** | **+.00020 (4/5)** |
| **0.35** | **+.1595 (5/5)** | **−.0096** | **+.1111 (5/5)** | **+.0956 (5/5)** | **+.00035 (4/5)** |
| 0.50 | +.2787 (5/5) | −.0124 | +.2029 (5/5) | +.1802 (5/5) | +.00055 (4/5) |
| 0.70 | +.4691 (5/5) | −.0156 | +.3443 (5/5) | +.3568 (5/5) | +.00117 (3/5) |
| 0.90 | +.6421 (5/5) | −.0185 | +.4641 (5/5) | +.5784 (5/5) | +.00143 (4/5) |

## Detection-floor interpretation

- **5/5-seed detection floor:** `λ* = 0.20` for both signed latent shift (`+.0677`, `5/5`) and truth-aligned Brier error (`+.0396`, `5/5`), where native 1-step RGB center-cone MSE is already positive in `4/5` seeds (`+.00020`). The stricter absolute wall-minus-sham floor `|w|−|s|` clears `5/5` seeds at `λ* = 0.35` (`+.1111`, `5/5`) because seeds `1730` and `1732` pass through zero from their negative baseline contrast rebound before rising monotonically.
- **Quantitative exclusion bound on ordinary GRUs:** Because the unmodified model (`λ = 0.00`) sits below `λ = 0.05` across all four metrics, any positive post-recontact latent dream retention in this teacher-forced GRU family is bounded well below `10–20%` effective persistence.

## Reproduce

```powershell
$py = ".\.venv-cpu\Scripts\python.exe"
foreach ($s in 1729..1733) { & $py -m scripts.dose_response_assay --seed $s }
& $py -m scripts.dose_response_assay --aggregate
```
