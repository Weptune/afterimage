# Executed-Action Closed-Loop Simulator Navigation (`dev24_executed_nav`)

Closed-loop dark navigation where every chosen action (`Action.RIGHT` if `p_wall >= 0.5` else `Action.FORWARD`)
is executed directly in the raycaster simulator (`world.advance(act)`) for `T_exec = 20` dark steps
(`20 × 0.15 = 3.00` cells = `NEAR`) after `B = 12` blind steps and `R = 1` real sensory recontact frame.

- **Cohort:** `dev24_executed_nav` (`1992000..1992199`, `100` disjoint paired worlds per seed × 5 seeds `1729–1733`).
- **Physical collision definition:** executed `Action.FORWARD` whose simulator Euclidean displacement is `< 0.15 - 1e-6` (blocked by a wall cell in `world.grid`).
- **Open-corridor passage:** on open starts (`truth_0 == 0`), zero collisions and forward progress along initial heading `>= 1.5` cells.
- **Net navigation success:** collision-free on wall starts (`truth_0 == 1`) AND open-corridor passage on open starts (`truth_0 == 0`).
- **Per-episode replay traces:** saved under `runs/executed-nav-20261209/<model>/s<seed>/episodes.jsonl`.

![Executed-action navigation summary](executed_navigation.png)

## Degenerate Controls (`n = 100` worlds; 57 open starts, 43 wall starts)

| Policy | Collision (all) | Collision (wall starts) | Open passage | Unnecessary turns | Net success |
|---|---:|---:|---:|---:|---:|
| `always_turn` | 0.0% | 0.0% | 0.0% | 11.9 | 43.0% |
| `always_forward` | 44.0% | 97.7% | 96.5% | 0.0 | 56.0% |

## 5-Seed Closed-Loop Results — Latent Readout Policy

### All 100 Paired Worlds (`n = 100 / seed`, `500` total)

| Model / Policy | Collision own -> donor (pos CI) | Open passage own -> donor (neg CI) | Unnec. turns own -> donor | Fwd progress own -> donor | Net success own -> donor (neg CI) |
|---|---:|---:|---:|---:|---:|
| Ordinary Transformer | 9.0% -> 15.8% (1/5) | 89.8% -> 74.4% (4/5) | 1.90 -> 2.05 | +1.76 -> +1.70 | 88.0% -> 75.2% (4/5) |
| Tagged + Redark | 9.8% -> 13.6% (1/5) | 88.8% -> 80.4% (0/5) | 2.48 -> 2.00 | +1.75 -> +1.77 | 86.8% -> 79.2% (2/5) |
| Native L0-Gate | 8.2% -> 6.4% (0/5) | 93.7% -> 94.0% (0/5) | 2.30 -> 2.45 | +2.06 -> +1.98 | 90.4% -> 91.8% (0/5) |
| L0-Flush (inference) | 10.2% -> 8.0% (0/5) | 89.5% -> 86.3% (1/5) | 1.77 -> 2.12 | +1.88 -> +1.73 | 86.8% -> 85.4% (0/5) |
| KV-Flush (inference) | 13.8% -> 11.8% (0/5) | 89.8% -> 86.3% (0/5) | 1.33 -> 1.69 | +2.12 -> +1.96 | 83.4% -> 82.0% (0/5) |
| Blind-GRU | 3.8% -> 4.2% (0/5) | 69.5% -> 68.1% (0/5) | 3.58 -> 3.52 | +1.03 -> +1.00 | 80.8% -> 78.8% (1/5) |

### Conflicting-Donor Subset (`opp_dream`: donor predicted opposite wall before recontact)

| Model / Policy | Mean `n/seed` (`per-seed`) | Collision own -> donor (pos CI) | Wall-start collision | Open passage own -> donor (neg CI) | Net success own -> donor (neg CI) |
|---|---:|---:|---:|---:|---:|
| Ordinary Transformer | 52.2 (52,54,48,55,52) | 8.7% -> 20.3% (2/5) | 15.0% -> 28.0% (1/5) | 94.2% -> 55.3% (5/5) | 89.3% -> 64.1% (5/5) |
| Tagged + Redark | 51.0 (53,54,47,48,53) | 10.1% -> 21.2% (2/5) | 17.4% -> 31.0% (1/5) | 95.1% -> 66.1% (4/5) | 88.4% -> 67.7% (3/5) |
| Native L0-Gate | 51.2 (53,51,50,52,50) | 8.2% -> 9.0% (0/5) | 14.3% -> 14.4% (0/5) | 96.8% -> 94.2% (0/5) | 91.0% -> 89.8% (0/5) |
| L0-Flush (inference) | 52.2 (52,54,48,55,52) | 6.8% -> 8.2% (0/5) | 12.3% -> 15.2% (0/5) | 92.3% -> 96.6% (0/5) | 90.0% -> 90.2% (0/5) |
| KV-Flush (inference) | 52.2 (52,54,48,55,52) | 13.3% -> 12.0% (0/5) | 23.5% -> 21.1% (0/5) | 92.2% -> 94.9% (0/5) | 83.9% -> 86.3% (0/5) |
| Blind-GRU | 47.6 (45,46,49,49,49) | 5.5% -> 6.8% (0/5) | 4.3% -> 7.5% (0/5) | 77.1% -> 78.4% (0/5) | 88.2% -> 86.6% (0/5) |

### Probe-Free Pixel Policy — Conflicting-Donor Subset

| Model / Policy | Collision own -> donor (pos CI) | Open passage own -> donor (neg CI) | Net success own -> donor (neg CI) |
|---|---:|---:|---:|
| Ordinary Transformer | 24.6% -> 37.6% (3/5) | 97.6% -> 72.4% (4/5) | 75.0% -> 53.6% (5/5) |
| Tagged + Redark | 21.8% -> 38.4% (4/5) | 96.7% -> 81.6% (1/5) | 77.5% -> 54.7% (4/5) |
| Native L0-Gate | 19.2% -> 12.5% (0/5) | 98.5% -> 97.7% (0/5) | 80.8% -> 87.1% (0/5) |
| L0-Flush (inference) | 13.4% -> 9.5% (0/5) | 95.8% -> 96.7% (0/5) | 85.5% -> 88.9% (0/5) |
| KV-Flush (inference) | 16.3% -> 12.5% (0/5) | 95.8% -> 96.7% (0/5) | 82.1% -> 86.2% (0/5) |
| Blind-GRU | 7.3% -> 8.7% (0/5) | 83.5% -> 85.8% (0/5) | 86.8% -> 86.3% (0/5) |

## Reproduction

```powershell
$env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'
& .\.venv-cpu\Scripts\python.exe -m scripts.executed_navigation_assay
& .\.venv-cpu\Scripts\python.exe -m scripts.report_executed_nav
```
