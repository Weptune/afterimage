# Natural Own-History Error Recurrence Funnel (`dev25_natural_recurrence`)

Pure own-history evaluation (zero donor swap, zero synthetic state edit) on `500` fresh unique worlds
per seed (`1993000..1993499`, `2,500` model-world trials per 5-seed family).

Each model observes `4` steps, drifts blind for `12` steps, receives its own real frame (`R = 1`), and
then loses vision again for two parallel branches: stationary dark rollout (`h = 1..12`, measuring the
return of the model's own corrected error) and closed-loop executed navigation (`T_exec = 20`). Because
those two replays branch in parallel from `r0`, `Recurred + exec fail` measures **co-occurrence**
between stationary recurrence and moving navigation failure, while the `dev24` donor intervention
supplies separate causal evidence.

![Natural recurrence funnel](natural_recurrence.png)

## Full Pooled Funnel (5 seeds × 500 worlds = 2,500 trials per family)

| Model / Policy | Tested | Initial error | Corrected at `r0` | Recurred (`h<=8`) | Cond. rec (`h<=8`) | Uncond. rec (`h<=8`) | Recurred (`h<=12`) | Action flipped | Recurred + exec fail |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Ordinary Transformer | 2500 | 782 (31.3%) | 620 (79.3%) | 532 | 85.8% | 21.28% | 533 (86.0%) | 510 (20.40%) | 193 (7.72%) |
| Tagged + Redark | 2500 | 762 (30.5%) | 616 (80.8%) | 415 | 67.4% | 16.60% | 419 (68.0%) | 426 (17.04%) | 118 (4.72%) |
| Native L0-Gate | 2500 | 780 (31.2%) | 643 (82.4%) | 117 | 18.2% | 4.68% | 140 (21.8%) | 311 (12.44%) | 23 (0.92%) |
| L0-Flush (inference) | 2500 | 782 (31.3%) | 620 (79.3%) | 99 | 16.0% | 3.96% | 122 (19.7%) | 328 (13.12%) | 33 (1.32%) |
| KV-Flush (inference) | 2500 | 782 (31.3%) | 620 (79.3%) | 151 | 24.4% | 6.04% | 158 (25.5%) | 337 (13.48%) | 47 (1.88%) |
| Blind-GRU | 2500 | 782 (31.3%) | 628 (80.3%) | 246 | 39.2% | 9.84% | 300 (47.8%) | 506 (20.24%) | 64 (2.56%) |

## Secondary Readouts & Unconditional All-Worlds Quality (5-seed means)

| Model / Policy | Pixel cond. rec (`h<=8`) | Pixel uncond. rec (`h<=8`) | All-worlds dark err `h=4` | All-worlds exec collision | All-worlds exec net success |
|---|---:|---:|---:|---:|---:|
| Ordinary Transformer | 83.7% | 14.44% | 29.6% | 12.4% | 80.7% |
| Tagged + Redark | 69.1% | 10.92% | 24.2% | 10.1% | 83.6% |
| Native L0-Gate | 14.7% | 2.28% | 12.3% | 7.9% | 89.4% |
| L0-Flush (inference) | 12.0% | 2.08% | 16.9% | 8.7% | 85.2% |
| KV-Flush (inference) | 23.2% | 4.00% | 18.6% | 11.1% | 80.9% |
| Blind-GRU | 29.0% | 4.92% | 17.7% | 5.5% | 78.0% |

## Paired Common-World Comparisons (`B minus A`, 5 seeds × 500 identical worlds)

| Comparison (`B - A`) | Δ Uncond. rec `h<=8` (negCI / posCI) | Common corrected `n` | Common-corr rec `A -> B` (negCI) | Δ All-worlds dark err `h=4` | Δ All-worlds exec net success |
|---|---:|---:|---:|---:|---:|
| `transformer-l0gate` − `transformer-tagged-redark` | -11.92 pp (5/5, 0/5) | 446 | 68.9% -> 14.7% (5/5) | -11.92 pp | +5.88 pp |
| `transformer-l0gate` − `transformer-blind` | -16.60 pp (5/5, 0/5) | 422 | 90.2% -> 16.4% (5/5) | -17.36 pp | +8.76 pp |
| `transformer-blind-l0_flush` − `transformer-blind` | -17.32 pp (5/5, 0/5) | 620 | 85.8% -> 15.9% (5/5) | -12.76 pp | +4.52 pp |
| `transformer-blind-kv_flush` − `transformer-blind` | -15.24 pp (5/5, 0/5) | 620 | 85.8% -> 24.2% (5/5) | -11.04 pp | +0.20 pp |
| `transformer-tagged-redark` − `transformer-blind` | -4.68 pp (4/5, 0/5) | 392 | 89.2% -> 73.7% (4/5) | -5.44 pp | +2.88 pp |

## Reproduction

```powershell
$env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'
& .\.venv-cpu\Scripts\python.exe -m scripts.natural_recurrence_assay --aggregate-pairs
& .\.venv-cpu\Scripts\python.exe -m scripts.report_natural_recurrence
```
