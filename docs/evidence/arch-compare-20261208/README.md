# Cross-Architecture Comparison: Recurrent vs. Causal Transformer World Models [DEV]

All results below are from **development cohorts only** (`1600000+` through `dev23=1991000+`), verified 100% map-fingerprint disjoint from reserved final cohorts A (`2000000+`) and B (`3000000+`). For closed-loop executed simulator collisions, natural own-history recurrence, and the native Layer-0 gate audit, see the companion evidence directories:
- [Executed-Action Closed-Loop Simulator Navigation (`dev24`)](../executed-nav-20261209/README.md)
- [Natural Own-History Error Recurrence Funnel (`dev25`)](../natural-recurrence-20261209/README.md)
- [Audit of Native First-Layer Gate (`dev26`)](../gate-audit-20261209/README.md)

All Transformer provenance, attention-mass, ablation, and blind-gap scaling tables below use the exact **5-token observed prefix boundary** (`OBSERVED_PREFIX_TOKENS = 5`).

## 1. Unedited Donor-Swap Dark Re-emergence (Zero Synthetic Edits, `dev20`, 100 Disjoint Pairs)

| Family / Policy | Stat `h=0` `r` / `transfer` | Stat `h=2` `r` / `transfer` | Stat `h=2` Opp-Dream `dBrier` | Stat `h=4` `r` / `transfer` | Stat `h=4` Opp-Dream `dBrier` | Stat `h=8` `r` / Opp-Dream `dBrier` |
|---|---:|---:|---:|---:|---:|---:|
| `gru-baseline` | -0.189 / -0.0172 (0/5) | -0.344 / -0.0195 (0/5) | -0.0227 (1/5) | -0.435 / -0.0290 (0/5) | -0.0282 (1/5) | -0.390 / -0.0262 (0/5) |
| `blind-gru` | -0.440 / -0.0526 (0/5) | -0.331 / -0.0204 (0/5) | -0.0077 (0/5) | -0.287 / -0.0156 (0/5) | -0.0025 (0/5) | -0.174 / +0.0068 (0/5) |
| `transformer-blind` | -0.267 / -0.0376 (0/5) | +0.874 / +0.2116 (5/5) | +0.2618 (5/5) | +0.857 / +0.1990 (5/5) | +0.2354 (5/5) | +0.814 / +0.1926 (5/5) |
| `transformer-tagged` | -0.195 / -0.0345 (0/5) | +0.894 / +0.2165 (5/5) | +0.2640 (5/5) | +0.870 / +0.2068 (5/5) | +0.2671 (5/5) | +0.825 / +0.2226 (5/5) |
| `transformer-tagged-redark` | -0.442 / -0.0466 (0/5) | +0.754 / +0.1750 (5/5) | +0.2062 (5/5) | +0.681 / +0.1531 (5/5) | +0.2238 (5/5) | +0.509 / +0.1468 (5/5) |
| `transformer-l0gate` | -0.296 / -0.0426 (0/5) | -0.132 / -0.0189 (0/5) | +0.0004 (0/5) | -0.128 / -0.0171 (0/5) | +0.0004 (0/5) | -0.139 / -0.0060 (0/5) |
| `transformer-blind-provenance_mask` | -0.267 / -0.0376 (0/5) | +0.601 / +0.1609 (5/5) | +0.1730 (5/5) | +0.372 / +0.0744 (4/5) | +0.1292 (5/5) | -0.262 / +0.0039 (0/5) |
| `transformer-blind-kv_flush` | -0.267 / -0.0376 (0/5) | -0.555 / -0.0876 (0/5) | -0.0501 (0/5) | -0.507 / -0.0870 (0/5) | -0.0512 (0/5) | -0.487 / -0.0636 (0/5) |

## 2. Inference-Time KV Provenance Policies (`dev19`, 5-Token Boundary, 100 Worlds, 5 Seeds)

| Model & Policy | Stat `h=4` Adv. Shift | Stat `h=4` Brier `C-A` | Stat `h=4` Unedited AUC / Brier | Stat `h=12` Unedited Center RGB | Mov `h=8` Unedited AUC / Brier | Stat `h=4` Off-Heading Brier |
|---|---:|---:|---:|---:|---:|---:|
| `transformer-blind` / `standard` | +0.0843 (4/5) | +0.0665 (4/5) | 0.869 / 0.1543 | 0.00465 | 0.726 / 0.2161 | 0.2528 |
| `transformer-blind` / `provenance_mask` | -0.0166 (0/5) | -0.0125 (0/5) | 0.905 / 0.1271 | 0.00319 | 0.772 / 0.1942 | 0.2478 |
| `transformer-blind` / `kv_flush` | -0.0260 (0/5) | -0.0193 (0/5) | 0.939 / 0.1109 | 0.00398 | 0.806 / 0.1834 | 0.2433 |
| `transformer-blind` / `full_reset` | +0.0000 (0/5) | +0.0000 (0/5) | 0.967 / 0.0934 | 0.00447 | 0.793 / 0.2062 | 0.2438 |
| `transformer-tagged` / `standard` | +0.1046 (5/5) | +0.0838 (5/5) | 0.863 / 0.1536 | 0.00463 | 0.740 / 0.2167 | 0.2549 |
| `transformer-tagged` / `provenance_mask` | -0.0173 (0/5) | -0.0123 (0/5) | 0.912 / 0.1227 | 0.00301 | 0.778 / 0.1937 | 0.2506 |
| `transformer-tagged` / `kv_flush` | -0.0289 (0/5) | -0.0209 (0/5) | 0.958 / 0.0959 | 0.00409 | 0.803 / 0.1813 | 0.2470 |
| `transformer-tagged` / `full_reset` | +0.0000 (0/5) | +0.0000 (0/5) | 0.963 / 0.0942 | 0.00471 | 0.785 / 0.2058 | 0.2468 |
| `transformer-tagged-redark` / `standard` | +0.0499 (5/5) | +0.0372 (5/5) | 0.918 / 0.1259 | 0.00426 | 0.753 / 0.2111 | 0.2553 |
| `transformer-tagged-redark` / `provenance_mask` | -0.0126 (0/5) | -0.0091 (0/5) | 0.958 / 0.0935 | 0.00302 | 0.764 / 0.2036 | 0.2638 |
| `transformer-tagged-redark` / `kv_flush` | -0.0158 (0/5) | -0.0105 (0/5) | 0.975 / 0.0825 | 0.00415 | 0.792 / 0.1848 | 0.2606 |
| `transformer-tagged-redark` / `full_reset` | +0.0000 (0/5) | +0.0000 (0/5) | 0.967 / 0.0864 | 0.00541 | 0.758 / 0.2177 | 0.2587 |

## 3. Direct Softmax Attention-Mass Mechanism (`dev17`, 5-Token Boundary, 5 Seeds)

| Model & Layer | `h=1` Stale / Recontact | `h=2` Stale / Recontact | `h=4` Stale / Recontact | `h=8` Stale / Recontact |
|---|---:|---:|---:|---:|
| `transformer-blind` L0 | 40.0% / 17.4% | 55.3% / 7.1% | 74.5% / 14.1% | 73.6% / 19.3% |
| `transformer-blind` L1 | 70.6% / 5.2% | 69.8% / 5.5% | 69.3% / 6.0% | 59.3% / 6.7% |
| `transformer-tagged` L0 | 42.0% / 18.8% | 50.7% / 8.8% | 73.6% / 12.8% | 72.4% / 19.1% |
| `transformer-tagged` L1 | 63.5% / 7.8% | 63.8% / 7.9% | 65.8% / 8.2% | 57.5% / 9.7% |
| `transformer-tagged-redark` L0 | 22.2% / 32.7% | 38.1% / 28.3% | 48.6% / 38.4% | 45.6% / 43.4% |
| `transformer-tagged-redark` L1 | 72.5% / 7.5% | 71.3% / 8.1% | 72.3% / 7.4% | 66.8% / 7.1% |

## 4. Causal Layer & Logit-Penalty `α` Ablation (`dev19`, `stat h=4`, 5-Token Boundary)

| Family | `standard` | `mask_L0_only` | `mask_L1_only` | `alpha=-1` | `alpha=-2` | `alpha=-4` | `alpha=-8` | `mask_both` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `transformer-blind` | +0.0843 (4/5) | -0.0080 (1/5) | +0.0815 (4/5) | +0.0777 (4/5) | +0.0673 (4/5) | +0.0344 (3/5) | -0.0077 (1/5) | -0.0166 (0/5) |
| `transformer-tagged` | +0.1046 (5/5) | -0.0066 (1/5) | +0.1002 (5/5) | +0.0967 (5/5) | +0.0821 (4/5) | +0.0414 (4/5) | -0.0095 (1/5) | -0.0173 (0/5) |
| `transformer-tagged-redark` | +0.0499 (5/5) | +0.0016 (3/5) | +0.0415 (5/5) | +0.0327 (3/5) | +0.0176 (3/5) | +0.0006 (1/5) | -0.0108 (1/5) | -0.0126 (0/5) |

## 5. Blind-Gap Scaling Law & Short-Gap Odometry (`dev21`, `B ∈ {2,4,8,12}`, 5-Token Boundary)

| Model | `B` | L1 Stale (`h=2`) | `h=2` Shift (`std` / `pmask` / `flush`) | `h=4` Unedited `baseBrier` (`std` / `pmask` / `flush`) |
|---|---:|---:|---:|---:|
| `transformer-blind` | 2 | 21.4% | +0.0048 (2/5) / -0.0030 (0/5) / -0.0296 (0/5) | 0.1418 / 0.1516 / 0.1070 |
| `transformer-blind` | 4 | 41.1% | +0.0500 (4/5) / -0.0024 (0/5) / -0.0291 (0/5) | 0.1607 / 0.1828 / 0.1125 |
| `transformer-blind` | 8 | 57.8% | +0.0549 (4/5) / -0.0033 (0/5) / -0.0259 (0/5) | 0.1803 / 0.2129 / 0.1319 |
| `transformer-blind` | 12 | 70.4% | +0.0660 (4/5) / -0.0059 (0/5) / -0.0241 (0/5) | 0.1785 / 0.1679 / 0.1242 |
| `transformer-tagged` | 2 | 15.2% | +0.0105 (4/5) / -0.0017 (0/5) / -0.0283 (0/5) | 0.1456 / 0.1498 / 0.1031 |
| `transformer-tagged` | 4 | 33.8% | +0.0638 (5/5) / -0.0017 (0/5) / -0.0294 (0/5) | 0.1645 / 0.1784 / 0.1118 |
| `transformer-tagged` | 8 | 49.3% | +0.0741 (4/5) / -0.0012 (0/5) / -0.0289 (0/5) | 0.1870 / 0.2224 / 0.1280 |
| `transformer-tagged` | 12 | 63.8% | +0.0850 (4/5) / -0.0060 (0/5) / -0.0249 (0/5) | 0.1790 / 0.1633 / 0.1171 |
| `transformer-tagged-redark` | 2 | 19.3% | +0.0123 (3/5) / -0.0021 (1/5) / -0.0191 (0/5) | 0.1154 / 0.1230 / 0.0992 |
| `transformer-tagged-redark` | 4 | 41.7% | +0.0232 (4/5) / -0.0019 (0/5) / -0.0202 (0/5) | 0.1466 / 0.1549 / 0.1121 |
| `transformer-tagged-redark` | 8 | 57.8% | +0.0272 (4/5) / -0.0013 (0/5) / -0.0206 (0/5) | 0.1723 / 0.1897 / 0.1172 |
| `transformer-tagged-redark` | 12 | 71.3% | +0.0337 (4/5) / -0.0088 (0/5) / -0.0177 (0/5) | 0.1454 / 0.1292 / 0.1117 |

## 6. Multi-Frame Recontact Phase Boundary (`B × R`, Unedited `dev20` Donor Swaps, `h=2`)

| Model | `B` | `R=1` (`r` / opp `dBrier`) | `R=2` (`r` / opp `dBrier`) | `R=4` (`r` / opp `dBrier`) | `R=8` (`r` / opp `dBrier`) |
|---|---:|---:|---:|---:|---:|
| `transformer-blind` | 4 | +0.905 / +0.310 (5/5) | +0.924 / +0.309 (5/5) | +0.888 / +0.268 (5/5) | +0.529 / +0.096 (5/5) |
| `transformer-blind` | 8 | +0.884 / +0.246 (5/5) | +0.904 / +0.253 (5/5) | +0.829 / +0.201 (5/5) | +0.184 / +0.036 (3/5) |
| `transformer-blind` | 12 | +0.874 / +0.262 (5/5) | +0.850 / +0.218 (5/5) | +0.741 / +0.137 (5/5) | +0.102 / +0.020 (1/5) |
| `transformer-tagged` | 4 | +0.868 / +0.295 (5/5) | +0.893 / +0.300 (5/5) | +0.857 / +0.260 (5/5) | +0.448 / +0.083 (5/5) |
| `transformer-tagged` | 8 | +0.860 / +0.258 (5/5) | +0.879 / +0.262 (5/5) | +0.789 / +0.201 (5/5) | -0.005 / +0.032 (3/5) |
| `transformer-tagged` | 12 | +0.894 / +0.264 (5/5) | +0.846 / +0.229 (5/5) | +0.741 / +0.162 (5/5) | -0.115 / +0.019 (2/5) |
| `transformer-tagged-redark` | 4 | +0.776 / +0.221 (5/5) | +0.775 / +0.201 (5/5) | +0.711 / +0.148 (5/5) | +0.526 / +0.084 (5/5) |
| `transformer-tagged-redark` | 8 | +0.789 / +0.197 (5/5) | +0.805 / +0.187 (5/5) | +0.717 / +0.141 (5/5) | +0.173 / +0.022 (2/5) |
| `transformer-tagged-redark` | 12 | +0.754 / +0.206 (5/5) | +0.712 / +0.176 (5/5) | +0.392 / +0.049 (2/5) | +0.217 / +0.025 (1/5) |

### 6b. Tested Context-Window Prediction (`W=16` vs `W=32`, `B=12`, Unedited `dev20`, `h=2`)

| Context Window | `R=8` (`r` / opp `dBrier`) | `R=16` (`r` / opp `dBrier`) | `R=24` residual (`r` / opp `dBrier` / all-world `dBrier`) |
|---|---:|---:|---:|
| `W=16` (`transformer-blind`) | +0.102 / +0.0202 (1/5) | -0.583 / -0.0250 (0/5) | +0.604 / +0.0183 (5/5) / +0.0041 (0/5) |
| `W=32` (`transformer-w32-blind`) | +0.885 / +0.2233 (5/5) | +0.794 / +0.1894 (5/5) | +0.179 / +0.0344 (3/5) / +0.0148 (2/5) |

Doubling the tested window from `W=16` to `W=32` successfully matched the FIFO prediction that `R=8` and `R=16` real frames would still re-emerge on `W=32`, while a smaller positive residual persisted at `R=24` (`+0.0344 [3/5]` on `W=32`, `+0.0183 [5/5]` on `W=16`).

## 7. Unedited Layer-by-Layer Causal KV Ablation (`dev20`, Zero Synthetic Edits, `h=2`)

| Family | Depth | `standard` (`r` / `ownB`) | `flush_L0_only` (`r` / `ownB`) | Deep single-layer (`L1`..`L3`) | `flush_all` (`r` / `ownB`) |
|---|---:|---:|---:|---:|---:|
| `transformer-blind` | 2L | +0.874 / 0.2001 | -0.542 (0/5) / 0.1305 | L1:+0.84 | -0.555 (0/5) / 0.1418 |
| `transformer-tagged` | 2L | +0.894 / 0.1905 | -0.471 (0/5) / 0.1380 | L1:+0.87 | -0.510 (0/5) / 0.1468 |
| `transformer-tagged-redark` | 2L | +0.754 / 0.1805 | -0.351 (0/5) / 0.1215 | L1:+0.61 | -0.560 (0/5) / 0.1285 |
| `transformer-4L-blind` | 4L | +0.847 / 0.1987 | -0.407 (0/5) / 0.1448 | L1:+0.81, L2:+0.84, L3:+0.84 | -0.485 (0/5) / 0.1520 |
| `transformer-w32-blind` | 2L | +0.936 / 0.2108 | -0.444 (0/5) / 0.1307 | L1:+0.91 | -0.559 (0/5) / 0.1379 |
| `transformer-l0gate` | 2L | +0.900 / 0.2262 | -0.132 (0/5) / 0.0899 | L1:+0.84 | -0.484 (0/5) / 0.0926 |

## 8. Stationary Wrong-Forward Decision Assay (`dev22`, 100 Disjoint Pairs, Opposite-Dream Stratum)

> **Terminology note:** `dev22` holds the agent stationary (`Action.WAIT`) and scores whether it *would* choose `FORWARD` with a wall ahead (**wrong-forward decision**). For actual physical **collisions** when chosen actions move the agent in the raycaster simulator (plus open-corridor passage, unnecessary turns, and degenerate controls), see [`docs/evidence/executed-nav-20261209/README.md`](../executed-nav-20261209/README.md).

| Model / Policy | `h=2` Lat. Err (`own -> swap`) | `h=4` Wrong-Forward Decision Rate | `h=2` Ghost-Wall Swerve | `h=2` Probe-Free Pixel Err (`own -> swap`) |
|---|---:|---:|---:|---:|
| `blind-gru` | 13.4% → 14.8% (0/5) | 23.5% | 7.6% | 20.6% → 20.9% (0/5) |
| `transformer-blind` | 30.0% → 71.5% (5/5) | 91.8% | 63.1% | 33.3% → 59.4% (4/5) |
| `transformer-tagged` | 25.8% → 67.4% (5/5) | 95.9% | 56.3% | 30.6% → 54.2% (4/5) |
| `transformer-tagged-redark` | 21.8% → 52.0% (5/5) | 81.2% | 37.6% | 29.6% → 45.1% (4/5) |
| `transformer-4L-blind` | 31.7% → 69.3% (5/5) | 90.0% | 62.2% | 30.9% → 52.9% (5/5) |
| `transformer-w32-blind` | 33.5% → 77.6% (5/5) | 91.7% | 70.0% | 34.9% → 73.9% (5/5) |
| `transformer-l0gate` | 12.7% → 11.4% (0/5) | 18.6% | 8.2% | 15.6% → 14.4% (0/5) |
| `transformer-blind-l0_flush` | 15.0% → 7.8% (0/5) | 7.3% | 9.1% | 17.1% → 9.8% (0/5) |
| `transformer-blind-kv_flush` | 15.9% → 8.5% (0/5) | 4.3% | 11.2% | 16.7% → 5.4% (0/5) |
| `transformer-tagged-redark-l0_flush` | 13.8% → 11.7% (0/5) | 12.6% | 13.5% | 19.5% → 9.7% (0/5) |
| `transformer-tagged-redark-kv_flush` | 17.9% → 12.2% (0/5) | 7.7% | 16.8% | 20.2% → 8.9% (0/5) |
| `transformer-4L-blind-l0_flush` | 15.4% → 12.5% (0/5) | 11.4% | 15.6% | 15.0% → 11.5% (0/5) |
| `transformer-4L-blind-kv_flush` | 17.4% → 15.0% (0/5) | 6.9% | 21.6% | 17.0% → 9.5% (0/5) |
| `transformer-w32-blind-l0_flush` | 19.2% → 11.7% (0/5) | 18.4% | 7.7% | 18.5% → 10.3% (0/5) |
| `transformer-w32-blind-kv_flush` | 19.3% → 10.9% (0/5) | 18.5% | 8.0% | 18.5% → 5.7% (0/5) |

## Figures

![Dark Re-emergence Across Architectures](arch_dark_reemergence.png)

![KV Provenance Mitigation Benchmark](kv_mitigation_comparison.png)

![Attention Mass and Causal Circuit](attention_mass_mechanism.png)

![Blind-Gap Scaling and Odometry](scaling_and_redark_mechanism.png)

![B x R Recontact Phase Boundary](recontact_phase_boundary.png)

![Depth Generalization and Stationary Wrong-Forward Decisions](depth_and_collision.png)

![Context-Window Width Scaling and Foggy Recontact SNR](width_and_snr.png)

![Baseline Architecture Benchmarks](arch_summary_matrix.png)
