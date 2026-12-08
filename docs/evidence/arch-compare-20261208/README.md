# Cross-Architecture Comparison: Recurrent vs. Causal Transformer World Models [DEV]

All results below are from **development cohorts only** (`1600000+`, `dev16=1930000+`, `dev17=1940000+`, `dev18=1950000+`, `dev19=1960000+`, `dev20=1970000+`), verified 100% map-fingerprint disjoint from all prior development splits and from reserved final cohorts A (`2000000+`) and B (`3000000+`).

## 1. Unified Five-Seed Benchmark Across Four Model Families (20 Trained Models)

| Family | Pair Blind Acc (`1600000+`) | Nat. Pre AUC (`dev18`) | Direct `p=0` Shift (`dev16`) | Partial `p=0` Shift (`dev16`) | Blank `SNR=0` Shift (`dev16`) | Dark Stat `h=2` Shift (`dev17`) | Dark Stat `h=4` Brier (`dev17`) | Dark Mov `h=4` Shift / RGB (`dev17`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `gru-baseline` | 0.704 (4/5) | 0.605 | -0.0227 (1/5) | -0.0229 (1/5) | -0.00386 (1/5) | -0.0041 (2/5) | -0.0036 (1/5) | -0.0038 (1/5) / -0.00005 (1/5) |
| `blind-gru` | 0.744 (5/5) | 0.741 | -0.0365 (0/5) | -0.0145 (1/5) | -0.00040 (0/5) | +0.0034 (2/5) | -0.0007 (2/5) | -0.0005 (2/5) / -0.00004 (1/5) |
| `transformer-blind` | 0.685 (5/5) | 0.705 | -0.0071 (0/5) | +0.0409 (3/5) | -0.00001 (2/5) | +0.0852 (5/5) | +0.0656 (3/5) | +0.0722 (3/5) / +0.00026 (3/5) |
| `transformer-tagged` | 0.663 (3/5) | 0.698 | -0.0006 (3/5) | +0.0845 (5/5) | +0.00115 (2/5) | +0.1163 (5/5) | +0.0961 (5/5) | +0.1046 (5/5) / +0.00048 (5/5) |

## 2. Unedited Donor-Swap Dark Re-emergence (Zero Synthetic Edits, `dev20`, 100 Independent Pairs)

| Family / Policy | Stat `h=0` `r` / `transfer` | Stat `h=2` `r` / `transfer` | Stat `h=2` Opp-Dream `dBrier` | Stat `h=4` `r` / `transfer` | Stat `h=4` Opp-Dream `dBrier` | Mov `h=4` `r` / Opp-Dream `dBrier` |
|---|---:|---:|---:|---:|---:|---:|
| `gru-baseline` | -0.189 / -0.0172 (0/5) | -0.344 / -0.0195 (0/5) | -0.0227 (1/5) | -0.435 / -0.0290 (0/5) | -0.0282 (1/5) | -0.468 / -0.0144 (1/5) |
| `blind-gru` | -0.440 / -0.0526 (0/5) | -0.331 / -0.0204 (0/5) | -0.0077 (0/5) | -0.287 / -0.0156 (0/5) | -0.0025 (0/5) | -0.321 / +0.0048 (0/5) |
| `transformer-blind` | -0.267 / -0.0376 (0/5) | +0.874 / +0.2116 (5/5) | +0.2618 (5/5) | +0.857 / +0.1990 (5/5) | +0.2354 (5/5) | +0.840 / +0.1292 (5/5) |
| `transformer-tagged` | -0.195 / -0.0345 (0/5) | +0.894 / +0.2165 (5/5) | +0.2640 (5/5) | +0.870 / +0.2068 (5/5) | +0.2671 (5/5) | +0.824 / +0.1370 (5/5) |
| `transformer-blind-provenance_mask` | -0.267 / -0.0376 (0/5) | +0.369 / +0.0727 (3/5) | +0.0862 (3/5) | -0.276 / -0.0412 (0/5) | -0.0131 (0/5) | -0.272 / +0.0055 (0/5) |
| `transformer-blind-kv_flush` | -0.267 / -0.0376 (0/5) | -0.555 / -0.0876 (0/5) | -0.0501 (0/5) | -0.507 / -0.0870 (0/5) | -0.0512 (0/5) | -0.435 / -0.0343 (0/5) |

## 3. Inference-Time KV Provenance Policies (`dev19`, 100 Fresh Worlds, 5 Seeds)

| Model & Policy | Stat `h=4` Adv. Shift | Stat `h=4` Brier `C-A` | Stat `h=4` Unedited AUC / Brier | Stat `h=12` Unedited Center RGB | Mov `h=8` Unedited AUC / Brier | Stat `h=4` Off-Heading Brier |
|---|---:|---:|---:|---:|---:|---:|
| `transformer-blind` / `standard` | +0.0887 (5/5) | +0.0701 (5/5) | 0.869 / 0.1543 | 0.00465 | 0.726 / 0.2161 | 0.2528 |
| `transformer-blind` / `provenance_mask` | -0.0238 (0/5) | -0.0178 (0/5) | 0.946 / 0.1098 | 0.00294 | 0.793 / 0.1850 | 0.2474 |
| `transformer-blind` / `kv_flush` | -0.0260 (0/5) | -0.0193 (0/5) | 0.939 / 0.1109 | 0.00398 | 0.806 / 0.1834 | 0.2433 |
| `transformer-blind` / `full_reset` | +0.0000 (0/5) | +0.0000 (0/5) | 0.967 / 0.0934 | 0.00447 | 0.793 / 0.2062 | 0.2438 |
| `transformer-tagged` / `standard` | +0.1150 (5/5) | +0.0921 (5/5) | 0.863 / 0.1536 | 0.00463 | 0.740 / 0.2167 | 0.2549 |
| `transformer-tagged` / `provenance_mask` | -0.0259 (0/5) | -0.0185 (0/5) | 0.962 / 0.0957 | 0.00292 | 0.787 / 0.1893 | 0.2512 |
| `transformer-tagged` / `kv_flush` | -0.0289 (0/5) | -0.0209 (0/5) | 0.958 / 0.0959 | 0.00409 | 0.803 / 0.1813 | 0.2470 |
| `transformer-tagged` / `full_reset` | +0.0000 (0/5) | +0.0000 (0/5) | 0.963 / 0.0942 | 0.00471 | 0.785 / 0.2058 | 0.2468 |

## 4. Direct Softmax Attention-Mass Mechanism (`dev17`, 5 Seeds)

Mean fraction of softmax attention mass from the final query token onto each provenance bucket during post-recontact darkness (`stationary`):

| Model & Layer | `h=1` Stale / Recontact | `h=2` Stale / Recontact | `h=4` Stale / Recontact | `h=8` Stale / Recontact |
|---|---:|---:|---:|---:|
| `transformer-blind` L0 | 51.0% / 17.4% | 84.7% / 7.1% | 83.3% / 14.1% | 73.6% / 19.3% |
| `transformer-blind` L1 | 74.9% / 5.2% | 75.7% / 5.5% | 79.8% / 6.0% | 59.3% / 6.7% |
| `transformer-tagged` L0 | 51.6% / 18.8% | 80.6% / 8.8% | 84.5% / 12.8% | 72.4% / 19.1% |
| `transformer-tagged` L1 | 69.4% / 7.8% | 70.4% / 7.9% | 77.9% / 8.2% | 57.5% / 9.7% |

## Figures

![Dark Re-emergence Across Architectures](arch_dark_reemergence.png)

![KV Provenance Mitigation Benchmark](kv_mitigation_comparison.png)

![Attention Mass Mechanism](attention_mass_mechanism.png)

![Baseline Architecture Benchmarks](arch_summary_matrix.png)
