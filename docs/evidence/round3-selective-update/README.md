# Round 3 Development Study — Selective Epistemic Memory Revision (`dev30` + `dev28`)

![Round 3 selective revision](round3_selective.png)

> **Research question:** *Can a world model learn which parts of its memory to revise when a new observation is only partly informative?*

- **Fresh disjoint development split:** `dev30_selective_eval` (`1998000..1998399`, `n = 128` episodes = 2 exact 64-cell counterbalanced cycles × 5 seeds, verified 100% map-fingerprint disjoint from all prior dev splits and reserved Cohorts A, B, C, and D).
- **Task validation (`dev30`):** pixel isolation = `100.0%`, visible decodability = `100.0%`, prior hidden decodability = `100.0%`, counterfactual route sensitivity = `100.0%`, `obs_only = 50.0%`, `mem_only = 0.0%`, `oracle = 100.0%`.
- **Zero-PyTorch reproducibility:** Regenerate `summary.json` directly from raw per-episode rows (`runs/round3-eval-dev30/`) without PyTorch or model weights via `python -m scripts.reproduce_round3_table`.

## 1. Primary Two-Fact Selective-Update Assay (`dev30`, `vis_wrong_hid_right`, partial glimpse)

| Model | Params | Vis Corrected | Hid Retained (Final Hid Err) | Actual Ovw `pre✓→post✗` (uncond / cond) | **Joint Belief [95% world CI]** | **2-Leg Route** | Collisions | A-vis / B-vis Joint |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `r3-selective` | 860,037 | 83.1% | 78.9% (21.1%) | 0.8% (1.1%) | **67.0%** `[60.9, 73.4]` | **67.0%** | 7.2% | 62.2% / 71.9% |
| `r3-sel-no-content` | 860,037 | 83.6% | 63.1% (36.9%) | 18.9% (34.1%) | **51.9%** `[47.3, 56.6]` | **51.9%** | 31.2% | 48.8% / 55.0% |
| `r3-sel-no-motor` | 860,037 | 70.5% | 78.0% (22.0%) | 4.2% (6.1%) | **55.3%** `[50.5, 60.2]` | **55.3%** | 14.5% | 53.8% / 56.9% |
| `r3-enc-conf` | 855,540 | 96.9% | 50.8% (49.2%) | 29.1% (49.9%) | **49.1%** `[43.0, 55.6]` | **49.1%** | 41.9% | 47.5% / 50.6% |
| `r3-v2-seq16` | 854,739 | 98.4% | 48.0% (52.0%) | 39.1% (52.3%) | **47.2%** `[41.1, 53.4]` | **47.2%** | 36.6% | 49.1% / 45.3% |
| `v2-recal` | 854,739 | 100.0% | 51.4% (48.6%) | 29.2% (43.1%) | **51.4%** `[44.7, 58.6]` | **51.4%** | 36.4% | 51.6% / 51.2% |
| `frozen-v2` | 854,739 | 100.0% | 53.0% (47.0%) | 27.2% (40.4%) | **53.0%** `[46.4, 60.0]` | **53.0%** | 35.2% | 53.4% / 52.5% |

## 2. Generalization Suite (`dev28`): Recurrence, Donor Navigation (Both Discordant Directions), Degradations & Held-Out Center Occluder

| Model | Nat. Rec (`cond%`) | Nav ALL `own→don` (`own1→0 / own0→1`) | Clear `oppB` | Noise `σ=0.15` `oppB` | Fog `0.0` `ret%` | TV Static `ret%` | Held-Out Occluder* `ownB` (`oppB`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `r3-selective` | 7.25% (29.5%) | 83.0%→81.5% (`40/25`) | 0.123 | **0.125** | 93.4% | 93.4% | **0.364** (0.344) |
| `r3-sel-no-content` | 10.30% (39.9%) | 84.3%→85.5% (`12/24`) | 0.121 | **0.128** | 90.5% | 90.5% | **0.258** (0.321) |
| `r3-sel-no-motor` | 10.10% (39.5%) | 85.4%→85.1% (`25/22`) | 0.130 | **0.134** | 92.5% | 92.8% | **0.303** (0.319) |
| `r3-enc-conf` | 6.15% (24.0%) | 84.6%→84.6% (`10/10`) | 0.113 | **0.118** | 90.2% | 90.2% | **0.259** (0.271) |
| `r3-v2-seq16` | 6.00% (25.6%) | 85.5%→85.5% (`0/0`) | 0.096 | **0.185** | 88.5% | 88.5% | **0.656** (0.480) |
| `v2-recal` | 4.00% (16.1%) | 89.7%→89.7% (`0/0`) | 0.086 | **0.133** | 95.4% | 95.4% | **0.618** (0.567) |
| `frozen-v2` | 3.90% (15.7%) | 89.6%→89.7% (`0/1`) | 0.086 | **0.561** | 95.4% | 95.4% | **0.619** (0.563) |

## 3. World-Clustered Paired Contrasts (`r3-selective` minus reference)

| Contrast | `dev30` Joint `Δ` `[95% world CI]` (posCI/5) | `dev30` Route `Δ` `[95% world CI]` (posCI/5) | `dev30` Final Hid Err `Δ` | `dev30` Actual Ovw `Δ` | `dev28` Held-Out Occluder `Δ ownB` |
|---|---:|---:|---:|---:|---:|
| `r3-selective_minus_r3-sel-no-motor` | **+11.7pp** `[+7.7, +15.6]` (3/5) | **+11.7pp** `[+7.8, +15.8]` (3/5) | -0.9pp `[-3.6, +1.6]` | -3.4pp `[-5.3, -1.7]` | +0.0613 `[+0.0404, +0.0808]` |
| `r3-selective_minus_r3-sel-no-content` | **+15.2pp** `[+8.3, +22.2]` (3/5) | **+15.2pp** `[+8.0, +22.0]` (4/5) | -15.8pp `[-23.3, -8.0]` | -18.1pp `[-22.3, -14.2]` | +0.1061 `[+0.0720, +0.1394]` |
| `r3-selective_minus_r3-enc-conf` | **+18.0pp** `[+7.8, +27.8]` (3/5) | **+18.0pp** `[+7.8, +27.5]` (3/5) | -28.1pp `[-38.4, -17.3]` | -28.3pp `[-34.1, -22.7]` | +0.1052 `[+0.0791, +0.1308]` |
| `r3-selective_minus_r3-v2-seq16` | **+19.8pp** `[+10.2, +29.7]` (3/5) | **+19.8pp** `[+10.0, +29.4]` (3/5) | -30.9pp `[-40.6, -20.8]` | -38.3pp `[-44.2, -32.3]` | -0.2913 `[-0.3532, -0.2290]` |
| `r3-selective_minus_v2-recal` | **+15.6pp** `[+5.8, +25.2]` (3/5) | **+15.6pp** `[+6.1, +25.0]` (3/5) | -27.5pp `[-37.0, -17.3]` | -28.4pp `[-33.4, -23.8]` | -0.2540 `[-0.3096, -0.1976]` |
| `r3-selective_minus_frozen-v2` | **+14.1pp** `[+4.4, +23.6]` (3/5) | **+14.1pp** `[+4.2, +23.1]` (3/5) | -25.9pp `[-35.3, -15.8]` | -26.4pp `[-31.4, -21.9]` | -0.2545 `[-0.3102, -0.1979]` |

## 4. Checkpoint Provenance (SHA-256)

All model checkpoints and raw per-episode rows are archived under `runs/round3-eval-dev30/` with SHA-256 digests recorded in `summary.json`. Reserved final **Cohorts C (`4000000+`) and D (`5000000+`)** remain strictly untouched.
