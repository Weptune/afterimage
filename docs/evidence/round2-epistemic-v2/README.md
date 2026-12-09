# Round 2 Development Study — Precision-Gated All-Layer Epistemic Gate (`transformer-epistemic-v2`, `dev28`)

![Round 2 summary](round2_summary.png)

**Fresh disjoint development split:** `dev28_round2_eval` (`1996000..1996399`, verified 100% map-fingerprint disjoint from all 34 prior dev splits and reserved Cohorts A & B). All four families have identical `854,739` parameters and 3,000 updates on the exact same 5-seed datasets (`runs/replication-20261208/s1729..1733/data`).

## 1. Natural Own-History Recurrence (`400` worlds × 5 seeds = `2,000` trials, zero swaps) & Executed Navigation (`200` pairs × 5 seeds, `T_exec = 20`)

- Degenerate controls (`dev28`, `n = 200`): `always_turn = 35.5%`, `always_forward = 64.0%`.

| Model | Nat. Rec Uncond (`cond%`) | Rec+Fail | Own Nav (Rec) | Nav ALL `own→don` (`Δ`, negCI) | Nav OPP `own→don` (`Δ`, negCI) | Nav SAME `own→don` (`Δ`, negCI) |
|---|---:|---:|---:|---:|---:|---:|
| `transformer-epistemic-v2` | **3.90%** (15.7%) | 12 | 89.2% | 89.6%→89.7% (**+0.1pp**, 0/5) | 88.4%→88.4% (**+0.0pp**, 0/5) | 90.7%→90.9% (**+0.2pp**, 0/5) |
| `transformer-l0gate` | **3.95%** (15.2%) | 16 | 88.1% | 88.1%→87.8% (**-0.3pp**, 0/5) | 84.6%→90.5% (**+5.9pp**, 0/5) | 91.2%→85.5% (**-5.7pp**, 2/5) |
| `transformer-tagged-redark` | **17.10%** (66.7%) | 119 | 84.5% | 84.5%→77.6% (**-6.9pp**, 3/5) | 84.9%→65.1% (**-19.8pp**, 5/5) | 84.0%→88.8% (**+4.9pp**, 0/5) |
| `transformer-blind` | **21.80%** (82.9%) | 181 | 80.8% | 81.4%→75.1% (**-6.3pp**, 3/5) | 80.8%→58.3% (**-22.5pp**, 4/5) | 82.0%→89.0% (**+7.0pp**, 0/5) |

## 2. Multi-Frame Recontact (`R ∈ {1, 4, 8}`) & Two-Cycle (`C1`, `C2_persist`, `C2_fresh`, `100` pairs × 5 seeds)

| Model | `R=1` ownB (`Δ`, posCI) | `R=4` ownB (`Δ`, posCI) | `R=8` ownB (`Δ`, posCI) | `C1` (`posCI`) | `C2_persist` (`posCI`) | `C2_fresh` (`posCI`) |
|---|---:|---:|---:|---:|---:|---:|
| `transformer-epistemic-v2` | 0.0783 (-0.0003, 0/5) | 0.0773 (+0.0001, 0/5) | 0.0780 (+0.0002, 0/5) | -0.0003 (0/5) | +0.0000 (0/5) | +0.0007 (0/5) |
| `transformer-l0gate` | 0.0728 (+0.0152, 2/5) | 0.0808 (-0.0005, 0/5) | 0.0785 (+0.0011, 0/5) | +0.0152 (2/5) | +0.0005 (0/5) | +0.0023 (0/5) |
| `transformer-tagged-redark` | 0.1418 (+0.0407, 2/5) | 0.1168 (+0.0155, 1/5) | 0.1007 (+0.0155, 4/5) | +0.0407 (2/5) | +0.0141 (1/5) | +0.0215 (0/5) |
| `transformer-blind` | 0.1654 (+0.0660, 4/5) | 0.1499 (+0.0587, 5/5) | 0.1280 (+0.0054, 0/5) | +0.0660 (4/5) | +0.0533 (3/5) | +0.0386 (1/5) |

## 3. Foggy Return (`SNR ∈ {0.0, 0.10, 0.25, 0.50, 1.00}`) — Own-Memory Retention & Adversarial Donor Correction

| SNR | `epistemic-v2` ownB (`ret%`) / oppDonB | `l0gate` ownB (`ret%`) / oppDonB | `tagged-redark` ownB (`ret%`) / oppDonB | `blind` ownB (`ret%`) / oppDonB |
|---:|---|---|---|---|
| `0.00` | 0.203 (95.4%) / 0.572 | 0.648 (24.7%) / 0.570 | 0.633 (28.1%) / 0.582 | 0.396 (60.4%) / 0.453 |
| `0.10` | 0.203 (95.4%) / 0.572 | 0.647 (24.7%) / 0.568 | 0.651 (25.0%) / 0.583 | 0.411 (58.2%) / 0.451 |
| `0.25` | 0.203 (95.4%) / 0.572 | 0.650 (24.7%) / 0.565 | 0.665 (22.6%) / 0.573 | 0.419 (55.7%) / 0.455 |
| `0.50` | 0.205 (94.9%) / 0.565 | 0.653 (24.7%) / 0.555 | 0.583 (29.6%) / 0.495 | 0.404 (56.2%) / 0.462 |
| `1.00` | 0.078 (95.4%) / 0.086 | 0.073 (94.4%) / 0.080 | 0.142 (93.7%) / 0.308 | 0.165 (93.3%) / 0.421 |

## 4. Additive Gaussian Noise & Pure TV Static (`100` pairs × 5 seeds)

| Corruption | `epistemic-v2` ownB (`ret%`) / oppDonB | `l0gate` ownB (`ret%`) / oppDonB | `tagged-redark` ownB (`ret%`) / oppDonB | `blind` ownB (`ret%`) / oppDonB |
|---|---|---|---|---|
| `noise_0.05` | 0.086 (96.3%) / 0.111 | 0.073 (93.9%) / 0.079 | 0.142 (93.7%) / 0.309 | 0.165 (93.3%) / 0.420 |
| `noise_0.15` | 0.205 (93.7%) / 0.561 | 0.083 (92.2%) / 0.086 | 0.144 (93.7%) / 0.305 | 0.166 (93.6%) / 0.418 |
| `noise_0.30` | 0.203 (95.4%) / 0.572 | 0.224 (59.7%) / 0.167 | 0.166 (88.0%) / 0.297 | 0.175 (92.2%) / 0.413 |
| `static_0.30` | 0.203 (95.4%) / 0.572 | 0.647 (24.7%) / 0.568 | 0.642 (26.7%) / 0.586 | 0.396 (59.6%) / 0.441 |
