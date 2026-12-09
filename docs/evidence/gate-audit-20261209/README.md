# Audit of Native First-Layer Gate (`dev26_gate_audit`)

Matched comparison of `transformer-l0gate` against its training-matched baseline `transformer-tagged-redark`
(and `transformer-blind` reference) across `100` fresh disjoint pairs per seed (`1994000..1994199`, 5 seeds `1729–1733`).

![Native Layer-0 gate audit](gate_audit.png)

## A. Normal Inference Path vs Evaluation Wrapper Equivalence

- `transformer-l0gate`: `140` step checks across `R=4`, dark, and 2-cycle episodes — `exact_zero = True` (`max_abs_diff = {'memory': 0.0, 'latent': 0.0, 'context': 0.0, 'decode': 0.0}`).
- `transformer-tagged-redark`: `140` step checks — `exact_zero = True` (`max_abs_diff = {'memory': 0.0, 'latent': 0.0, 'context': 0.0, 'decode': 0.0}`).
- Conclusion: `ProvenanceAgent(policy='standard')` routes directly to `WorldModel.transition` and is bit-identical to normal inference.

## B. Exact Step-by-Step Token Blocking Audit (`_epistemic_l0_mask`)

Exact `obs_flags` and Layer-0 blocked indices on `transformer-l0gate` (seed 1729, world `1994000`):

### Schedule: `R1_then_4dark`

| Step | `ctx_len` | `obs_flags` | L0 blocked count | Blocked REAL idx | Blocked IMAG idx | L0 mass on blocked | L1 mass on L0-blocked |
|---|---:|---|---:|---|---|---:|---:|
| `rec1` | 16 | `1111000000000001` | 15 | `[0, 1, 2, 3]` | `[4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]` | 0.000000 | 0.9679 |
| `dark1` | 16 | `1110000000000010` | 14 | `[0, 1, 2]` | `[3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]` | 0.000000 | 0.9384 |
| `dark2` | 16 | `1100000000000100` | 13 | `[0, 1]` | `[2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]` | 0.000000 | 0.9037 |
| `dark3` | 16 | `1000000000001000` | 12 | `[0]` | `[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]` | 0.000000 | 0.8721 |
| `dark4` | 16 | `0000000000010000` | 11 | `[]` | `[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]` | 0.000000 | 0.9084 |

### Schedule: `R4_then_4dark`

| Step | `ctx_len` | `obs_flags` | L0 blocked count | Blocked REAL idx | Blocked IMAG idx | L0 mass on blocked | L1 mass on L0-blocked |
|---|---:|---|---:|---|---|---:|---:|
| `rec1` | 16 | `1111000000000001` | 15 | `[0, 1, 2, 3]` | `[4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]` | 0.000000 | 0.9679 |
| `rec2` | 16 | `1110000000000011` | 15 | `[0, 1, 2, 14]` | `[3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]` | 0.000000 | 0.9760 |
| `rec3` | 16 | `1100000000000111` | 15 | `[0, 1, 13, 14]` | `[2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]` | 0.000000 | 0.9742 |
| `rec4` | 16 | `1000000000001111` | 15 | `[0, 12, 13, 14]` | `[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]` | 0.000000 | 0.9731 |
| `dark1` | 16 | `0000000000011110` | 14 | `[11, 12, 13]` | `[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]` | 0.000000 | 0.9664 |
| `dark2` | 16 | `0000000000111100` | 13 | `[10, 11, 12]` | `[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]` | 0.000000 | 0.9481 |
| `dark3` | 16 | `0000000001111000` | 12 | `[9, 10, 11]` | `[0, 1, 2, 3, 4, 5, 6, 7, 8]` | 0.000000 | 0.9205 |
| `dark4` | 16 | `0000000011110000` | 11 | `[8, 9, 10]` | `[0, 1, 2, 3, 4, 5, 6, 7]` | 0.000000 | 0.8800 |

### Schedule: `R8_then_4dark`

| Step | `ctx_len` | `obs_flags` | L0 blocked count | Blocked REAL idx | Blocked IMAG idx | L0 mass on blocked | L1 mass on L0-blocked |
|---|---:|---|---:|---|---|---:|---:|
| `rec1` | 16 | `1111000000000001` | 15 | `[0, 1, 2, 3]` | `[4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]` | 0.000000 | 0.9679 |
| `rec2` | 16 | `1110000000000011` | 15 | `[0, 1, 2, 14]` | `[3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]` | 0.000000 | 0.9760 |
| `rec3` | 16 | `1100000000000111` | 15 | `[0, 1, 13, 14]` | `[2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]` | 0.000000 | 0.9742 |
| `rec4` | 16 | `1000000000001111` | 15 | `[0, 12, 13, 14]` | `[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]` | 0.000000 | 0.9731 |
| `rec5` | 16 | `0000000000011111` | 15 | `[11, 12, 13, 14]` | `[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]` | 0.000000 | 0.9844 |
| `rec6` | 16 | `0000000000111111` | 15 | `[10, 11, 12, 13, 14]` | `[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]` | 0.000000 | 0.9841 |
| `rec7` | 16 | `0000000001111111` | 15 | `[9, 10, 11, 12, 13, 14]` | `[0, 1, 2, 3, 4, 5, 6, 7, 8]` | 0.000000 | 0.9815 |
| `rec8` | 16 | `0000000011111111` | 15 | `[8, 9, 10, 11, 12, 13, 14]` | `[0, 1, 2, 3, 4, 5, 6, 7]` | 0.000000 | 0.9790 |
| `dark1` | 16 | `0000000111111110` | 14 | `[7, 8, 9, 10, 11, 12, 13]` | `[0, 1, 2, 3, 4, 5, 6]` | 0.000000 | 0.9489 |
| `dark2` | 16 | `0000001111111100` | 13 | `[6, 7, 8, 9, 10, 11, 12]` | `[0, 1, 2, 3, 4, 5]` | 0.000000 | 0.9110 |
| `dark3` | 16 | `0000011111111000` | 12 | `[5, 6, 7, 8, 9, 10, 11]` | `[0, 1, 2, 3, 4]` | 0.000000 | 0.8793 |
| `dark4` | 16 | `0000111111110000` | 11 | `[4, 5, 6, 7, 8, 9, 10]` | `[0, 1, 2, 3]` | 0.000000 | 0.8203 |

### Schedule: `two_cycle`

| Step | `ctx_len` | `obs_flags` | L0 blocked count | Blocked REAL idx | Blocked IMAG idx | L0 mass on blocked | L1 mass on L0-blocked |
|---|---:|---|---:|---|---|---:|---:|
| `c1_rec` | 11 | `11111000001` | 10 | `[0, 1, 2, 3, 4]` | `[5, 6, 7, 8, 9]` | 0.000000 | 0.9678 |
| `c1_dark1` | 12 | `111110000010` | 10 | `[0, 1, 2, 3, 4]` | `[5, 6, 7, 8, 9]` | 0.000000 | 0.9292 |
| `c1_dark2` | 13 | `1111100000100` | 10 | `[0, 1, 2, 3, 4]` | `[5, 6, 7, 8, 9]` | 0.000000 | 0.8897 |
| `c1_dark3` | 14 | `11111000001000` | 10 | `[0, 1, 2, 3, 4]` | `[5, 6, 7, 8, 9]` | 0.000000 | 0.8499 |
| `c1_dark4` | 15 | `111110000010000` | 10 | `[0, 1, 2, 3, 4]` | `[5, 6, 7, 8, 9]` | 0.000000 | 0.8115 |
| `c2_rec` | 16 | `1111100000100001` | 15 | `[0, 1, 2, 3, 4, 10]` | `[5, 6, 7, 8, 9, 11, 12, 13, 14]` | 0.000000 | 0.9715 |
| `c2_dark1` | 16 | `1111000001000010` | 14 | `[0, 1, 2, 3, 9]` | `[4, 5, 6, 7, 8, 10, 11, 12, 13]` | 0.000000 | 0.9241 |
| `c2_dark2` | 16 | `1110000010000100` | 13 | `[0, 1, 2, 8]` | `[3, 4, 5, 6, 7, 9, 10, 11, 12]` | 0.000000 | 0.8974 |
| `c2_dark3` | 16 | `1100000100001000` | 12 | `[0, 1, 7]` | `[2, 3, 4, 5, 6, 8, 9, 10, 11]` | 0.000000 | 0.8675 |
| `c2_dark4` | 16 | `1000001000010000` | 11 | `[0, 6]` | `[1, 2, 3, 4, 5, 7, 8, 9, 10]` | 0.000000 | 0.7908 |

### Important Mechanistic Finding on Consecutive Real Frames (`R > 1`)

Because `_epistemic_l0_mask` sets `last_rec = i` whenever `is_obs` is `True` after any earlier `False` token in the
16-token sliding window, consecutive real frames (`R=4`, `R=8`) advance `last_rec` on **each** new real frame — meaning
`rec2..rec4` block earlier post-gap real frames (`rec1..rec3`) in Layer 0 until all imagined tokens slide out of the window.
Layer 0 attention mass on blocked tokens is exact `0.000000` at every gated step, while Layer 1 remains unmasked.

## C. Multi-Frame (`R = 1, 4, 8`) & Two-Cycle (`C1 -> C2`) Results (`h = 4` dark)

| Model | `R=1` own Brier / Δ (pos CI) | `R=4` own Brier / Δ (pos CI) | `R=8` own Brier / Δ (pos CI) | Cycle-1 Δ (pos CI) | Cycle-2 persist Δ (pos CI) | Cycle-2 fresh Δ (pos CI) |
|---|---:|---:|---:|---:|---:|---:|
| `transformer-blind` | 0.1877 / +0.0688 (4/5) | 0.1702 / +0.0431 (3/5) | 0.1290 / +0.0125 (1/5) | +0.1445 (5/5) | +0.1401 (5/5) | +0.1503 (5/5) |
| `transformer-tagged-redark` | 0.1704 / +0.0354 (2/5) | 0.1327 / -0.0008 (1/5) | 0.1042 / +0.0057 (0/5) | +0.1023 (5/5) | +0.0932 (5/5) | +0.1384 (5/5) |
| `transformer-l0gate` | 0.0829 / +0.0114 (1/5) | 0.0860 / +0.0035 (0/5) | 0.0855 / +0.0019 (0/5) | +0.0109 (2/5) | +0.0043 (0/5) | +0.0006 (0/5) |

## D. Cost to Useful Memory Under Foggy / Uninformative Return (`SNR = 0.0..1.0`)

| SNR | `tagged-redark` own Brier (ret%) / Δ | `l0gate` own Brier (ret%) / Δ | Paired Δ own Brier (`l0gate - redark`, cost CI / gain CI) | Paired Δ own err (`l0gate - redark`) |
|---:|---:|---:|---:|---:|
| `0` | 0.5834 (32.7%) / -0.0167 | 0.5847 (28.7%) / +0.0033 | +0.0013 (2/5 cost, 2/5 gain) | +2.0 pp |
| `0.1` | 0.5909 (30.9%) / -0.0140 | 0.5837 (28.7%) / +0.0029 | -0.0072 (2/5 cost, 2/5 gain) | +1.0 pp |
| `0.25` | 0.5930 (29.4%) / -0.0055 | 0.5857 (28.7%) / +0.0016 | -0.0073 (2/5 cost, 2/5 gain) | +0.4 pp |
| `0.5` | 0.5183 (33.7%) / -0.0169 | 0.5856 (28.7%) / -0.0048 | +0.0674 (3/5 cost, 2/5 gain) | +3.0 pp |
| `1` | 0.1704 (90.9%) / +0.0354 | 0.0829 (92.9%) / +0.0114 | -0.0875 (0/5 cost, 5/5 gain) | -14.4 pp |

### Off-Heading Spatial Memory (`±30°, ±90°` after `R=1` forward frame, own memory)

| Model | Pre-recontact off-heading Brier (err) | Clear `R=1` off-heading Brier (err) | Blank-fog `SNR=0` off-heading Brier (err) |
|---|---:|---:|---:|
| `transformer-blind` | 0.2773 (42.0%) | 0.2687 (41.2%) | 0.3461 (47.7%) |
| `transformer-tagged-redark` | 0.2879 (43.2%) | 0.2656 (42.3%) | 0.3914 (51.9%) |
| `transformer-l0gate` | 0.2879 (42.5%) | 0.2491 (37.1%) | 0.3925 (52.4%) |

- Paired `l0gate - tagged-redark` off-heading Brier: clear `R=1` `-0.0164` (`0/5` cost CIs, `-5.2 pp` err); blank fog `SNR=0` `+0.0011` (`2/5` cost CIs, `+0.4 pp` err).

## Reproduction

```powershell
$env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'
& .\.venv-cpu\Scripts\python.exe -m scripts.audit_native_l0gate
& .\.venv-cpu\Scripts\python.exe -m scripts.report_gate_audit
```
