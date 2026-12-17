# Afterimage · Gate B1 Evidence Report (Hidden-Collision Counterfactual Memory)

**Status:** COMPLETE — **STOP B1** (Feasibility passed; awaiting owner sign-off before Gate B2 PushT CEM / interactive demo).  
**Branch:** `exp/afterimage-wm-v1` (preserving Gate A.5 at `5b1b765` and all historical branches untouched).  
**Verifier:** `.\.venv-cpu\Scripts\python.exe scripts\check_gate_b1.py` (**4/4 PyTorch-free checks PASSED** across 68 reconstructed metric tables, 116 disjoint held-out test pairs, 6/6 bit-exact dataset splits, and 10/10 SHA-256 manifest files).

---

## 1. Gate A.5 Audit Follow-Ups Resolved Before Gate B1

1. **Goal-selection regression (`Persistent` 34/42 vs. `Strict` 40/42 in Gate A.5):**
   Diagnosed on `tabletop_multi_contact_cascade` (`6` held-out scenes, `k=32`). The two Gate A.5 routers had been trained on **different targets** (`step_delta` for persistent vs. `total_res` for strict). Evaluating all combinations proved the router target caused the entire regression: `Strict + R_total = 6/6` (regret `0.0000`), `Strict + R_step = 1/6` (`0.1771`), `Persist(1.0) + R_step = 3/6` (`0.1378`, 13× ghost residual `0.0052` vs. `0.0004`), **`Persist(1.0) + R_total = 6/6` (regret `0.0000`, ghost residual `0.0004`)**. In Gate B1, every sparse model shares the exact same `total_res` router target.
2. **Segmentation-verified true occlusion & zero pixel leakage:**
   Every accepted Gate B1 pair across all 6 splits (`train`, `val`, `test_t2_in_delay`, `test_t2_long12`, `test_t2_heldout_action`, `test_t1_matched_action`) is verified via MuJoCo geom segmentation (`0` target pixels throughout the entire silent delay), stationary speeds (`lin < 0.0021 m/s`, `ang < 0.05 rad/s`), **bit-exact RGB identity (`max_delay_rgb_diff == 0`)** across every silent-delay frame, and substep-level named contact logging (`g_pusher <-> g_target`, distinct from bridge contacts).
3. **Executable reference policies (no feature-centroid leakage):**
   All sparse models roll out their shared reference `R(t)` **100% autoregressively** from `z_start` using actual executable reference actions (`zero_action` or `mean_action`), with zero simulator frames supplied after the fork/cut.

---

## 2. Main Held-Out Autoregressive Results (Seed 1729, 20 Epochs Matched Budget)

All 6 neural world models share identical data, 4-epoch 1-step dynamics warmup, 20-epoch full-episode autoregressive training, visual-only outcome readouts (`VisualOutcomeHead(Z_hat(H))` — zero side-channel skip from `M_branch`), and an independent `FrozenDINOVisualProbe` fitted strictly on training ground-truth terminal DINOv2 frames (`100.0%` GT val acc, `0.0156 m` MAE).

| Model | `k` | T2 In-Delay (Pair / Probe) | T2 Long D=12 (Pair / Probe) | T2 Held-Act (Pair / Probe) | T1 Matched-Act (Pair / Probe) | Mean 4-Split Pair | RTX 3050 `B=256, H=19` | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`dense_mem`** | 196 | **100.0%** / **100.0%** | **100.0%** / **100.0%** | **100.0%** / **100.0%** | **96.9%** / **96.9%** | **99.2%** | 1991.7 ms (1.00×) | 848.4 MiB |
| **`persistent_mem` (Afterimage)** | **32** | **97.2%** / **75.0%** | **100.0%** / **70.8%** | **100.0%** / **83.3%** | **90.6%** / **90.6%** | **97.0%** | **650.2 ms (3.06×)** | **677.2 MiB (-20.2%)** |
| **`strict_mem`** | 32 | 80.6% / 30.6% | 66.7% / 8.3% | 79.2% / 33.3% | 59.4% / 43.8% | 71.4% | 656.8 ms (3.03×) | 692.7 MiB (-18.4%) |
| **`active_only_mem`** | 32 | 100.0% / 69.4% | 100.0% / 25.0% | 100.0% / 54.2% | **0.0%** / **0.0%** | 75.0% | 563.4 ms (3.54×) | 654.5 MiB (-22.9%) |
| **`dense_nomem`** | 196 | 100.0% / 97.2% | 100.0% / 100.0% | 95.8% / 95.8% | **0.0%** / **0.0%** | 74.0% | 1332.4 ms (1.49×) | 743.8 MiB |
| **`persistent_nomem`** | 32 | 97.2% / 86.1% | 95.8% / 37.5% | 100.0% / 91.7% | **0.0%** / **0.0%** | 73.3% | 506.6 ms (3.93×) | 655.4 MiB |
| `action_only_gru` | — | 100.0% | 100.0% | 100.0% | **0.0%** (50.0% bal) | 75.0% | — | — |
| `last_seen_visual_tracker` | — | **0.0%** (50.0% bal) | **0.0%** | **0.0%** | **96.9%** | 24.2% | — | — |

---

## 3. Causal Memory & Residual Interventions at Silent Cut (`t_cut`)

| Model | T2 Correct | T2 `erase_mem` (`M=0`) | T2 `swap_mem` (Donor-Aligned / Probe) | T2 `clear_delta` (`Δ=0`) | T2 `swap_delta` (Donor) | T2 `force_mask_arch` (0% roof compute) | T1 `erase_mem` | T1 `swap_mem` (Donor / Probe) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`dense_mem`** | 100.0% | 36.1% | 0.0% / 0.0% | — | — | — | 0.0% | **96.9%** / **96.9%** |
| **`persistent_mem`** | **97.2%** | **0.0%** | **97.2%** / **66.7%** | **100.0%** | **0.0%** | **100.0%** (probe 86.1%) | **0.0%** | **90.6%** / **90.6%** |
| **`strict_mem`** | 80.6% | 19.4% | 50.0% / 27.8% | 50.0% | 16.7% | 77.8% | 12.5% | 50.0% / 40.6% |
| **`active_only_mem`** | 100.0% | 100.0% | 0.0% / 0.0% | 0.0% | **100.0%** | 100.0% | 0.0% | 0.0% / 0.0% |
| **`persistent_nomem`** | 97.2% | — | — | 0.0% | **97.2%** | 100.0% | — | — |

---

## 4. Key Findings & Honest Limitations

1. **Sparsity + Private Branch Memory (`persistent_mem`) prevents spatial-grid steganography and proves genuine counterfactual memory:**
   - Without causal interventions, `dense_nomem`, `persistent_nomem`, and `active_only_mem` appear to solve Test 2 (`97–100%`), yet `swap_delta = 97–100%` and `T1_matched_act = 0.0%` prove they smuggled hidden state inside spatial latent drift `Δ_b`. Even `dense_mem` smuggled Test 2 inside its dense grid (`gates = 0.0001`, `T2 swap_mem = 0.0%`) while using `M_branch` only on Test 1 (`T1 swap_mem = 96.9%`).
   - **`persistent_mem` (`k=32`) is the ONLY sparse model that solves BOTH Test 2 (`97.2–100.0%`) and Test 1 (`90.6%`) AND passes causal memory swap on BOTH (`97.2%` T2 donor-aligned, `90.6%` T1 donor-aligned; `0.0%` under memory erasure; `100.0%` even with `0.0%` active compute on hidden bridge-roof patches!).**
2. **Honest attribution of slots vs. persistent residuals:**
   - At inference time, `clear_delta = 100.0%` and `swap_delta = 0.0%` show that **branch memory slots `M_branch` carry the causal hidden-collision decision**, not inactive spatial residuals `Δ_b`.
   - However, at the matched 20-epoch training budget, keeping persistent residuals (`persistent_mem`) dramatically outperformed `strict_mem` across all 4 splits (`97.0%` vs. `71.4%` mean pair-both; `70.8%` vs. `8.3%` frozen visual probe at `D=12`) at virtually identical GPU latency (`650.2 ms` vs. `656.8 ms` at `B=256`). Note: `strict_mem` was still rising at ep 18–20, so multi-seed / longer-epoch training should check whether `strict_mem` eventually closes part of that convergence gap.
3. **Reference policy & batch-size trade-offs:**
   - Under `zero_action` reference, adding 14 unrelated random siblings changes branch predictions by only `0.00024`; under `mean_action` reference, unrelated siblings shift predictions by `0.256` (so `zero_action` is safer for variable candidate sets).
   - End-to-end trained RTX 3050 latency crosses over between `B=16` (`dense_mem` 124 ms faster than `persistent_mem` 287 ms due to eager Python routing/scatter overhead) and `B=64..256` (`1.68×` at `B=64`, `2.70×` at `B=128`, **`3.06×` at `B=256`**).

---

## 5. Figures & Files
- [`fig_b1_1_task_and_accuracy.png`](fig_b1_1_task_and_accuracy.png)
- [`fig_b1_2_causal_interventions.png`](fig_b1_2_causal_interventions.png)
- [`fig_b1_3_speed_vram_tradeoff.png`](fig_b1_3_speed_vram_tradeoff.png)
- [`gate_b1_full_summary.json`](gate_b1_full_summary.json), [`gate_b1_full_raw_predictions.json`](gate_b1_full_raw_predictions.json), [`dataset_integrity.json`](dataset_integrity.json), [`manifest_gate_b1.json`](manifest_gate_b1.json)
