# Afterimage Hidden Mechanisms: Gate B Report (Task 2)

**Outcome:** Gate B passed all six verification checks on 22 December 2026 in the isolated worktree (`exp/hidden-mechanisms`), with strictly fair equal wall time (`Prior + Rejection` received 4% to 6% more wall time than SBI) and zero changes to the main checkout or any locked/final holdout files.

## 1. What Works

- **Graph/Set-Transformer SBI Posterior Network ([sbi_model.py](../../../sandbox/mujoco_native/hidden/sbi_model.py), [sbi_features.py](../../../sandbox/mujoco_native/hidden/sbi_features.py)):**
  - `1,976,169` parameters (`d_model=160`, `nhead=5`, `4` Pre-LN Transformer layers, `dim_ff=448`), accepting variable numbers of joints and moving bodies plus 1 or 2 recordings.
  - Uses strictly public inputs: fitted model `m_fit`, executed commands, observed positions, predicted baseline trajectory, and public inverse-dynamics residual force/torque features (`f_res = m_b * a_res`, `tau_res = J^T f_res`, velocity/position alignment, predicted contact flags).
  - Outputs compositional sentences autoregressively (`0` to `3` terms; `0` terms = nothing hidden) via pointer attention over joints/bodies and a 4-component Mixture Density Network (MDN) over `(threshold, log_strength, log_width, extra)`.
  - Trained on the fly on the RTX 3050 (`FP16 AMP` + gradient accumulation, peak VRAM `414 MB`) over `30,208` simulated worlds streamed by a 12-thread compiled C `passive_cb.dll` producer (`767 s` total), with `4` standard machines (`inverted_double_pendulum`, `half_cheetah`, `hopper`, `walker2d_v5`), procedural seeds `260000+`, and 4 multi-term combinations strictly withheld from training. Single scalar MDN dispersion calibration (`1.3500`) was fitted strictly on the validation split (`val_eps`).
- **Real-Physics Refinement ([refine.py](../../../sandbox/mujoco_native/hidden/refine.py)):**
  - Draws `96` sharp conditional neural proposals (`~40–60 ms`), evaluates them in parallel with `EffectSet()` using compiled C `passive_cb.dll + mujoco.rollout`, polishes the top surviving hypotheses in batched parallel C rollouts, and drops inconsistent explanations.
- **Surprise Test and Rung 3 Exact RBF Gaussian Process ([rung3.py](../../../sandbox/mujoco_native/hidden/rung3.py)):**
  - `SurpriseTest` combines standardized RMS, peak per-step residual, and lag-1 temporal autocorrelation, calibrated strictly on `100` clean worlds (`threshold = 8.699`) without ever touching sealed effects.
  - `Rung3ResidualEnsemble` fits an exact multi-output RBF Gaussian Process to leftover generalized forces `tau_res(q, v, u, t)`, guaranteeing mathematically that epistemic uncertainty grows monotonically away from visited states.

## 2. Measured Numbers ([gate_b_eval.json](gate_b_eval.json))

### Calibration and Simulation-Based Calibration (320 Held-Out Machine Episodes)
| Parameter | Held-Out `n` | 90% Coverage (Target: 85% to 95%) | 50% Coverage | KS vs Uniform |
|---|---:|---:|---:|---:|
| Threshold (`t_norm`) | 138 | **94.20%** | 60.87% | 0.130 |
| Log-strength | 208 | **94.23%** | 56.25% | 0.116 |
| Log-width | 118 | **93.22%** | 67.80% | 0.123 |
| **Overall continuous** | **464** | **93.97%** (PASS) | - | - |

- Binary `P(nothing hidden)` calibration on held-out machines: **ECE = `0.0256`**, Brier = `0.1580`.

### Honesty Test (20 Exact Twin Pairs + Unvisited-Region Audit)
- **Exact twin recordings (`max(|y_A - y_B|) = 0.0`):** **`20 / 20`** produced bit-for-bit identical probabilities and log-densities (`max_twin_prob_diff = 0.0`, `max_twin_logq_diff = 0.0`).
- **Quiet-clip prior honesty:** on quiet held-out recordings, predicted `P(mechanism) = 0.3792` vs empirical dormant-mechanism rate `0.4167` (does not falsely claim 100% clean certainty when unvisited regions remain).
- **Post-Clip-2 separation (16 pairs where Clip 2 crossed the tether):** predicted `P(nothing hidden)` separated cleanly to `0.6322` (clean World A) vs `0.1973` (tethered World B).

### Surprise Test and Rung 3 Uncertainty (Held-Out Clean vs Sealed Effects)
| Cohort | Triggered / Total | Rate | Gate B Target |
|---|---:|---:|---|
| Held-out clean worlds (nothing hidden) | 1 / 60 | **1.67%** | <= 5.0% (PASS) |
| Touched sealed effects (overall) | 27 / 32 | **84.38%** | >= 80.0% (PASS) |
| Sealed: `ContactMemoryLatch` | 7 / 9 | 77.8% | - |
| Sealed: `DelayedResponseEffect` | 10 / 13 | 76.9% | - |
| Sealed: `GhostMovingObjectEffect` | 10 / 10 | 100.0% | - |

- **Rung 3 GP uncertainty growth:** grew on **11 / 11 (100%)** tested worlds, with mean out-of-distribution / in-distribution std ratio **`4.397x`**.
- On `RandomSmoothField` worlds, Rung 3 reduced new-action RMSE from `0.0892 m` to `0.0835 m`.

### Equal-Wall-Time Comparison: SBI + Refinement vs Prior + Physics Rejection + Same Refinement
Both methods execute the exact same batched C simulator and exact same `refine_top_hypotheses` polisher on strictly held-out machines (`inverted_double_pendulum`, `half_cheetah`, `hopper`, `walker2d_v5`, plus procedural seeds `260000+`), scored by **new-action prediction RMSE** on a fresh high-amplitude unseen action:

| Benchmark | Worlds | Base RMSE (m) | Prior + Rejection RMSE (m) | SBI + Refine RMSE (m) | SBI vs Prior | Mean Wall Time (SBI vs Prior) |
|---|---:|---:|---:|---:|---:|---|
| **Held-out mechanism worlds (1–2 terms)** | 40 | 0.0981 | 0.0795 | **0.0758** | **-4.69%** | 0.659 s vs 0.685 s (92 draws) |
| **Withheld unseen 2-term combinations** | 36 | 0.1066 | 0.0771 | **0.0683** | **-11.36%** | 0.791 s vs 0.828 s |
| **All held-out worlds (40 mech + 20 clean)** | 60 | 0.0664 | 0.0541 | **0.0538** | **-0.57%** | 0.614 s vs 0.650 s (91 draws) |
| Clean worlds subset | 20 | 0.0028 | **0.0032** | 0.0097 | +204% | 0.524 s vs 0.581 s |

- On active 1-term held-out worlds, per-head neural accuracy before physics refinement is **`where = 57.1%`** (random 25%), **`ptr1 (part) = 62.9%`**, **`when = 45.7%`** (random 20%), **`what = 28.6%`**, and **`side = 51.4%`**.

## 3. What Failed or Remains Weak (Honest Assessment)
1. **Slim margin on easy 1-term / mixed worlds (+0.57% overall, +4.69% on mechanisms):** Because our Gate A C simulator is so fast, Prior + Rejection fits ~91 random draws into `0.65 s`, which is surprisingly competitive on 1-term worlds. SBI's clearest win is on harder multi-term search spaces (`-11.36%` RMSE on unseen 2-term combinations) and fast calibrated posterior probabilities (`40–60 ms`).
2. **Clean-world overfitting in proposal selection:** Forcing `96` non-empty proposals in `infer_sbi_refined` caused SBI to pick a weak spurious term on `9/20` clean worlds (`55%` exact clean vs `70%` for Prior), raising clean-world RMSE from `0.0028 m` to `0.0097 m` despite `p_nothing` having `0.0256` ECE. Short-circuiting refinement when `nothing_rms < 2.2 * sigma_obs` and `p_nothing_nn > 0.55` is an immediate clean follow-up for Task 3/4.
3. **Rung 3 point-mean rollouts hurt on stateful discontinuous sealed effects:** While the GP's uncertainty grew reliably (`4.40x` OOD) and improved smooth out-of-language fields (`0.0892 m -> 0.0835 m`), applying the GP mean force blindly on a fresh action in stateful/discontinuous sealed worlds increased mean RMSE (`0.0331 m -> 0.1220 m`). Rung 3 planning in Task 4 must therefore penalize trajectories that enter high-uncertainty regions rather than trusting point-mean extrapolation.
4. **Weak `what` (28.6%) and `side` (51.4%) neural heads:** The network accurately identifies which part and when an effect acts, leaving fine law-type and sign disambiguation mostly to real-physics evaluation and refinement.

## 4. Exact Commands to Reproduce Gate B

```powershell
$env:OMP_NUM_THREADS="1"
Set-Location .\sandbox\mujoco_native
$py = "..\..\.venv\Scripts\python.exe"

# 1. Train ~2.0M-param SBI model on RTX 3050 (30k on-the-fly worlds + validation MDN calibration)
& $py -m hidden.train_sbi --episodes 30000 --val-episodes 512 --d-model 160 --nhead 5 --layers 4 --dim-ff 448 --lr 7e-4

# 2. Run all 5 Gate B evaluation suites on strictly held-out machines & withheld combinations
& $py -m hidden.eval_gate_b

# 3. Run Gate B verification unit tests and regenerate overview figure
& $py -m unittest hidden.test_gate_b -v
& $py -m hidden.make_gate_b_figure
```
