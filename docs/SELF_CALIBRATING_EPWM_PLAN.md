# Prospective Development Plan: Online Self-Calibration, Multi-Session Amortization, and End-to-End Neural Epistemic World Models (EPWM)

**Date:** 15 December 2026  
**Branch:** `codex/integrated-paper` (descendant of `4715b02`)  
**Status:** Prospective internal development plan committed **before** running any Path 1 or Path 2 experiments.  
**Protected data boundary:** All historical locked cohorts (`A`, `B`, `C`, `D`) and all reserved split namespaces in `afterimage/splits.py` (including four-door `190,000,000–190,999,999`) remain untouched.

---

## 1. Motivation & Core Hypothesis

Our four-rung delayed-question ladder (`4715b02`, pp. 68–69) exposed three fundamental open challenges:
1. **Calibration shift under unseen visual corruption:** On Rung 1 `combined_ood` (`4×4` occluder), frozen calibration-split adaptive planning lost `-13.1 pp` to fixed schedules (`40.3%` vs. `53.4%`) because `28%` OOD false positives violated the frozen `4%` calibration channel.
2. **Calibration economics and silent remapping:** Eight sandbox calibration clicks cost `0.40`, dragging single-session net Q2 down to `0.261` (worse than pure deferral `0.70`), and a silent mid-session button remap collapsed performance to `-28.4%` (`17.8%` wrong repairs).
3. **Hand-supplied symbolic scaffolding above the vision CNN:** Rungs 1–3 still supplied the exact physical rate matrix `PHYS4`, the 24-permutation table `ALL_PERMS`, the 144-state Bayes filter, and exact Bellman DP.

**Overarching Hypothesis:** A single unified **Self-Calibrating Epistemic World Model (EPWM)**—combining (i) **online unlabelled wait-frame self-calibration**, (ii) **multi-session amortization with changepoint remap tracking**, and (iii) **an end-to-end neural fast/slow (`z_world`, `z_inst`) world model planning by imagined multi-step predictive-variance reduction (`BrierGain`)**—can close both open failures and approach the exact 144-state Bayesian ceiling on held-out permutations and disjoint sign patches **without supplying `PHYS4`, `ALL_PERMS`, fault labels, or exact DP**.

---

## 2. Strict Disjoint Splits & Zero-Leakage Contract

- **Visual splits (unchanged from `split_audit.json`, 0 overlap):**
  - Train: `joint-training.npz[:6144]` (6,144 boards)
  - Calibration: `joint-training.npz[6144:]` (2,048 boards)
  - Held-out test: `physical-audit/boards.npz` (2,048 boards, 42 disjoint sign patches)
- **Permutation splits (0 overlap):**
  - Training permutations (`TRAIN_PERM_IDS`): the **16** permutations NOT in `HELDOUT_PERM_IDS`.
  - Deployment permutations (`HELDOUT_PERM_IDS`): the **8** balanced held-out permutations from Rung 2–3.
- **Prospectively held-out unseen visual corruptions (ZERO training or calibration contact):**
  1. `combined_ood`: 1-px shift + $\pm 18$ illum + flicker + `4×4` occluder on all 8 doors + $\sigma=12$ noise.
  2. `blur_dark_ood` (**new second unseen corruption**): $3\times 3$ box blur + severe darkening ($-42$ RGB) + $\sigma=12$ noise + 1-px shift.
- **Honest negative control for online wait-calibration:** `action_only_artifact_ood` where `wait` frames are clean (`noise_stale`) while *acted* frames suffer a motion-triggered `4×4` artifact, breaking the wait-to-acted invariance assumption.

---

## 3. Path 1 — Online Unlabelled Self-Calibration & Multi-Session Amortization (`scripts/epwm_online_cal.py`)

### Part 1A: Online Unlabelled Wait-Frame Self-Calibration (Rung 1 & Rung 3)
- Before running room checks under an unknown visual shift (`clean`, `noise_stale`, `jitter_illum`, `combined_ood`, `blur_dark_ood`, plus negative control `action_only_artifact_ood`), the agent observes $W \in \{0, 4, 8, 16\}$ **unlabelled null-action `wait` frame pairs** (0 change labels, 0 test labels).
- Using a Dirichlet-shrunk empirical update strictly on those $W$ idle pairs, the agent updates its null bin distribution $\hat{d}_0^{\text{online}}$ AND conservatively inflates its positive-bin uncertainty $\hat{d}_1^{\text{online}}$ in proportion to observed null false-positive mass (`excess_fp = sum(d0_online[2:]) - sum(d0_cal[2:])`), automatically softening belief updates when the camera is corrupted.
- **Primary metrics:** Delayed-mixture skill, Q1 MSE, Q2 raw/net/wrong/defer, Q3 accuracy, and paired 2,000-resample layout-clustered 95% CIs vs. frozen `pooled_id` and strongest fixed schedule.
- **Success criterion:** Preserves in-distribution (`noise_stale`, `jitter_illum`) performance within `±1.5 pp` while substantially reducing or reversing Rung 1's `-13.1 pp` `combined_ood` adaptive-vs.-fixed loss AND improving `blur_dark_ood` without any OOD training or test labels.

### Part 1B: Multi-Session Amortization & Silent-Remap Changepoint Tracking
- Multi-room sessions of $K = 16$ consecutive rooms (`N = 256` paired sessions × 3 saved PU CNN seeds under `noise_stale`, equal-price `0.05` buttons) sharing a held-out permutation $\pi$:
  - **S1 (Amortized stable session):** Compares (a) amortized 8-click sandbox cal (`0.40/K` per room), (b) **zero-sandbox self-bootstrapping** (starting from uniform 24-perm prior with `C = 0` and carrying the cross-room mapping posterior across rooms $k = 1 \dots 16$!), and (c) pure deferral (`0.70`), locating the exact break-even $K^*$ where cumulative net Q2 reward beats `0.70`.
  - **S2 (Mid-session silent remap):** At a random room $k_{\text{remap}} \sim \text{Uniform}\{5, \dots, 10\}$, buttons silently re-permute to a derangement $\pi_2 \neq \pi_1$. Compares:
    1. Frozen post-cal mapping (blind to remap)
    2. **Changepoint Epistemic Tracker** (per-room remap hazard $\gamma = 0.05$ mixing the carried mapping posterior with uniform $1/24$, updating automatically from room observations without any remap signal!).
  - **Primary metrics:** Pre-remap vs. post-remap skill, recovery latency (rooms after remap to exceed 65% skill / 90% Q3), wrong-repair rate in the 3 rooms after remap, and 16-room mean net Q2 reward.

---

## 4. Path 2 — End-to-End Neural Self-Calibrating Epistemic World Model (`scripts/epwm_neural.py`)

Removes ALL hand-supplied `PHYS4`, `ALL_PERMS`, 144-state Bayes filter, and exact Bellman DP:
- **Inputs at every step:** Opaque button ID $u_t \in \{0,1,2,3\}$ (one-hot) + continuous visual change-response summary from the frozen zero-label `FullBoardChangeCNN-PU` (trained with 0 change labels) + room-reset flag (no fault labels, no permutation labels, no `PHYS4`).
- **Training data:** Unlabelled multi-room interaction episodes (8-click calibration + 2–3 diagnostic checks per room across the **16 training permutations** and **6,144 training boards**, random exploration actions, 3 random seeds on RTX 3050 CUDA). Zero exposure to the 8 held-out deployment permutations, 42 test sign patches, or `combined_ood` / `blur_dark_ood`!
- **Matched Neural Architectures Compared:**
  1. **`Passive-GRU-WM`:** Standard single-state recurrent world model trained on next-action consequence prediction (no fast/slow split, no online wait calibration; executes best learned fixed schedule or greedy 1-step IG).
  2. **`Flat-Transformer-WM`:** 2-layer causal Transformer over the interaction sequence trained on identical data.
  3. **`EPWM-NoSelfCal`:** Factorized fast/slow neural epistemic world model:
     - Slow **slot-equivariant instrument encoder** $z_{\text{inst}}$ summarizing cross-room `(u, obs)` evidence into per-button functional embeddings (invariant/equivariant to button permutation!),
     - Fast **within-room latent world state** $z_{\text{world}}$ updated across checks inside the current room,
     - **Neural consequence predictor** $\hat{q}(u' \mid z_{\text{world}}, z_{\text{inst}})$ + **neural latent transition head** $\hat{z}'_{\text{world}} = f(z_{\text{world}}, z_{\text{inst}}, u, \hat{o})$ allowing **multi-step imagined rollouts maximizing expected predictive-variance reduction (`BrierGain`)**!
  4. **`EPWM-Full` (Ours):** Adds **online unlabelled wait-frame statistics** (empirical mean & quantiles of $W=8$ idle `wait` pairs in the current room) directly into the neural epistemic update & consequence head, trained with randomized synthetic noise-inflation augmentation (without ever seeing the `4×4` occluder or `blur_dark_ood`!) so it generalizes zero-shot to unseen visual corruptions!
- **Readout contract (identical across all 4 neural models):**
  - **Q1 (Forecast):** 100% zero-label native consequence prediction $\hat{q}(u)$!
  - **Q2 (Repair/defer) & Q3 (Counterfactual restoration):** Lightweight linear/MLP readout heads fitted strictly on the 16 training permutations & training boards (zero contact with held-out permutations or test boards), explicitly disclosed and held identical across all 4 neural comparators!
- **Benchmarked against:** Strongest fixed schedule, independent replay, AND our exact 144-state Bayesian ceiling (quantifying the exact neural-to-Bayes optimality gap!).

---

## 5. Verification, Paper Integration & Artifacts

- All results archived under `docs/evidence/epwm-self-cal/` (split/perm manifests, JSON metrics, model checkpoints with SHA-256 hashes, NumPy-only verifier `scripts/check_epwm.py`, unit tests `tests/test_epwm.py`).
- Publication figures (`paper/make_epwm_figures.py`), integrated into `paper/main.tex` → `paper/main.pdf`, visually inspected page-by-page, and committed locally on `codex/integrated-paper`.
