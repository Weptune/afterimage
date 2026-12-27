# Proposed Pass 11 Experimental Plan: Per-Scene Unknown Physics Discovery (Awaiting Approval)

**Status:** Design proposal ONLY — **zero training started**.  
**Motivation:** Pass 9B ("Controlled synthetic collision-law recovery") showed that our 3,219-parameter differentiable-physics `UniversalCollisionLaw` can recover one global synthetic viscoelastic law across geometries (`807/1,158` reported, aggregate-only because checkpoints were not archived). However, Codex's independent stress check (`88/1,158` when applying that fixed callback to standard MuJoCo) proved why learning a single global correction is insufficient: **different physical setups obey different contact laws**, and Afterimage must infer *which* physics applies to *this* scene from observed demonstrations alone.

---

## 1. Core Scientific Question
Given visually identical plank courses whose underlying contact physics varies **by scene** (across distinct material/contact law families, including held-out law families never seen during training):
1. Can a **demonstration-conditioned physical context encoder** infer a posterior distribution over latent scene physics from Demo 1 (and optionally Demo 2), driving differentiable physics + collision corrections?
2. Does it beat **both** frozen analytical physics AND a strong non-neural **fitted parametric speed-dependent restitution + slip baseline** on **completely unseen interventions**?
3. Does changing **ONLY the demonstration** (while holding the scene geometry and held-out counterfactual query fixed) causally shift the forecast in the right physical direction?

---

## 2. Independent Simulator Backend & Timestep Convergence Prerequisite
- **No inverse crime:** Generate ALL observations (Demo 1, Demo 2) AND all held-out counterfactual queries in an **independent simulation backend** (e.g., MuJoCo with custom contact/solref/damping/air-drag hooks OR a high-order RK4/event-driven rigid+compliant impact engine completely separate from `torch_course_sim.py`!).
- **Refit from observations, withhold true parameters:** Every method receives ONLY observed 2D tracked points (with realistic noise) + scene background; shipping `learnFilm()` produces the initial geometry/kinematic fit, and ground-truth material/law parameters are strictly withheld.
- **Timestep convergence gate (before claiming mm accuracy!):** Before running any training or scoring, verify `|y(dt) - y(dt/2)|` across every law family and exclude or separately stratify any chaotic multi-bounce regime where reference convergence exceeds `5 mm` (avoiding the Pass 7D `54–103 mm` MuJoCo `dt` chaos pitfall!).

---

## 3. Scene-Varying Physics Families & Split Design (Material Decoupled from Geometry)
Vary **collision law family** and **plank material** independently from **course geometry** (new disjoint seed blocks, never touching reserved panels `<1000`, `2001–2060`, `2101–2160`, `9001–9060`):
- **Training law families (4 distinct families):**
  1. `L0_newtonian_clean` (negative control: standard constant-`e` Newtonian contact — any adaptive model MUST NOT degrade clean Newtonian worlds!)
  2. `L1_viscoelastic_softening` (Tabor/Hertzian speed-dependent restitution softening + compliant slip)
  3. `L2_threshold_deadzone` (low-speed energy-capture / dead-bounce threshold below critical `v_c`, lively above `v_c`)
  4. `L3_asymmetric_spin_grip` (high-spin Magnus/tangential bite amplification on textured rubber surfaces)
- **Held-out law families (NEVER seen in training!):**
  5. `L4_quadratic_air_drag_plus_softening` (hollow ping-pong ball aerodynamic drag + moderate hysteresis)
  6. `L5_rate_hardening_elastomer` (opposite velocity slope from `L1` — tests whether the context encoder genuinely reads the demonstration rather than memorizing `L1`'s sign!)

---

## 4. Required 4-Way Model Comparison & Mandatory Negative Controls

| Method | Description | What It Tests |
|---|---|---|
| **M0: Frozen analytical `course-run.js`** | Shipping 2D physics refit to Demo 1 | Reference baseline |
| **M1: Fitted parametric non-neural law** | Fits 3 physical scalars `(alpha_vn, beta_slip, c_drag)` per scene directly to Demo 1 (+ Demo 2) via differentiable TTO (`torch_course_sim.py`) | Strong zero-training conventional comparator! |
| **M2: Global `UniversalCollisionLaw`** | Unconditioned 3.2K-param neural law shared across all scenes (Pass 9B style) | Must FAIL or compromise across conflicting law families (`L0` vs `L1` vs `L5`)! |
| **M3: Demo-Conditioned Context Encoder + Collision Law** | Lightweight temporal set/GRU encoder reads observed Demo 1 (+ Demo 2) contact residuals `(pred_nom - obs)` → latent physical context distribution `q(z_phys | demos)` (`mu, logvar`) → FiLM-conditioned `UniversalCollisionLaw(x_hit; z_phys)` rolled out through `torch_course_sim.py` | Target novel architecture! |

### Mandatory Diagnostic & Causal Controls
1. **Clean Newtonian Negative Control (`L0`):** Report exact delta vs `M0` on `L0` (must lose `< 1.0 pp`).
2. **Shuffled-Demonstration Control:** Feed `M3` a randomly mismatched Demo 1 from another law family while keeping the scene's fitted geometry fixed — accuracy MUST collapse to or below `M0/M2`, proving `M3` genuinely uses demonstration evidence rather than geometry shortcuts!
3. **Identical-Visible-Demo-1 Twin Pairs:** Pairs with identical visible Demo 1 (`0.00 px` diff) yet different hidden physics (`L1` vs `L5` on an untouched lower plank), verifying `M3`'s `q(z_phys | demo1)` maintains wide epistemic spread → triggers selective Demo 2 → updates `q(z_phys | demo1, demo2)` → rescues a **distinct unseen intervention**!
4. **Demo-Sensitivity Causal Metric:** On identical geometry and identical held-out counterfactual query, measure `||y_hat(demo_A) - y_hat(demo_B)||` vs true `||y_true(law_A) - y_true(law_B)||` to quantify how strongly changing ONLY the demonstration steers the forecast.

---

## 5. Archival & Reproducibility Contract (Mandatory Before Any Claim)
When training is authorized:
- Save ALL checkpoints (`*.pt`) with SHA-256 checksums in `manifest.json` alongside exact train/val/eval seed lists and hyperparameters.
- Save **per-model AND ensemble trajectories** (`trajectories_eval.npz`), visibility masks, and per-request scores (`per_request_scores.jsonl`), explicitly reporting **single physical rollout (`member_0` / median seed)** alongside trajectory-averaged ensemble scores.
- Provide a replay-only script (`--checkpoint-dir`) verifying 100% deterministic reproduction without retraining.
