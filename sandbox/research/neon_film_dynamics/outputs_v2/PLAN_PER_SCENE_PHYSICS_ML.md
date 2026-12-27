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

---

## 6. Stage-1 Training-Free Headroom Gate Results (Pass 11, Zero Training)

Before authorizing any GPU training, we executed the training-free Stage-1 benchmark (`pass11_per_scene_headroom.py`, `pass11_stage_b_joint_diagnostic.py`, `pass11_stage_b_coopt_oracle.py`) in an independent continuous-time SI RK4 engine (`42/42` worlds verified `<= 5.0 mm` between `dt=1/2400 s` and `dt/2=1/4800 s`, `0.0000 mm` on all 4 contact laws and `0.0146 mm` on RK4 air drag):

1. **Stage A (Isolated Dynamics, Matched Exact Geometry) — CLEARS the Pre-Registered `>= +10 pp` Gate:**
   - **Core matched laws (`L0_constant`, `L1_softening`, `L5_hardening`, N=120 across 10 layouts):** `M0_1demo = 32.5%` (`111.3 mm`) → `best(M1) = M1_global_2demo = 66.7%` (`13.8 mm`, `1.28 s` fit) → **`Oracle_same_backend = 90.0%` (`0.0 mm`)** → **Recoverable headroom = `+23.33 pp` (95% CI `[+11.67, +35.00 pp]`, `Oracle >= 80%`)**.
   - **Unseen nonlinear law (`L2_threshold_spin` on 6 disjoint new layouts, N=24):** `M0 = 4.2%` → `best(M1) = M1_per_surf_2demo = 29.2%` (`49.0 mm`) → **`Oracle_same_backend = 95.8%` (`0.0 mm`)** → **Recoverable headroom = `+66.67 pp` (95% CI `[+41.67, +91.67 pp]`)**.
   - **Declared unsupported free-flight stress test (`L4_air_drag`, N=24):** Contact-only `Oracle_same_backend = 0.0%` (`98.2 mm`), confirming empirically that free-flight forces MUST be modeled separately from contact-only callbacks.
   - **Local-Hidden-Law Twins & Causal Controls (6 matched identical-Demo-1 pairs):** `0.0 mm` Demo-1 diff, `0.0 mm` negative-control Clip-2 diff (5/6 pairs; distributional Energy Score remains wide & unchanged), `126–1,015 mm` distinguishing Clip-2 diff → `M1_per_surface` recovers signed direction cosine `0.980–0.998` on 4/6 pairs (`6.2–31.8 mm` matched vs `104–236 mm` swapped) and collapses Energy Score sharply (`63.3 → 17.9`, `6.9 → 2.3`, `9.9 → 2.1`, `5.2 → 2.9 mm`).

2. **Stage B (Noisy Observations & Fitted Geometry) — Critical Architectural Prerequisite Discovered:**
   - Bolting ANY contact law onto **frozen Newtonian `learnFilm()`** collapses (`OrFrozen = 27.8%` on `L0/L1/L5`, `0.0%` on `L2`, losing to `M0 = 38.9%`) because shipping Newtonian `learnFilm()` cannibalizes kinematic & geometric nuisance parameters (`2.92×` drag inflation on `L1`, `1.67°` gravity tilt & `0.184` bite distortion on `L5`, `1.54°` tilt & `0.176` bite distortion on `L2`, vs `0.09°` & `1.04×` on `L0`).
   - Replacing frozen `learnFilm()` with **differentiable visual-`plankAt()` + kinematic/contact joint co-optimization** (`pass11_stage_b_coopt_oracle.py`, `58/58` planks detected visually) immediately rescues Stage B: `L1` Oracle jumps `4.2% → 54.2%`, unseen `L2` Oracle jumps `0.0% → 56.2%` (median peak **`156.7 mm → 4.9 mm`**!), and `L0` shows zero regression (`58.3%` across `M0/M1/Oracle`), opening `+25.0 pp` (`[0.0, +50.0]`) Stage-B headroom on `L2` (`+6.94 pp` on `L0/L1/L5`).

3. **Concrete Conditioned Residual Architecture Proposal (Ready When GPU Training Is Authorized):**
   - **Per-surface vs global latent comparison (mandatory ablation):** Encode per-contact residual tuples `(surf_id, vn_in, vt_in, spin_in, obs_pos_err, obs_vel_err)` from Demo 1 (+ Demo 2) with a lightweight set/attention encoder producing BOTH a global context `z_global` AND per-surface posteriors `q(z_surf_k | demos)` (testing `per-surface` vs `global-only` directly on local-hidden-law twins!).
   - **Clean zero-correction option:** Gated residual output `g(z) * f_theta(x_hit; z)` initialized with `g(0) = 0` plus an explicit `L0` zero-correction prior so clean Newtonian scenes experience `< 0.5 pp` degradation.
   - **Separate free-flight force head:** Optional scalar aerodynamic drag coefficient `c_drag(z_global) >= 0` integrated inside flight steps (kept strictly distinct from contact callbacks so `L4_air_drag` is no longer unsupported).
   - **Joint Stage-B inference:** Always run differentiable joint refinement of visual plank geometry `(d_h, d_w, d_lo, d_hi)` + `(d_e, d_log_drag, d_log_g)` WITH the conditioned residual (never freezing Newtonian `learnFilm()` nuisances!).
   - **Strict archival contract:** Save exact train/val manifests, SHA-256 checkpoint digests, per-member single-world physical rollouts, visibility masks, and full row-level scores.

---

## 7. Pass 12 Training-Free Follow-Up Results (Free-Flight Drag, Stage-B Twins & Stage-B Geometry Gate)

1. **Separate Free-Flight Drag Branch Verified on BOTH Stage A & Stage B (`pass12_freeflight_drag_branch.py`, `pass12_stage_b_drag_test.py`):**
   - **Stage A:** `L4_air_drag` Oracle jumped `0/36 (0.0%) → 36/36 (100.0%, 0.2 mm)`; training-free `M1_plus_freeflight_drag_2demo` (`819 ms` fit, est `c_drag = 0.315` vs `0.350`) jumped `58.3% → 86.1%` (`95.8%` standard 4q; `33.3% → 66.7%` on OOD `+14 cm` long-flight drops), with **`c_drag = 0.0` on all `6/6` `L0` negative controls** (`36/36 = 100%`).
   - **Stage B (fitted `learnFilm()` geometry + `0.25 px` noise):** Restoring Newtonian `learnFilm()`'s `-2.1%..-7.4%` gravity shrinkage via co-optimized `g_mult` + `c_drag >= 0` recovers median `c_drag = 0.270` on `L4` (`0.015` on `L0`), lifting `L4` accuracy `6×` over shipping `learnFilm()` (`8.3% → 50.0%`, **`+33.3 pp`** over contact-only `M1` on OOD long-flight drops) with **`0.0 pp` penalty on `L0` (`58.3%` vs `58.3%`)**.
2. **Stage-B Identical-Demo-1 Twins Verified with ZERO GT Geometry or `h_idx` (`pass12_stage_b_twins.py`):**
   - Training-free `M1_per_surface` achieved median signed direction cosine **`0.956`** (`4/6` pairs `> 0.5`), halving median peak error vs `M1_global` (`53.5 mm` vs `105.2 mm`) and beating swapped evidence `4×` (`212.1 mm`), while our observable-only Bayesian posterior (discovering hidden surfaces from `hit_query − hit_demo1`) stayed wide on Demo 1 (`ES 25.0 mm`) and Negative-Control Clip 2 (`ES 24.8 mm`) and cut Energy Score `-52%` (`12.0 mm`) on Distinguishing Clip 2.
3. **Updated Pre-Training Decision Gate (Pass 13 — STAGE B CLEARS `>= +10 pp` GATE!):**
   - Pass 13 (`pass13_stage_b_breakthrough.py`, `pass13_stage_b_full_36courses.py`, `pass13_stage_b_visual_drag.py`) diagnosed and solved the Stage-B ceiling via (a) Phase-0 law-invariant contact-line, bounce-cusp & Plank-0 rolling-drag snapping (`dn_px`: `0.752 → 0.053 px`, `14.2×` reduction!), (b) Phase-1A causal plank-by-plank 1D grid basin search (`~150 ms`, eliminating multi-bounce overshoot local minima), (c) decoupled material-then-visual-endpoint Adam with CosineAnnealingLR, and (d) observable rigid start transform for moved Plank 0.
   - **Full 36-Course Stage-B Panel (exact Stage-A denominator, `0.25 px` noise, ZERO GT geometry):**
     * **Core (`L0/L1/L5`, `N=120`, 30 units):** `P13_M0 = 41.7%` → `best(M1) = 50.0%` (`29.9 mm` med) → **`P13_Oracle = 69.2%` (`12.9 mm` med)** → **`+19.17 pp` (`95% CI [+7.50, +30.83 pp]`) — CLEARS GATE!**
     * **Unseen nonlinear `L2` (`N=24`, 6 layouts):** `P13_M0 = 20.8%` → `best(M1) = 37.5%` → **`P13_Oracle = 91.7%` (`10.6 mm` med / `3.8 mm` mean!)** → **`+54.17 pp` (`95% CI [+25.00, +83.33 pp]`) — CLEARS GATE!**
     * **Pure unseen-layout replication (zero tuning, `N=48` Core / `N=8` `L2`):** Core **`Oracle = 79.2%` (`7.8 mm`)** vs `M1 = 60.4%` → **`+18.75 pp` (`[+4.17, +35.42 pp]`)**; `L2` **`Oracle = 100.0%` (`8/8`)** vs `M1 = 37.5%` → **`+62.50 pp` (`[+25.00, +100.00 pp]`) — BOTH CLEAR GATE!**
     * **Stage-B `L4_air_drag` (`pass13_stage_b_visual_drag.py`, `826 ms` fit):** Unified Phase-0 visual frontend + drag branch lifts `L4` standard 4q to **`70.8%` (`21.9 mm`)** vs contact-only `45.8%` (**`+25.00 pp`, CI `[+12.50, +37.50 pp]`**, `+58.3 pp` over shipping `learnFilm()`), with median `c_drag = 0.006` and `0.0 pp` standard-query tax on `L0` negative controls!
4. **End-to-End Real Decoded H.264 Video Confirmation (Pass 15 — ZERO GT Tracks/Geom, `40` MP4s Each):**
   - **Real Decoded Frontal `1280×800` H.264 (`pass15_decoded_frontal_nonnewtonian.json`, `N=80`):** Clears the `>= +10 pp` headroom gate end-to-end on real decoded MP4s — **`+17.50 pp` all 5 laws (`95% CI [+3.75, +33.75]`, Oracle `55.0%, 25.4 mm`)** and **`+21.88 pp` non-Newtonian 4 laws (`95% CI [+4.69, +42.19]`, Oracle `57.8%, 23.6 mm`; `L5`/`L2` Oracle `62.5%`; training-free `L4` `M1+drag = 62.5%` = Oracle)**!
   - **Severe-Oblique `±15°/±10°/±5°` H.264 Stress Test (`pass15_decoded_oblique_parallax_fix_nonnewtonian.json`, `N=80`):** Honest boundary condition — 3D plank-depth (`±6 cm` in `y`) smears homography-warped plank edges by `12.4–17.6 px`, capping severe-oblique Oracle at `10.0%` (`12.5%` non-Newtonian) even with 30 ms `y=0` Plank-0 edge sweep (vs `55.0%` frontal). Keep frontal mode for near-frontal footage and solve downstream oblique plank-depth parallax before claiming 30 mm non-Newtonian severe-oblique accuracy.
   - **Real Decoded Unwarped Frontal `1280×800` H.264 (`pass16_frontal_unwarped_and_js_fitter.json`, `N=80`):** Removing unnecessary card homography warping on frontal cameras lifts Oracle to **`63.8%` (`51/80`, `21.6 mm` med)** across all 5 laws (**`+17.50 pp`, 95% CI `[+5.00, +32.50]`**) and **`64.1%` (`20.9 mm` med; `L2 = 93.8%` [`15/16`, `11.4 mm`]!!)** on non-Newtonian 4 laws (**`+21.88 pp`, 95% CI `[+6.25, +39.06]`**), while our 100% pure-JS browser-loadable `nonnewtonian_m1_fitter.mjs` (`v1.2.0`, `55 ms` V8, `0.000000 mm` Python parity) achieves **`62.5%` (`22.4 mm`)** on `L4_air_drag` (`+12.5 pp` over shipping), lifts shaky+CRF-32 non-Newtonian H.264 **`10.0% → 35.0%` (`+25.0 pp`, `[+11.2, +38.8]`)**, and solves **Real Decoded H.264 Identical-Demo-1 Twins** (`24` MP4s, `18.4 ms` V8!) with **`6/6` (`100%`) signed direction cosine `> 0.5` (`0.939` med)**, `37.0 mm` matched vs `155.4 mm` swapped (`4.2×`), and Energy Score **`14.00 → 14.00 (neg C2) → 10.61 mm (dist C2)`**!
   - **Go/No-Go Verdict: GREEN LIGHT** for authorized-later GPU training of `M3` directly atop the Pass 13–17 Phase-0 contact-snapped + causal-grid + decoupled co-opt architecture!

---

## 8. Pass 18 Family-Blind Feasibility Confirmation & Bounded Local `M3` Pilot Proposal *(Awaiting Owner Authorization — Zero Training Started)*

On `12` brand-new paired independent base layouts (`88000`-series, `60` courses, `N=240`, `pass18_feasibility_manifest.json`), with ALL deployable methods **100% family-blind** (zero `if law == 'L4'` routing) at matched `maxEvals = 220` and bootstrapped strictly by the `12` independent base layouts:
- Our family-blind 3-branch non-neural bank (`M1_Bank_ThreshDrag`, `91.9 ms` V8) jumped `L2_threshold_spin` `33.3% → 60.4%` (`+27.08 pp`, `[+10.42, +45.83]`), shrinking residual `L2` headroom to `+8.33 pp`.
- **Substantial observably distinguishable headroom STILL persists against `M1_Bank_ThreshDrag`:** **`+17.08 pp`** all-5 (`95% CI [+7.50, +27.50]`, `48/48` rescues distinguishable) and **`+20.31 pp`** non-Newtonian (`95% CI [+9.38, +31.25]`, `43/43` distinguishable — led by `L1_softening +37.50 pp`, `L5_hardening +22.92 pp`, `L4_air_drag +12.50 pp`, `L2 +8.33 pp`), while `M1_Bank` paid a `-6.25 pp` false-branch tax on `L0_constant`!

### Bounded Local `M3` Pilot Specification (Requires Owner Sign-Off Before Any Training)
1. **Architecture (`~18K–35K` parameters, CPU/RTX 3050 friendly, browser-exportable to ONNX/JS):**
   - **Differentiable Physics Backbone:** Pass 13/18 Phase-0 contact-snapped visual world (`contact_geometry_snapper.mjs` v1.1.0) + continuous-time differentiable contact & RK4 free-flight simulator.
   - **Per-Surface Context Encoder + Zero-Correction Gate:** Permutation-invariant set encoder reading Demo-1 (+ Demo-2) contact residual tuples `(surf_id, vn_in, vt_in, spin_in, pos_err, vel_err)` -> global latent `z_global` + per-surface posterior `q(z_surf_k | demos)` (`mean, logvar` for multi-hypothesis sampling when evidence is ambiguous!). Output `g(z_surf_k) * f_theta(x_hit; z_surf_k)` initialized at `g(0) = 0` with explicit `L0` zero-correction penalty (`< 1 pp` tax on `L0`).
   - **Separate Free-Flight Force Head:** `c_drag(z_global) = softplus(h_drag(z_global))` integrated strictly in flight steps (zero coupling to contact callbacks).
   - **Conventional Fallback:** If `M3` demo reconstruction RMS exceeds `M1_Bank_ThreshDrag` RMS on the observed clips, fall back cleanly to `M1_Bank_ThreshDrag`!
2. **Preregistered Two-Track Holdout Policy (Never Mixing Both in One Claim!):**
   - **Track A (Known Family, Unseen Parameters & Layouts):** Train on `L0, L1, L5, L2(v_c ∈ [0.85, 1.25]), L4(c_drag ∈ [0.20, 0.50])`; validate on disjoint layouts + shifted parameter ranges.
   - **Track B (Held-Out Family Transfer):** Hold `L2_threshold_spin` 100% out of training; test few-shot adaptation from Demo 1 + Demo 2 alone.
3. **Bounded Compute, Data & Seed Budget (Local RTX 3050 4 GB — Zero Paid Cloud Compute):**
   - **Training Seeds:** Disjoint development layouts `89000–89399` (`240` layouts × `5` laws = `1,200` synthetic courses, strictly disjoint from `88000` validation panel and ALL reserved panels `<1000`, `2001–2060`, `2101–2160`, `9001–9060`).
   - **Validation Panel:** Frozen `12`-layout paired `88000` manifest (`pass18_feasibility_manifest.json`, `N=240`) + Pass 18B `8`-pair strict twins (`48` rendered H.264 MP4s).
   - **Training Runs:** `3` seeds (`101, 102, 103`), `<= 40` epochs, `< 1.2 GB` VRAM on local RTX 3050 (`~25–40 min` total per track), single-query inference cost target `< 15 ms` CPU / `< 120 ms` total demo-to-forecast matching `M1_Bank_ThreshDrag` (`92 ms`).
   - **Stopping & Kill Criteria:** Early-stop on held-out `88000` validation 30 mm pass rate & continuous trajectory error; **reject / do not ship `M3`** if (a) 3-seed mean fails to beat `M1_Bank_ThreshDrag` (`50.0%` all-5 / `47.9%` non-Newtonian) by `>= +5 pp` with positive 12-layout cluster bootstrap CI, OR (b) `L0_constant` degrades by `> 2.0 pp` vs `M1_LinearDrag` (`64.6%`), OR (c) negative-control twin false certainty exceeds `0%`.
   - **Strict Archival Contract:** Save train/val manifest SHA-256, every seed's exact `.pt` checkpoint + SHA-256, per-member single-world physical rollouts, visibility masks, and complete row-level JSON scores.
