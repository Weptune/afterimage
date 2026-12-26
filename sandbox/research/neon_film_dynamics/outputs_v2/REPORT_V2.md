# Afterimage Neon ML Research — Follow-Up Report v2 (Passes 1–4)

**Branch:** `research/neon-film-dynamics` (isolated clone `<research checkout>`, verified against base `03ffdfa`; primary checkout `<main checkout>` and all prior `data/` + `outputs/` artifacts left untouched).  
**Hardware:** NVIDIA RTX 3050 Laptop GPU (4.29 GB VRAM, PyTorch `2.6.0+cu124`) + local CPU, MuJoCo `3.17.0` (`dt=1/38400`), Node `v24.5.0`.  
**Scope honesty:** Every track-level split uses synthetic MuJoCo physics; rendered-video validation uses synthetic H.264 clips tracked through shipping `mcp/film.mjs` `readFilm()`. **No real phone footage was collected or tested.**

---

## 1. Executive Summary & Headline Results

1. **Audit repair & direct-vs-physics verdict (Pass 1 & 3A):**
   - Exact paired checkpoint replay (`pass3a_paired_replay.json`) confirmed that the legacy epoch-10→11 risk-label switch halted `FilmDynamicsNet("direct")` at epochs 8–10 (`pk ~199–263 mm`). Fixing selection (`fixed_traj`, ep 40–53) halved peak error (`~115–137 mm`) yet still left `direct` at **`0.5%` train / `0.0%` `dev_id` / `0.0%` `dev_ood`** (`all30`).
   - Even after fixing the architecture bottleneck itself with **`DirectFourierGRU`** (`1.49M` params, multi-scale Fourier time basis + 2-layer BiGRU velocity integrator, exact `0.00 mm` `t=0` anchor — passing **`8/8`** on the overfit sanity check at `15.08 mm` median peak), its 3-seed ensemble reaches only **`8.3%` (`103.1 mm`)** on `dev_id` and **`0.0%` (`244.6 mm`)** on `dev_ood` — **`-61.5 pp` / `-58.3 pp` below frozen analytical physics**.
   - For `physics_residual`, later checkpoints (`fixed_traj`, `final55`) **overfit OOD**, dropping `dev_ood` from `58.5%` (`legacy`) to `55.4%` (`fixed_traj`) and `54.4%` (`final55`).

2. **Root cause of the 238 previously-contacted failures & Demo-1 recovery (Pass 1 & 3C):**
   - Auditing MuJoCo physical contacts (`pass1_contact_audit.json`, `pass3c_collision_anatomy.json`) revealed why `nom_hit_untouched` fired `101` (`dev_id`) and `124` (`dev_ood`) times on previously-contacted queries: **100% (`101/101`) on `dev_id` and `87.9%` (`109/124`) on `dev_ood` had `n_surfaces_added > 0`**.
   - Across all answered 1-film failures (`133` `dev_id`, `182` `dev_ood`, `145` `dev_unfamiliar`), **37% (`49/133`) on `dev_id` and `32%` (`58/182`) on `dev_ood`** hit a user-clicked `added` surface that **raw untruncated Demo 1 had already touched** (`min_abs_d < 2.2r`)—either because `learnFilmCourse` truncated the late clip, dropped a brief bounce, or duplicated an already-fitted surface (`60032`, `60056`). Only `26%` (`dev_id`) / `23%` (`dev_ood`) hit a genuinely uncontacted surface; the remaining `37–45%` occurred on all-fitted surfaces (parameter coupling, tips, scale, multi-bounce drift).
   - **Pure-physics Demo-1 recovery (`Demo-1 Refit v2` — twin inheritance + contact-snapped untruncated Demo-1 refit, strictly self-gated on Demo-1 residuals, zero Demo 2, zero training)** delivered monotonic wins across **all three held-out splits**: **`+17/-1` across 1,200 queries** (`dev_id +1.88 pp`, `dev_ood +1.04 pp`, `dev_unfamiliar +0.83 pp`; non-negative 95% CI on all 3 splits).

3. **Differentiable physics & collision-level neural world models (Pass 3C):**
   - We built **`torch_course_sim.py`**, a machine-precision differentiable PyTorch port of shipping `sandbox/src/course-run.js` (**`0.0000 mm` median / `0.0000 mm` p90 parity across 468 `dev_id` queries**, **`1.66e-11` to `6.21e-10` autograd accuracy vs finite differences**).
   - **Important simulator discovery:** MuJoCo's `solref` config `p["e"]` has a systematic **`~+0.075` effective restitution offset** relative to Newtonian `course-run.js`, and fitted `drag_fit` is tightly coupled with fitted ramp angle `w_fit`—so naive supervised ridge (`SimpleCollisionRidge`) collapsed OOD (`58.3% -> 42.9%` `dev_ood`, `34.6% -> 10.8%` `dev_unfamiliar`).
   - **Iteration #1 (`CollisionPhysicsNet`, `185K` params):** End-to-end differentiable physics backprop on scene-level parameter deltas + collision impulse MLP overfit cleanly fitted courses (`dev_id 69.8% -> 67.9% [+4/-13]`, `dev_ood 58.3% -> 57.9% [+6/-8]`, `dev_unfamiliar 34.6% -> 27.5% [+8/-25]`).
   - **Iteration #2 (`UniversalCollisionLaw`, `3,219` params):** Freezing all fitted geometry/global parameters (`0.00 mm` pre-bounce drift) and learning strictly a **purely local, dimensionless impact impulse law** `(Froude, slip, angle, e, drag, grip, turn, slope, tip, edge_dist, r_m) -> (d_up, d_along, d_spin)` cured OOD overfitting and became the **only neural dynamics model with non-negative 3-seed ensemble performance across all three splits**: `dev_id 69.8% -> 70.2% (+3/-1)`, `dev_ood 58.3% -> 58.8% (+3/-1, pk 17.3 -> 17.1 mm)`, `dev_unfamiliar 34.6% -> 34.6% (+4/-4)`. **Honest verdict:** `+0.42 pp` is too small (within noise) to justify shipping neural weights over frozen `course-run.js`.

4. **Selective 2nd-clip acquisition, independent dual-clip gate, & active release design (Pass 1, 2, 3B, 3D, 3E):**
   - **Information-theoretic necessity (Pass 3B):** Constructed **8 explicit paired MuJoCo ambiguity worlds** (`pass3b_ambiguity_pairs.json`, `ambiguity_pairs.png`) with **`0.00000 px`** Demo-1 difference yet **`73.5–1255.0 mm`** counterfactual divergence (resolved by Demo 2 with `37.4–217.4 mm` separation).
   - **3-mode acquisition comparison (Pass 2):** Zero-fit **`binary_nom_hit_untouched`** (`query_ok & nom_hit_untouched`) is the **only** policy whose one-sided 95% lower confidence bound vs `always_two` clears `-2.0 pp` on both splits in Single-Q and Online-Sequential (routed-only) modes: `77.3%` (`1s-lo -1.67 pp`, saving `73.8%` single-q / `67.5%` online courses) on `dev_id` and `65.4%` (`1s-lo -0.83 pp`, saving `65.2%` single-q / `45.0%` online courses) on `dev_ood`.
   - **Active release design (`Pass 3D-v2` — Safe-Range Query-Aware `tellsMost`):** Restricting `tellsMost()` to safe non-stalling candidate release fractions `{0.30, 0.45, 0.50, 0.58, 0.72}` (strictly disjoint from evaluation starts `{0.35, 0.65, 0.80}`) and passing the actual flagged counterfactual queries (`asks`), gated by our independent dual-clip replay gate `safe_second_fit.mjs`, pushed **`dev_ood` to `68.5%` strict (`+51/-2`, `+10.2 pp` over 1-film, `+4.4 pp` over `always_two(fixed 50%)`, `+2.71 pp` over `binary + fixed 50%`)** and **`70.0%` legacy (`+58/-2`)**, while achieving **`77.7%` (`+39/-1`)** on `dev_id`—**`702/960 (73.1%, +90/-3)` combined**, beating `always_two` by `+2.8 pp` while saving `65–74%` of second clips!
   - **Fresh 16-course H.264 rendered video (`60012..60027`, 96 queries, real `readFilm()` tracker):** `always_one 47.9% (46/96)` → `binary_rule + strict gate 57.3% (55/96, +12/-3, 39/96 asks, 7/16 online courses)` → `always_two strict gate 60.4% (58/96)` / `legacy 61.5% (59/96)`. Independent dual-clip gate caught `seed=60012` (`clip2_rms=5.68 px`, `clip2_max=34.1 px`) that legacy pooled residual missed.
   - **Noisy-user-input ablation (`dev_id`, `±3 px` start, `±4 px / ±1.5°` move drag):** Moved-plank accuracy drops steeply (`23.8%`, underscoring UI snapping importance), yet `binary_nom_hit_untouched` still beats both `always_one` (`42.9% -> 47.5%`, `+23/-1`) and `always_two` (`45.6%`, `+30/-17`) while saving `73.5%` of second clips.

---

## 2. Master Headline Comparison Table

### A. 1-Film Counterfactual Dynamics (All-30mm Pass Rate)

| Method | Params | `dev_id` (480q) | `dev_ood` (480q) | `dev_unfamiliar` (240q) | Net vs Frozen (All Held-Out) | Verdict |
|---|---:|---:|---:|---:|---:|---|
| `DirectNeural` (`legacy`, ep 8–10) | 602K | 0.0% (pk 219mm) | 0.0% (pk 415mm) | — | -64.1 pp | Broken selection + underfitting |
| `DirectNeural` (`fixed_traj`, ep 40–53) | 602K | 0.0% (pk 114mm) | 0.0% (pk 246mm) | — | -64.1 pp | Halved pk err, still 0% all30 |
| `DirectFourierGRU` (repaired, 8/8 ovf) | 1.49M | 8.3% (pk 103mm) | 0.0% (pk 245mm) | — | -59.9 pp | Capacity fixed; 200c insufficient |
| `SimpleCollisionRidge` (inside physics) | ~80 | 66.5% (+10/-26) | 42.9% (+8/-82) | 10.8% (+3/-60) | -147 net | Breaks coupled fits / `solref` shift |
| `PhysicsResidual` (`legacy`, ep 11–24) | 652K | 69.6% (-0.21pp) | 58.5% (+0.21pp) | — | 0 net (+7/-7) | Neutral |
| `PhysicsResidual` (`fixed_traj`, ep 28–41) | 652K | 67.7% (-2.08pp) | 55.4% (-2.92pp) | — | -24 net | Overfits OOD |
| **`Analytical Frozen` (shipping)** | **0** | **69.8% (335)** | **58.3% (280)** | **34.6% (83)** | **Baseline** | **Strong default** |
| `CollisionPhysicsNet` (3-seed diff-phys) | 185K | 67.9% (+4/-13) | 57.9% (+6/-8) | 27.5% (+8/-25) | -28 net | Scene/geom deltas overfit |
| **`UniversalCollisionLaw` (3-seed diff-phys)** | **3.2K** | **70.2% (+3/-1)** | **58.8% (+3/-1)** | **34.6% (+4/-4)** | **+4 net (+10/-6)** | **Best neural; too small to ship** |
| **`Demo-1 Refit v2` (physics recovery)** | **0** | **71.7% (+10/-1)** | **59.4% (+5/-0)** | **35.4% (+2/-0)** | **+16 net (+17/-1)** | **Recommended 1-film upgrade** |

*Unfamiliar geometry family breakdown (`dev_unfamiliar`, 40 courses): `zigzag_4plank` `81.0%` (68/84), `steep_rebound` `10.7%` (9/84), `extreme_contrast` (oblique ±11° yaw / ±7° pitch + rubber/felt) `8.3%` (6/72).*

### B. Selective 2-Film Acquisition, Active Release Design, & Rendered H.264 Video

| Pipeline | `dev_id` (480q) | `dev_ood` (480q) | Fresh H.264 Video (16c, 96q) | Noisy UI (`dev_id`, 480q) | 2nd Clips Saved (Single-Q) |
|---|---:|---:|---:|---:|---:|
| `Always-One` (frozen) | 69.8% (335) | 58.3% (280) | 47.9% (46/96) | 42.9% (206) | 100.0% |
| `Always-Two` (fixed 50%, legacy) | 76.5% (367) | 64.2% (308) | 61.5% (59/96) | 45.6% (219) | 0.0% |
| `Always-Two` (fixed 50%, strict gate) | — | — | 60.4% (58/96) | — | 0.0% |
| `Binary Rule` (fixed 50%, legacy/strict) | 77.3% (371, 1s-lo -1.67pp) | 65.4% (314, 1s-lo -0.83pp) | **57.3% (55/96, +12/-3)** | **47.5% (228, +23/-1)** | **65–74%** |
| `Refit v2 + Binary` (Opt A / Opt B) | **77.5% (372)** / 76.7% | 65.4% (314) / **65.4% (155 asks)** | — | — | **73.8–78.8% / 67.7%** |
| `Binary + 0.5-ms Contact Advisor` (strict) | 77.9% (374, +42/-3) | 65.4% (314, +37/-3) | — | — | 65–74% |
| **`Binary + Safe QA tellsMost` (strict gate)** | **77.7% (373, +39/-1)** | **68.5% (329, +51/-2)** | — | — | **65–74%** |
| `Binary + Safe QA tellsMost` (legacy) | 77.7% (373, +39/-1) | **70.0% (336, +58/-2)** | — | — | 65–74% |

---

## 3. Visual Artifacts (`outputs_v2/`)

- [fig1_failure_anatomy_and_1film.png](fig1_failure_anatomy_and_1film.png): Root-cause failure anatomy across `dev_id`, `dev_ood`, `dev_unfamiliar` and full 1-film architecture comparison.
- [fig2_acquisition_advisor_video.png](fig2_acquisition_advisor_video.png): Selective 2nd-clip CIs vs `-2.0 pp` bound, Active Release Advisors & Refit v2 synergy, and fresh 16-course H.264 real-tracker results.
- [fig3_paired_replay_audit.png](fig3_paired_replay_audit.png): Exact paired checkpoint selection replay (`legacy` vs `fixed_traj` vs `final55`) and repaired `DirectFourierGRU`.
- [ambiguity_pairs.png](ambiguity_pairs.png): Explicit paired MuJoCo ambiguity worlds (`0.00000 px` Demo-1 diff → `73–1255 mm` counterfactual divergence).

---

## 4. Production Export & Verification Contract

Only evidence-backed, zero-leakage components were exported into `export_production/` (no speculative neural weights):
1. `export_production/selector_and_gate.mjs`: Zero-fit `binary_nom_hit_untouched` trigger, surface-specific human-readable prompt + Safe-Range Query-Aware `tellsMost` / `0.8-ms` advisor, and `verifyDualClipFusion()` dual-clip replay gate.
2. `export_production/demo1_refit_v2.mjs`: Clean callable `refineDemo1WithAdded()` library export.
3. **Verified tests (`test_cross_runtime_export.py`, `test_pass1_repairs.py`, `test_torch_course_sim.py`):**
   - Node == Python decision parity: **`480/480` `dev_id`**, **`480/480` `dev_ood`** exact match.
   - Zero-leakage invariance: **`max_diff == 0.0`** on both splits.
   - `safe_second_fit.mjs` dual-clip replay gate: **`5/5`** adversarial tests pass.
   - `torch_course_sim.py` forward parity: **`0.0000 mm` median / `0.0000 mm` p90** across 468 `dev_id` queries; autograd finite-diff relative error **`1.66e-11`–`6.21e-10`**.

---

## 5. Reproducibility Commands & Checksums

```powershell
$py = "<main checkout>\.venv\Scripts\python.exe"
$b  = "<research checkout>\sandbox\research\neon_film_dynamics"
& $py -u "$b\pass1_contact_audit.py"
& $py -u "$b\test_pass1_repairs.py"
& $py -u "$b\pass2_acquisition.py"
& $py -u "$b\pass2_video_fresh.py" --start 60012 --n 16
& $py -u "$b\pass2_noisy_inputs.py"
& $py -u "$b\pass3_paired_replay.py"
& $py -u "$b\pass3_direct_repaired.py"
& $py -u "$b\pass3_ambiguity_pairs.py"
& $py -u "$b\pass3_collision_anatomy.py" --splits dev_id,dev_ood,dev_unfamiliar,train
& $py -u "$b\test_torch_course_sim.py"
& $py -u "$b\pass3c_eval_refit_v2.py"
& $py -u "$b\collision_physics_model.py" --extra-eval dev_unfamiliar
& $py -u "$b\pass3c_universal_collision_law.py"
& $py -u "$b\pass3d_active_advisor.py"
& $py -u "$b\pass3d_safe_tellsmost.py"
& $py -u "$b\pass3e_refit_v2_plus_2film.py"
& $py -u "$b\test_cross_runtime_export.py"
& $py -u "$b\pass4_make_visuals.py"
```

| Key Artifact | SHA-256 (first 16 hex) |
|---|---|
| `torch_course_sim.py` | `b2cf491f0c2973ab` |
| `js_refit_v2.mjs` | `bdd6045dd43c5146` |
| `safe_second_fit.mjs` | `a315193fe81ca26a` |
| `pass3c_universal_collision_law.py` | `052e9a07d90e0c32` |
| `export_production/selector_and_gate.mjs` | `be9dd90b1c0faf77` |
| `export_production/demo1_refit_v2.mjs` | `5d6bbcfab6136497` |
| `outputs_v2/checkpoints/universal_collision_law_s{11,22,33}.pt` | `9fe0532f` / `e28f7df3` / `565e5b85` |
| `outputs_v2/checkpoints/collision_physics_s{11,22,33}.pt` | `651d51a1` / `6d212c69` / `43de34e8` |

---

## 6. The Single Result That Would Change the Next Decision

**Ship now (zero ML risk):** Keep frozen analytical `course-run.js` as default, add **`Demo-1 Refit v2`** (`+17/-1` from Demo 1 alone), **`binary_nom_hit_untouched` + Safe-Range Query-Aware `tellsMost`**, and the **`safe_second_fit.mjs` dual-clip replay gate** (`77.7%` `dev_id` / `68.5%` `dev_ood`, saving `65–74%` of second clips).

**What would change the ML decision:** Collect **30–50 real smartphone recordings** of physical plank courses (including oblique camera viewpoints and multi-bounce rebounders where real non-rigid contact, spin, air drag, and lens perspective genuinely diverge from 2D rigid-body physics) and fine-tune our `3,219`-parameter **`UniversalCollisionLaw`** end-to-end through `torch_course_sim.py` on real trajectories. If `UniversalCollisionLaw` delivers **≥ +3.0 pp held-out improvement on real phone footage** (where 2D analytical physics has a true sim-to-real gap, unlike clean MuJoCo where `course-run.js` already matches to `12 mm`), then shipping the tiny `3.2K`-param learned collision impulse law into JS becomes clearly justified. Until real phone footage is tested, do **not** rent GPUs or scale up neural model size.
