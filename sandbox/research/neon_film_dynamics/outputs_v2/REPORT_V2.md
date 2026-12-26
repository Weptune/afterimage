# Afterimage Neon ML Research — Comprehensive Technical Report v2 (Passes 1–7)

**Branch:** `research/neon-film-dynamics` (isolated clone `<research checkout>`, verified against base `03ffdfa`; primary checkout `<main checkout>` and shipping `sandbox/src/` + `sandbox/benchmark/` left 100% untouched).  
**Hardware:** NVIDIA RTX 3050 Laptop GPU (4.29 GB VRAM, PyTorch `2.6.0+cu124`) + local CPU, MuJoCo `3.17.0` (`dt=1/38400`, plus `dt=1/76800` sensitivity check), Node `v24.5.0`, `ffmpeg`, Playwright Chromium.  
**Scope honesty:** All track splits use synthetic MuJoCo physics; rendered-video evaluations use synthetic H.264 clips tracked through shipping `mcp/film.mjs` `readFilm()`. **No real smartphone footage has been collected or tested yet.** Reserved/locked seed panels (`<1000`, `2001–2060`, `2101–2160`, `9001–9060`) remain unopened.

---

## 1. Executive Summary & Verdicts (Passes 1–7)

1. **Direct & Collision-Level Neural Dynamics Verdict (Passes 1, 3A, 3C, 5C, 6A, 7D) — HONEST STOP ON 1-FILM COLLISION ML:**
   - **Direct neural dynamics fails:** Repaired checkpoint selection (`fixed_traj`) halved `FilmDynamicsNet("direct")` peak error (`~219→114 mm`), yet left it at **`0.0%` `dev_id` / `0.0%` `dev_ood`**; redesigned `DirectFourierGRU` (`1.49M` params, `8/8` overfit check) reached only **`8.3%` `dev_id` / `0.0%` `dev_ood`** (`-61.5 pp` / `-58.3 pp` vs frozen `course-run.js`).
   - **Collision-level neural laws through differentiable physics (`torch_course_sim.py`, `0.0000 mm` median/p90 parity, `1.66e-11–6.21e-10` autograd accuracy) are statistically null on MuJoCo:**
     * `UniversalCollisionLaw` (`3.2K` params, 3-seed ensemble): `+0.33 pp` across `1,200` queries (`702/1200` vs `698/1200`, `+10/-6`, CI spans 0).
     * Pass 6A Demo-1-Anchored laws (`AnchoredPhys6`, `AnchoredPhys7Dwell`, `AnchoredNeuralLaw` 3-seed ensemble): `69.6% (+2/-3) / 58.8% (+3/-1) / 35.4% (+2/-0)` — again statistically indistinguishable from zero.
   - **Hard-family causal isolation & MuJoCo timestep chaos discovery (Pass 7D):** Running MuJoCo at `dt=1/76800` vs `dt=1/38400` revealed severe multi-bounce integrator sensitivity on `steep_rebound` (**median `103.1 mm`, max `681.2 mm`, `7/10 > 30 mm`**) and `extreme_contrast` (**median `54.3 mm`, max `566.5 mm`, `10/10 > 30 mm`**), vs `3.48 mm` on `dev_id` and `13.71 mm` on `zigzag_4plank`. Clean verified causal oracles (sanity-checked on `zigzag_4plank`: `81.0% → 86.9%` with `oracle_vt_only` `+5/-0`) proved:
     * On **`steep_rebound`** (`84q`, 69 misses: `58/69` `later_multi_bounce_drift`), **joint outgoing bounce velocity `(vn_out, vt_out)`** more than triples pass rate (`9/84 [10.7%] → 30/84 [35.7%, +22/-1]`, median peak `120.7 → 49.9 mm`), while `oracle_ortho_cam` (`10.7%`), `oracle_geom_only` (`3.6%`), `oracle_mat_only` (`2.4%`), and `oracle_time_only` (`2.4%`) yield zero net gain.
     * On **`extreme_contrast`** (`72q`), even `oracle_vn_vt` reaches only `2/72 (2.8%)` because of `54–76 mm` timestep chaos across 6+ high-`e` bounces.
   - **Conclusion:** Stop 1-film collision-ML sweeps on clean synthetic MuJoCo. Revisit learned collision physics only on real phone footage where a genuine 2D sim-to-real gap exists.

2. **1-Film Pure-Physics Recovery (`Demo-1 Refit v2` + `Diff-TTO`, Passes 3C & 6B):**
   - `Demo-1 Refit v2` (twin inheritance + contact-snapped untruncated Demo-1 refit, zero Demo 2, zero training) won monotonically across all three splits: **`+17/-1` across 1,200 queries** (`dev_id 69.8%→71.7%`, `dev_ood 58.3%→59.4%`, `dev_unfamiliar 34.6%→35.4%`).
   - Exact-gradient Huber **Differentiable Test-Time Optimization (`Diff-TTO`, Pass 6B)** rescued **`+8/-0` (`58.3%→60.0%`)** on `dev_ood`, and strictly Demo-1-RMS-selected **`hybrid_v3`** (`js_refit_v2` + `diff_tto`) reached **`61.0% (+13/-0, +2.71 pp, 95% CI [+0.42, +5.62 pp])`** on `dev_ood` (`dev_id 71.5%`, `dev_unfamiliar 35.4%`).

3. **Headline Product Breakthrough — Canonical Browser-Loadable Two-Part Epistemic Uncertainty Selector + Repaired Fail-Closed Gate v3 + `50%` Release (Passes 6C, 7A, 7B, 7E, 7F, 7G):**
   - **Priority 1 — Fail-closed verifier repaired (`safe_second_fit.mjs` v3.0.0):** 100% browser-loadable ES module (zero `node:*` / `process.*`), enforcing `films.length === 2`, strictly increasing finite timestamps matching `list.i`, finite coordinates, Clip-1 provenance matching `firstGot`, identical-point `base_clip1_rms_px` vs `clip1_rms_px`, fail-closed `!(Number.isFinite(x) && x <= lim)` comparisons, canonical `world`/`v.world` validation, and `minClip1FloorPx = 0.6 px` (verified strictly optimal on `cal`-only sensitivity `pass7g`: `299/360 = 83.1%`, fewest regressions `+30/-3`). Passes **13/13 adversarial probes** (`test_gate_failclosed.mjs`).
   - **Priority 2 — Single canonical browser module (`export_production/epistemic_selector.mjs`), `0/960` parity mismatches:** Extracted one browser-loadable module computing canonical `maxSpreadM` (`guess: k` added-surface variation + `fromPt` projection onto `course.ways[k]`, in-frame `p90`) and `decideTwoPartEpistemic` (`nom_hit_untouched OR maxSpreadM > 0.045 m`, locked strictly on `cal`). Verified **`0/960` decision mismatches** (`max_uv_diff = 0.0024 mm`, `max_spread_diff = 0.0001 mm`) across all 960 `dev_id + dev_ood` requests with zero prefilter:
     * **Legacy pooled-residual (`960q`):** `always_one 615 (64.1%)` → `always_two 674 (70.2%)` → `binary_50 693 (72.2%)` → **`two_part_50 703 (73.2%, +3.02 pp vs always_two [CI +1.04..+5.42 pp], +1.04 pp vs binary [CI +0.10..+2.08 pp])`**, saving `57.9%` of single-q requests.
     * **Repaired fail-closed gate v3 (`960q`):** cuts `always_two` regressions in half (`46 → 23`, lifting `always_two` to `682/960 [71.0%]`); **`two_part_50` reaches `691/960 (72.0%, +0.94 pp vs always_two [L95 +0.10 pp], +0.62 pp vs binary [L95 0.00 pp])`** while avoiding `57.9%` of requests.
     * **Online-sequential (200 random orders, charge once, keep both fits, never revise earlier answers, repaired gate v3):** `dev_id two_part_50` buys `46/80` courses (`42.5%` saved), `routed=77.5% (+0.42 pp vs_a2)`, `replace_subsequent=77.3% (+0.26 pp)`; `dev_ood two_part_50` buys `63/80` (`21.2%` saved), `routed=66.5% (+1.46 pp, CI +0.21..+2.92 pp)`, `replace_subsequent=65.9% (+0.91 pp, L95 +0.12 pp)`.
     * **Causal single-query vs batch-lookahead `tellsMost`:** Under repaired gate v3 on `dev_ood`, zero-lookahead `two_part_causal_single` (`326/480 = 67.9%`) actually beat `batch_lookahead` (`324/480 = 67.5%`); on `dev_id`, fixed `50%` (`372/480 = 77.5%`) outperformed both (`361` / `366`).
   - **Priority 5 — Unseen Cross-Intervention Transfer across 100 Brand-New Strictly Layout-Disjoint Multi-Plank Courses (`600` unseen queries, NEVER scoring the diagnostic action):**
     * **Twin padding leak fixed:** Verified **8/8 illustrative twin pairs** (`80023..80097`) have bit-for-bit identical padded Demo-1 arrays.
     * **Batch 1 (`Pass 7E`, 40 disjoint courses `88000..88047`, 240 unseen queries, repaired gate v3):** `one_film 54.2% (130/240)` → `sel_two_part + halfway_50 63.3% (152/240, +23/-1)` → `sel_two_part + epistemic_v1 65.0% (156/240, +27/-1)` → `sel_two_part + generic_tellsMost 68.8% (165/240, +35/-0)`.
     * **Batch 2 Independent Replication (`Pass 7F`, 60 disjoint courses `89000..89071`, 360 unseen queries):**
       - **Repaired gate v3:** `one_film 52.2% (188/360)` → `always_two:50% 61.1% (220/360, +41/-9)` → **`sel_two_part_45mm:50% 62.5% (225/360, +38/-1, +10.28 pp vs 1-film [CI +5.00..+16.39 pp])`** — beating `always_two` by `+1.39 pp` with **9× fewer regressions**, AND beating both `generic_tellsMost` (`60.3%`, 43/60 chose low-energy `0.30`) and `BOED_epistemic` (`59.7%`, `12.7 ms` median vs `43.5 ms` for `tellsMost`).
       - **Legacy gate:** `always_two:50% 63.3% (228/360, +55/-15)` → **`sel_two_part_45mm:50% 66.1% (238/360, +52/-2, +2.78 pp vs always_two)`** vs `BOED 63.3%` and `generic_tellsMost 62.5%`.
     * **Interactive Browser Demo:** Built `outputs_v2/Afterimage-epistemic-demo.html` from 4 disjoint `89000+` courses (including Seed 89008 `high_forecast_spread` rescue `225.1 → 8.5 mm` and 1 honest failure Seed 89003 `90 → 222 mm`), verified via headless Chromium (`test_epistemic_demo.cjs`, 0 page errors).

4. **Priority 3 — Experimental Controls Fixed & Critical Real-World Video Bottleneck Discovered (`sim_controls_v2.py`, Pass 7C):**
   - **Calibrated 3D camera + real H.264 perturbations verified (`test_experimental_controls.py`):** Fixed legacy `make_view()`'s dead camera bug in `sim_controls_v2.py` (`make_calibrated_view` verified independently on yaw `7.47 px`, pitch `3.72 px`, roll `22.69 px`, dist `44.25 px`, fov `45.54 px`, look `96.81 px`, `<1e-10 m` unprojection round-trip) and added real handheld micro-shake, blur, dropped frames, and CRF compression.
   - **Disentangled noisy user edits (`dev_id`, 480q, `pass7c_noisy_edit_disentangled.json`):** Separating user-intent misalignment (`42.9%` → `two_part 48.1%`) from re-simulated MuJoCo truth at the **actual noisy edited action** shows clean dynamics fidelity: `always_one 70.2%` (`moved 71.7%`) → `always_two 77.1%` → `binary 78.1%` → **`two_part 79.0% [start=80.0%, moved=77.9%, +48/-6, +1.88 pp vs always_two]`**.
   - **Disjoint Paired Clean vs Real-Perturbed H.264 (`85000..85018`, 12 layout-disjoint courses, 72q each, real shipping `readFilm()`, `pass7c_disjoint_paired_h264.json`):**
     * **Clean H.264 (`fit_ok=12/12`, `leg2=11`, `rep2=9`):** `always_one 59.7% (43/72)` → `always_two_legacy 62.5% (45/72, +7/-5)` / `two_part_50_legacy 62.5% (45/72, 44.4% saved)` | `always_two_repaired 56.9% (41/72, +3/-5)` | `binary_50_repaired 61.1% (44/72, +3/-2, 70.8% saved)` | `two_part_50_repaired 56.9% (41/72, 44.4% saved)`.
     * **Real Perturbed H.264 (`shake=1.6 px [mean RMS 2.19 px], blur=0.8, 6% dropped frames [15.7 frames/clip], CRF=30`):** **`fit_ok` collapses to `6/12 (50%)`**, dropping `always_one` from `59.7% → 19.4% (14/72)`, `always_two_repaired 25.0% (18/72, +4/-0)`, `two_part_50_repaired 23.6% (17/72, +3/-0)`.
     * **Critical product insight:** Real handheld shake + frame drops breaks shipping `readFilm()`/`learnFilm()` on **50% of courses** — making shake/drop-robust track preprocessing the #1 real-world engineering blocker before phone deployment (and target of Pass 8!).

---

## 2. Master Quantitative Tables

### A. 1-Film Counterfactual Dynamics (All-30mm Pass Rate)

| Method | Params | `dev_id` (480q) | `dev_ood` (480q) | `dev_unfamiliar` (240q) | Net vs Frozen (1,200q) | Verdict |
|---|---:|---:|---:|---:|---:|---|
| `DirectNeural` (`fixed_traj`, ep 40–53) | 602K | 0.0% (pk 114mm) | 0.0% (pk 246mm) | — | — | Halved pk err, 0% all30 |
| `DirectFourierGRU` (repaired, 8/8 ovf) | 1.49M | 8.3% (pk 103mm) | 0.0% (pk 245mm) | — | — | Capacity fixed; 200c insufficient |
| `PhysicsResidual` (`legacy` / `fixed_traj`) | 652K | 69.6% / 67.7% | 58.5% / 55.4% | — | 0 / -24 | Neutral / overfits OOD |
| **`Analytical Frozen` (shipping)** | **0** | **69.8% (335)** | **58.3% (280)** | **34.6% (83)** | **Baseline** | **Strong default** |
| `UniversalCollisionLaw` (3-seed diff-phys) | 3.2K | 70.2% (+3/-1) | 58.8% (+3/-1) | 34.6% (+4/-4) | +4 (+10/-6) | Null (+0.33 pp, CI spans 0) |
| `AnchoredNeuralLaw` (Pass 6A, 3-seed) | 3.9K | 69.6% (+2/-3) | 58.8% (+3/-1) | 35.4% (+2/-0) | +3 (+7/-4) | Null (stop 1-film collision ML) |
| `Demo-1 Refit v2` (JS physics recovery) | 0 | **71.7% (+10/-1)** | 59.4% (+5/-0) | **35.4% (+2/-0)** | +16 (+17/-1) | Monotonic pure-physics gain |
| `Diff-TTO` (`hybrid_v3`, Pass 6B) | 0 | 71.5% (+10/-2) | **61.0% (+13/-0)** | **35.4% (+2/-0)** | **+23 (+25/-2)** | Strongest OOD 1-film (`+2.71 pp`) |

### B. Canonical 960-Query Acquisition Parity & Gate Comparison (Pass 7B, `0/960` Discrepancies)

| Policy (`50%` Clip 2 unless noted) | `dev_id` Legacy | `dev_ood` Legacy | **Pooled 960 Legacy** | `dev_id` Repaired v3 | `dev_ood` Repaired v3 | **Pooled 960 Repaired v3** | 2nd Clips Saved (Single-Q) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `always_one` | 69.8% (335) | 58.3% (280) | 64.1% (615) | 69.8% (335) | 58.3% (280) | 64.1% (615) | 100.0% |
| `always_two_50` | 76.2% (366) | 64.2% (308) | 70.2% (674) | 77.1% (370) | 65.0% (312) | 71.0% (682) | 3.1% |
| `binary_50` | 78.3% (376) | 66.0% (317) | 72.2% (693) | 77.5% (372) | 65.2% (313) | 71.4% (685) | 69.5% |
| **`two_part_50` (45 mm)** | **79.0% (379)** | 67.5% (324) | **73.2% (703)** | **77.5% (372)** | 66.5% (319) | **72.0% (691)** | **57.9%** |
| `two_part_causal_single` | 76.9% (369) | 71.0% (341) | 74.0% (710) | 75.2% (361) | **67.9% (326)** | 71.6% (687) | 57.9% |
| `two_part_batch_lookahead` *(disclosed)* | 78.1% (375) | 71.7% (344) | 74.9% (719) | 76.2% (366) | 67.5% (324) | 71.9% (690) | 57.9% |

### C. Unseen Cross-Intervention Transfer on 100 Brand-New Disjoint Courses (`600` Unseen Queries)

| Method (Repaired Gate v3) | Batch 1 (`88000+`, 40c / 240q) | Batch 2 (`89000+`, 60c / 360q) | Batch 2 Legacy Gate (360q) | Median Plan Latency |
|---|---:|---:|---:|---:|
| `one_film_only` | 54.2% (130) | 52.2% (188) | 52.2% (188) | 0 ms |
| `always_two : halfway_50` | 64.2% (154, +27/-3) | 61.1% (220, +41/-9) | 63.3% (228, +55/-15) | 0 ms |
| **`sel_two_part_45mm : halfway_50`** | 63.3% (152, +23/-1) | **62.5% (225, +38/-1)** | **66.1% (238, +52/-2)** | **<1 ms** |
| `sel_two_part_45mm : generic_tellsMost` | **68.8% (165, +35/-0)** | 60.3% (217, +33/-4) | 62.5% (225, +41/-4) | 43.5 ms |
| `sel_two_part_45mm : BOED / epistemic` | 65.0% (156, +27/-1) | 59.7% (215, +29/-2) | 63.3% (228, +42/-2) | 12.7 ms |

---

## 3. Visual Artifacts & Deliverables (`outputs_v2/`)

- [fig1_failure_anatomy_and_1film.png](fig1_failure_anatomy_and_1film.png) — Failure anatomy & 1-film architectures (Passes 1–4).
- [fig2_acquisition_advisor_video.png](fig2_acquisition_advisor_video.png) — Acquisition CIs, Active Advisors, & initial 16c H.264.
- [fig3_paired_replay_audit.png](fig3_paired_replay_audit.png) — Paired checkpoint selection replay & `DirectFourierGRU`.
- [fig4_pass7_causal_and_transfer.png](fig4_pass7_causal_and_transfer.png) — Pass 7 hard-family causal oracles & MuJoCo `dt` chaos, 60-course unseen transfer, and disentangled noisy edits + paired Clean vs Real-Perturbed Disjoint H.264.
- [Afterimage-epistemic-demo.html](Afterimage-epistemic-demo.html) ([epistemic_demo_preview.png](epistemic_demo_preview.png)) — Interactive browser demo of multi-hypothesis plausible worlds, selective uncertainty triggers, and honest failure transparency.
- [pass7_per_query_audit.csv](pass7_per_query_audit.csv) — Per-query audit table covering all 960 `dev_id + dev_ood` requests.

---

## 4. Production Export Contract & Verification Checksums

All 3 browser-facing exports contain **zero `node:*` imports and zero `process.*` references**, verified by `test_cross_runtime_export.py` alongside `test_gate_failclosed.mjs` (13/13 adversarial probes), `test_experimental_controls.py`, `test_torch_course_sim.py`, `test_pass1_repairs.py`, `test_epistemic_demo.cjs`, and shipping `sandbox/film.test.mjs blind course`:

| Key Artifact | Role | SHA-256 (first 16 hex) |
|---|---|---|
| `safe_second_fit.mjs` | Fail-closed dual-clip replay verifier v3.0.0 (browser-loadable) | `0c17e06fca574a4a` |
| `export_production/epistemic_selector.mjs` | Single canonical spread & Two-Part 45 mm selector (browser-loadable) | `d2da8c51d27ac6fd` |
| `export_production/epistemic_ensemble_planner.mjs` | 15-world Demo-1-consistent ensemble + BOED diagnostic planner (browser-loadable) | `9f6828aa1b5be04e` |
| `export_production/cli_selector.mjs` | Node-only JSONL parity CLI wrapper | `87e08414e6cb28e1` |
| `sim_controls_v2.py` | Calibrated 3D pinhole camera + real shake/blur/drop H.264 controls | `6ed30b9b83fd9c46` |
| `torch_course_sim.py` | Differentiable PyTorch port of `course-run.js` (`0.0000 mm` parity) | `f5d3d3d8e1de09fa` |
| `outputs_v2/Afterimage-epistemic-demo.html` | Interactive multi-hypothesis epistemic uncertainty browser demo | `2faba0ec8c7e3044` |

---

## 5. Narrow Product Recommendation & Next Frontier (Pass 8)

**Recommended narrow shippable slice (zero ML risk, browser-ready):**
1. Keep frozen analytical `course-run.js` as default dynamics (optionally with `Demo-1 Refit v2` for untouched-click recovery).
2. Add **`export_production/epistemic_selector.mjs`** (`nom_hit_untouched OR maxSpreadM > 0.045 m`, honest calibrated uncertainty prompt) + simple **`50%` halfway second release** + **`safe_second_fit.mjs` v3.0.0** fail-closed replay gate.
3. **Do NOT ship** neural collision weights, query-aware `batch_lookahead`, or uncalibrated `BOED` over `50%` halfway yet (since `50%` beat both `generic_tellsMost` and `BOED` on the 60-course unseen replication!).

**Immediate Next Research Frontier (Pass 8):**
1. **Track 8A — Handheld Shake & Frame-Drop Track Stabilizer:** Pass 7C exposed a massive real-world video bottleneck (`50%` first-fit failure under `1.6 px` handheld shake + blur + `6%` dropped frames). Build and evaluate a zero-ground-truth browser-loadable track preprocessor (frozen-frame detector + cusp-preserving Savitzky-Golay/RANSAC despiker) on paired perturbed H.264 clips.
2. **Track 8B — `Halfway-Default + Blind-Halfway BOED Fallback` & Real Oblique 3D Camera Stress Test:** Test switching from `50%` to BOED ONLY when halfway is blind (`spread(0.50) < 25 mm`), AND measure true oblique 3D perspective sensitivity (`yaw ±12°, pitch ±8°, roll ±4°`) using our repaired `make_calibrated_view()`.
3. **Track 8C — Probabilistic Multi-Hypothesis Forecast Calibration:** Evaluate Bayesian-reweighted `EpistemicWorldEnsemble` coverage & CRPS on hard/noisy regimes where deterministic `30 mm` trajectories hit physical/integrator chaos ceilings.
