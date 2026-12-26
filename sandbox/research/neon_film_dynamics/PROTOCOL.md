# Neon Film Dynamics — Experimental Protocol

**Written prior to running any dataset generation, model training, or method comparison.**
Base commit: `03ffdfafa532b2c9b140cc6a9fb1c49b37611975` (`next/unsure`, isolated branch `research/neon-film-dynamics`).

## 1. Research Questions

1. **Primary question (Dynamics):** Given one observed side-view ball track, fitted plank/table geometry, and an untried user intervention (new release location on plank 1 OR moved/rotated plank), can a compact learned dynamics model improve the fraction of counterfactual forecasts that remain within **30 mm** of the independent MuJoCo simulator for the entire visible trajectory, relative to the frozen analytical solver (`film-course.js` + `course-run.js`)?
2. **Secondary question (Uncertainty & Selective Second Film):** Can a learned risk/value model estimate the risk of a 30 mm violation (and expected gain from a fixed halfway 50% second demonstration) well enough to match or approach always-two-films accuracy while saving at least **25%** of second-film acquisitions, compared against heuristic uncertainty (`sureFor`), random budget-matched acquisition, and a development-fitted non-neural risk baseline?

## 2. Data Contract & Leakage Controls

```
[MuJoCo setup.py (ground truth, independent physics)]
       │
       ├──► Demo 1 (release 75–98% up plank 1) + synthetic noisy background
       │         │
       │         ▼
       │    [Simulated realistic tracker OR real readFilm() H.264 tracker]
       │         │  (60/120 fps, blur, jitter, drift, 1–3% dropped frames)
       │         ▼
       │    [Frozen JS analytical adapter: learnFilmCourse + plankAt + changeCourse + runCourse + sureFor]
       │         │
       │         ├──► INPUTS (strictly observable at inference, saved in inputs/*.npz + meta.json):
       │         │      • Observed Demo 1 track (t, u, v, r, valid_mask)
       │         │      • Ball diameter & solid/hollow flag (same user inputs as score.mjs)
       │         │      • Fitted surfaces (endpoints, tangent, normal, length, e, drag, touched/clicked flags,
       │         │        fit residual, observation support count, alt-fit parameter spread)
       │         │      • Requested intervention (new start s OR moved plank delta)
       │         │      • Frozen nominal analytical trajectory on fixed T_GRID (0..4.0s @ 60 Hz, 241 steps)
       │         │      • Nominal analytical events (predicted contact times, surface IDs, speeds, edge drops)
       │         │      • Analytical ensemble spread on T_GRID (from `ways` alternative fits, no Inf leakage)
       │         │      • Cleanly bounded `sureFor` horizon + fit-status flags
       │         │
       │         └──► OPTIONAL Demo 2 (only acquired if policy requests it; fixed 50% halfway release;
       │              fused via safe `learnSecond` wrapper checking joint full-clip residual on both clips;
       │              falls back to 1-film fit if fusion fails or degrades residual).
       │
       └──► TARGETS (stored SEPARATELY in targets/*.npz, NEVER passed to model inference):
              • Independent MuJoCo reference trajectory projected to camera plane on T_GRID (241 steps)
              • True visibility mask (in-frame 4<=u<=636, v<=396, before rest/exit)
              • True scale (px/m) for metric error evaluation
              • True 30 mm violation label, first failure time, peak/mean error, contact truth diagnostics
```

### Strict Anti-Leakage Guarantees
- **Excluded from inference inputs:** ground-truth `e`, `drag`, `grip`, `inertia` (other than user-provided solid/hollow class), future contact times/IDs, realized second-fit outcomes, ground-truth visibility masks or trajectory exit lengths, seed IDs, filenames.
- **Automated invariance test:** Mutating all hidden targets, seed IDs, and ground-truth material properties while holding observable inputs fixed must produce bit-identical feature tensors and model outputs (`max_abs_diff == 0.0`).
- **Disjoint splits & reserved ranges:**
  - Reserved untouched ranges: `< 1000` (existing dev), `2001–2060` (test 1), `2101–2160` (test 2), `9001–9060` (hidden learn).
  - `train`: seeds `50000..50299` (target 240–300 base courses, scaled by measured throughput)
  - `dev_id` (in-distribution dev): seeds `60000..60079` (80 base courses)
  - `cal` (independent calibration partition for risk/acquisition thresholds): seeds `65000..65059` (60 base courses)
  - `dev_ood` (generalization dev — held-out geometry/topology & material extremes): seeds `70000..70079` (80 base courses: 4-plank courses, steeper 19–24° slopes, wider drops 0.16–0.22 m, and out-of-range bounce/drag `e ∈ [0.08, 0.15] ∪ [0.65, 0.80]`, `drag ∈ [0.0015, 0.003] ∪ [0.03, 0.05]`).
  - `video_check` (paired real H.264 + `readFilm()` tracker validation): 16 courses from `dev_id` (`60000..60015`) rendered to H.264 MP4 and tracked through `mcp/film.mjs`.
- **Per-course grouping:** All 6 evaluation queries per base course (`35%`, `65%`, `80%` starts — **strictly excluding `50%` halfway** — plus 3 moved-plank interventions) stay strictly in the same split. Automated near-duplicate layout hash check ensures zero overlap across splits.
- **Session accounting for second film:** One halfway second film per base course is shared across its 6 queries; acquisition decisions are made once per course (or per-query, reported explicitly and charged honestly) with zero free extra observations.

## 3. Compared Methods (Matched Inputs, Time Grids, Denominators)

1. **`analytical_frozen`**: Frozen JS analytical solver (`film-course.js` + `course-run.js`) with existing `sureFor` confidence heuristic (properly bounded against `Infinity`/empty-ensemble edge cases).
2. **`analytical_residual_linear`**: Frozen analytical trajectory + simple non-neural residual correction (ridge regression / spline correction fitted on Demo 1 observation residuals and contact-phase features from `train` only), plus a non-neural logistic/MLP-free risk calibrator fitted on `train` and calibrated on `cal` using fit error, ensemble spread, predicted contacts, and surface support.
3. **`direct_neural`**: Compact neural trajectory predictor (same capacity & observation/surface encoders as proposed model) trained **without** the frozen nominal analytical trajectory (measures value of the physics prior).
4. **`physics_residual_neural` (Proposed)**: Compact set-conditioned + contact-aware temporal neural model (`~0.3M–1.0M` params) reading Demo 1 track, variable-size surface tokens (invariant to surface ordering), requested intervention, and frozen nominal trajectory + contact phase features. Predicts smooth position/velocity residual corrections on `T_GRID` (anchored to `0` at `t=0`) + calibrated 30 mm failure-risk probability + expected second-film gain head.
   - **Required ablations:**
     - `ablate_shuffled_demo`: shuffle Demo 1 observation context across matched scenes at test time (measures whether the model actually uses Demo 1 evidence vs memorizing systematic simulator bias).
     - `ablate_no_correction`: zero out trajectory residual, keep only learned risk head.
5. **Second-film acquisition policies (Secondary Question):**
   - `always_one` (1.0 film/course)
   - `always_two_halfway` (2.0 films/course, safe `learnSecond`)
   - `random_matched` (random selection matched to learned acquisition rate, averaged over 100 random draws)
   - `heuristic_surefor` (trigger halfway film using `sureFor` / ensemble spread calibrated on `cal`)
   - `nonneural_risk_acq` (trigger using `analytical_residual_linear` calibrated risk on `cal`)
   - `learned_risk_acq` / `learned_value_acq` (trigger using learned risk or expected-gain head calibrated on `cal`)
   - `hindsight_oracle` (diagnostic upper bound only, clearly labeled)

## 4. Primary & Secondary Metrics and Decision Rules

- **Primary endpoint:** Paired difference in **all-request full-path success at 30 mm** (`all_30mm`: peak Euclidean error over the entire visible ground-truth trajectory $\le 30\text{ mm}$, with fit failures counted as `False` in the denominator for every method), evaluated with **95% bootstrap confidence intervals clustered by base course** (2,000 bootstrap resamples).
- **Secondary metrics:**
  - Conditional full-path success (on `fit_ok == True` courses)
  - Fixed-horizon errors at `0.5s`, `1.0s`, `1.5s`, `2.0s`
  - Median, mean, p90, p95 of peak error and path-mean error (mm)
  - First failure time (`t_fail`, s), pre-contact vs post-contact error, touched vs untouched surface breakdown, changed-contact-sequence breakdown
  - Risk calibration: Brier score, ECE, AUROC, accuracy-vs-coverage curve
  - Acquisition efficiency: full-path success vs average films/course
  - Compute cost: wall-clock latency (batch=1 and batch=128), separate neural forward vs JS fit/decode/sim times, peak RAM/VRAM, checkpoint bytes.
- **Pre-registered engineering targets (honest decision criteria):**
  - **Dynamics win:** $\ge +5.0$ percentage points on `dev_id` and/or `dev_ood` all-request full-path 30 mm success over the strongest non-neural baseline at equal observations, with 95% clustered CI excluding 0, across 3 training seeds.
  - **Acquisition win:** Within 2.0 pp of `always_two_halfway` while saving $\ge 25\%$ of second-film requests, beating both `random_matched` and `heuristic_surefor` at equal film budget.
  - If neither target is met, report the negative result candidly, diagnose the bottleneck (e.g., untouched-surface ambiguity vs systematic simulator bias vs observation noise), and keep the analytical baseline in charge.
