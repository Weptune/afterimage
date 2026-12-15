# Afterimage — Durable Continuation Guide (`ANTIGRAVITY_RESUME.md`)

- **Last updated:** 15 December 2026
- **Branch:** `codex/integrated-paper` (local; no push or external submission authorized)
- **Latest research base:** Milestones 0, 1, 2, 3, 5, 4, 1B/2B, and 3B completed, independently verified without PyTorch, integrated into the single **82-page** canonical manuscript (`paper/main.pdf`), and committed locally on top of `0d5734c` / `a7c07c1`.
- **Protected data status:** ALL historical locked cohorts (`A`, `B`, `C`, `D`) and all reserved namespaces in `afterimage/splits.py` (including four-door `190,000,000–190,999,999`) remain completely untouched. Untracked `CLAUDE_AFTERIMAGE_NEXT_CYCLE.md` and `Claude outputs/` remain untouched.

## 1. Completed Milestones & Exact Results

| Milestone | Scripts & Evidence | Headline Measured Result & Honest Caveat |
|---|---|---|
| **M0: Reference enumerator & plans** | `docs/ADAPTIVE_DIAGNOSIS_PLAN.md`, `docs/COMPOSITIONAL_DIAGNOSIS_PLAN.md`, `scripts/adaptive_diagnosis_ref.py`, `tests/test_adaptive_diagnosis.py` | Independent enumerator matches all `sequence-0/1.npz` numbers to `1e-12`, passes analytical, unidentifiable, Bellman dominance, and 80k Monte Carlo checks. Prospective plans committed before measuring outcomes (`065029e`, `e3d80e4`). |
| **M1: Exact adaptive boundary** | `scripts/adaptive_diagnosis_m1.py`, `docs/evidence/adaptive-diagnosis/m1_boundary.json`, `m1_fits.npz` | 5/5 fresh draws (`18101–18105`) pick `K=4`, start with flash, and beat informed fixed (`0.09054`) at `0.08596–0.08671` (zero EM init variance). Ties a 2-line human rule (`0.08487` with exact Bayes) and beats randomized fixed frontier at fee `0.397` (`0.1058` -> `0.0860–0.0878`). **Caveat:** frozen fits reverse for `p_work >= 0.6` (`-0.0134` at `0.9`) and low push/light rates. |
| **M2: Delayed questions & memory edits** | `scripts/adaptive_diagnosis_m2.py`, `docs/evidence/adaptive-diagnosis/m2_delayed_question.json` | 6 unmerged states `(hardware x target)` with frozen-state forks to Q1 (forecast), Q2 (repair/defer 0.70), Q3 (counterfactual restoration). Three specialists pick 3 different first checks (`Excl`, `Cand1`, `Flash`). At `B=2`, delayed adaptive opt hits `82.6%` normalized gain vs `66.9%` fixed; frozen unlabelled HMM hits `0.700` (pure defer) on Q2 due to 1/3 training prior. Byte-identical `36x36` board (`0/3,888` diff) flips Push vs Flash in `7/7` learned models (`7/7` swap reversal, `7/7` equal-L1 `0.80` orthogonal-edit invariance, `0/7` history-blind). |
| **M3: Cropped raw-RGB ladder (0 labels)** | `scripts/adaptive_diagnosis_m3_vision.py`, `docs/evidence/adaptive-diagnosis/m3_raw_vision.json`, `m3_visual_samples.npz` | 6 nuisance rungs on 42 disjoint test sign patterns (`4,000` pairs/rung). Exact pixel equality collapses to `49.7–50.6%` on noisy stale frames. Zero-label `CNN-PU` (22,321 params, acted vs wait pairs, 96th wait quantile threshold, 3 seeds) reaches `97.0–99.9%` on rungs 1–5 and `80.8%` on unseen `4x4` occluder (aligned-L1 collapses to `53.9%`). End-to-end strictly unlabelled `CNN-PU -> HMM` beats informed fixed on `noise_stale` (`0.0980` vs `0.1052`, `+0.0073`) and loses on `combined_ood` (`0.2051` vs `0.1945`). |
| **M5: Closed-loop recovery** | `scripts/adaptive_diagnosis_m5_recovery.py`, `docs/evidence/adaptive-diagnosis/m5_recovery.json`, `m5_recovery_traces.npz` | 256 streams × 192 boards (`seed 18501`), fixed + randomized onset/duration outages + 5 stress regimes. Lamp-free excluded probing cuts post-restart deferral `32.7% -> 11.9%` (fixed, latency `13 -> 2`b) and `27.5% -> 11.1%` (random, latency `13 -> 4`b, `0%` censored), boosting net reward on fixed (`+0.0025`), random (`+0.0038`) and healthy-changing (`+0.0041`). `flash-retest` leads on `stale_camera` (`0.7620`). **Caveats:** probing loses on `weak_motor` (`-0.0135`), 2-line rule collapses on changing/cycling/weak (`0.66–0.70`), display echo still defeats all motion policies (`0.34–0.40`). |
| **M4: Zero-exposure diagnostic composition** | `scripts/adaptive_diagnosis_m4_compose.py`, `docs/evidence/adaptive-diagnosis/m4_compose.json`, `m4_compose_artifacts.npz` | 2-bay room, 5 primitives, simulator-supplied binary push/light response bits + supplied deterministic `(view, sw)` & 6-channel post-action factorization (illustrative `12x12` RGB tiles return commanded bay's base tile without motion/LED in stale mode). Single-step setup IG = `0.000` nats (`0/432` px diff), trapping greedy 1-step InfoGain at `0%` comp, `50.0%` exact Bayes acc (`0.0559` / `0.0568` MSE). Across 5 draws (`18601–18605`; **256×96 streams/fit** from 384 generated, 0/0 route holdout), exact 4-step lookahead composes at `80–100%` (mean `92%`) and beats informed fixed (`0.02361`, `88.8%` Bayes acc) on **5/5 draws** (`0.02126–0.02178`, mean `0.02145`, exact Bayes decoder `88.9%` acc; informed adaptive `0.02118`). **Caveats:** unfactored 20-cell fails MSE (`0.03219`); `shared_power` stays at `50.0%`. Flipping step-3 response bit reverses step 4 in `5/5` draws. |
| **M1B / M2B: Prior vs. objective mismatch** | `scripts/adaptive_diagnosis_m6_prior_adapt.py`, `docs/evidence/adaptive-diagnosis/m6_prior_adapt.json` | Fixed-emission EM on `M=64` unlabelled prefix boards rescues M2 `B=2` Q2 (`0.7000 -> 0.7571`, `+9.6 pp` norm. gain; `B=3` Q2 `0.776 -> 0.791`). On Q1, adapted prior + Shannon `InfoGain` *hurts* at `p_work=0.5–0.8` (objective mismatch vs 9-action Brier MSE); switching to 1-step `BrierGain` closes 88–99% of working-heavy gap and matches fixed at `p_work=0.90` (`0.1387` vs `0.1388`). **Caveat:** mismatched prefix (`0.90 -> 0.20`) harms MSE by `+0.0792`. |
| **M3B: Uncropped 36×36 vision & 1-seed channel analysis** | `scripts/adaptive_diagnosis_m3b_fullboard.py`, `docs/evidence/adaptive-diagnosis/m3b_fullboard.json` | Drops `12x12` crop: 46,705-param zero-label `FullBoardChangeCNN` (800 steps, batch 128, 3 CUDA seeds, `q96`, 2,400 pairs/rung; weights not archived) reaches `100.0%` (`clean`), `96.9%` (`illum`), **`100.0%`** (`noise_stale`; untouched-tile noise reference is an unablated hypothesis), `96.9%` (`jitter`), `96.6%` (`distractor`), `76.3%` (`combined_ood`, `88.6%` sup.; exact `36x36` eq `47.8–51.0%`). Separately, for detector seed 0, an informed planner using hard (`q90`) vs 4-bin channels estimated from labelled evaluation pairs under true physical rates reduces `combined_ood` adaptive risk `0.19826 -> 0.16597` (fixed `0.19849 -> 0.16696`, adaptive gain `+0.00023 -> +0.00099`). |

## 2. Canonical Manuscript Status

- **Single paper:** `paper/main.pdf` (**82 pages**, **73 source files** in `paper/afterimage-tex.zip`, **55 checked stages**, **74 bookmarks**, **130 internal links**, **0 blank pages**, **0 Overfull/undefined/missing-char errors**).
- **New pages added across both cycles:** Pages 61–67 (`paper/adaptive_diagnosis.tex`), Pages 68–71 (Related Work with 6 verified primary citations + Limitations + Conclusion + References), Page 82 (`paper/adaptive_methods.tex`, Appendix L).
- **New figures:**
  - `paper/make_adaptive_diagnosis.py` → `paper/figures/{adaptive_boundary,delayed_question,raw_vision_ladder,recovery_closed_loop}.{pdf,png}` (Figs. 34–37)
  - `paper/make_compositional_diagnosis.py` → `paper/figures/{compositional_diagnosis,prior_and_fullboard}.{pdf,png}` (Figs. 38–39)
- **Tectonic location on this machine:** `C:\Program Files\WindowsApps\OpenAI.CodexPrimaryRuntime.v26-1130-87-0_26.1130.87.0_x64__3k8sg7r9htsxt\dependencies\native\tectonic\tectonic.exe`.

## 3. Exact Verification Commands (CPU-only, ~9 seconds)

```powershell
$env:OPENBLAS_NUM_THREADS="1"; $env:OMP_NUM_THREADS="1"; $env:MKL_NUM_THREADS="1"
.\.venv-cpu\Scripts\python.exe -m scripts.check_unnamed
.\.venv-cpu\Scripts\python.exe -m scripts.check_physical_audit
.\.venv-cpu\Scripts\python.exe -m scripts.check_adaptive_diagnosis
.\.venv-cpu\Scripts\python.exe -m unittest tests.test_adaptive_diagnosis tests.test_unnamed tests.test_physical_audit tests.test_splits
```

To rebuild `paper/main.pdf` cleanly:
```powershell
$env:PATH = "C:\Program Files\WindowsApps\OpenAI.CodexPrimaryRuntime.v26-1130-87-0_26.1130.87.0_x64__3k8sg7r9htsxt\dependencies\native\tectonic;" + $env:PATH
.\.venv-cpu\Scripts\python.exe paper/build.py
```

## 4. Highest-Value Unexecuted Next Frontiers (Where to Continue)

1. **Pixel-level end-to-end Milestone 4 + unknown per-session action remapping:**
   - Connect M3B's uncropped `FullBoardChangeCNN` directly into M4's 2-bay compositional planner (replacing exact binary emissions with raw noisy `12x12` or full-room RGB pairs) AND test unknown per-session permutations of the 5 primitive commands (`face_A / face_B / toggle_sw / push / wait`) discovered strictly from unlabelled visual transitions.
2. **Continuous online regime tracking for M1B (eliminating the `0.90 -> 0.20` mismatched-prefix failure):**
   - Replace static fixed-prefix `M`-board prior adaptation with a discounted / Changepoint-HMM online prior tracker across non-stationary streams where equipment reliability shifts mid-session, testing whether it preserves the `BrierGain` win while cutting the `+0.0792` mismatched-prefix penalty.
3. **Prospective confirmatory protocol draft (before any locked run):**
   - Draft a narrow, preregistered confirmatory protocol (for explicit owner sign-off before opening any new locked seed range) covering the strongest defensible claims from M4 + M1B/2B + M3B with matched baselines, negative controls, and explicit failure rules.
