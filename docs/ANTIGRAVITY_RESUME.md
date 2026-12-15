# Afterimage — Durable Continuation Guide (`ANTIGRAVITY_RESUME.md`)

## Current status on 16 December 2026

Before launching a job, read the [preservation record](PRESERVATION_2026_12_16.md), [physical-record pilot](evidence/physical-record/README.md) and [plan](PHYSICAL_RECORD_PLAN.md). The one current paper is [main.pdf](../paper/main.pdf), now 90 pages. Page 73 and Appendix O on page 90 ask whether one paid physical edit can preserve a missing clue through total memory reset and establish a lower bound on a camera image's capture time.

The finite pilot finds a two-position trade-off and a three-position solution under replay of the opening image. A replay just after the move is byte-identical to a live image, so the same policy falsely accepts every such frame. The working ingredients include a supplied opening reference, a symbolic marker readout and known candidate actions. For a follow-up, compare a task-only write, a camera-only challenge and a joint write on a budget-matched, noisy RGB version with unfamiliar marker layouts. Keep held-out test worlds and replay timing distinct from training and quantify unsafe acceptance and missed clues separately. Test a fresh challenge if a post-write replay is possible.

### Earlier on 16 December 2026

The detector and repair results occupy pages 70–72 and Appendix N on page 89 of the current paper. Start with the [evidence README](evidence/epwm-self-cal/README.md), then the [development history](evidence/epwm-self-cal/DEV_HISTORY.md). All 12 final neural checkpoints are present. The version history discloses prior contact with the evaluation pool. This remains development evidence. Earlier sections below describe the previous 85-page checkpoint.

Reproduce with `python -m scripts.check_epwm`, `python -m scripts.epwm_repair_stopping` and the focused unittest suite. The new exact assay gives .729 cleanly above the .700 deferral baseline in a repair-only, known-map setting with optional checks. The actual multi-room calibration used mandatory checks and earned .644. In an unanchored scalar system, exchanging both named candidates leaves every response distribution unchanged. A learned controller needs an anchor, such as spatially resolved observations, to recover candidate identity.

The highest-value next pilot is a matched RGB test that crosses an actual room edit with a button remap and a camera-only change. Compare selective reset and carry of room and instrument states against a parameter- and planner-matched flat model. Pay for waits and active anchors and include an option to stop. Add spatial observation tokens before claiming that the neural model can track which door moved. Freeze the pilot design before sampling fresh development layouts. Start by checking the scalar symmetry and the exact stopping reference under the new observation model.


## Historical resume point, 15 December 2026

- **Last updated:** 15 December 2026
- **Branch:** `codex/integrated-paper` (local; no push or external submission authorized)
- **Latest research base:**
  - `a50a0ee`: Code-verified corrections to M4 (256×96 streams/fit from 384 generated, simulator response bits vs illustrative RGB, 80–100% / mean 92% comp, 88.9% exact Bayes decoder accuracy), M3B (800 steps, 3-seed detector separated from 1-seed eval-channel informed planner), and M5 (`0.7049` vs passive HMM `0.7756` / defer-only `0.70`).
  - `947a58e`: Prospective internal plan `docs/DELAYED_QUESTION_LADDER_PLAN.md` committed before running new outcomes.
  - **Current commit (next):** Full 4-rung Delayed-Question Ladder under noisy uncropped `36×36` RGB & unfamiliar opaque controls (`Rungs 0–4`), archived checkpoints & frozen calibration-split channels, matched RGB traces, PyTorch-free verifier + 42 tests, Figures 40–41, and canonical **85-page** `paper/main.pdf`.
- **Protected data status:** ALL historical locked cohorts (`A`, `B`, `C`, `D`) and all reserved namespaces in `afterimage/splits.py` (including four-door `190,000,000–190,999,999`) remain completely untouched. Untracked `CLAUDE_AFTERIMAGE_NEXT_CYCLE.md` and `Claude outputs/` remain untouched.

## 1. Latest Completed Study: Delayed-Question Ladder (Rungs 0–4)

Archive: `docs/evidence/delayed-question-ladder/` (`split_audit.json`, `vision_calibration.json`, `vision_eval.json`, `ladder_results.json`, `matched_visual_traces.npz`, `models/fullboard_{pu,sup}_s*.pt`).

| Rung / Condition | Measured Result & Paired 95% CI | Key Caveat / Failure Boundary |
|---|---|---|
| **Vision (3-way disjoint split)** | 6,144 train / 2,048 cal / 2,048 test (42 disjoint sign patches; 0 overlap). Literal stale frames (`0.0%` exact eq, $L_1$ `15.55` vs `15.56`). Shortcut audit: wait FP `0.040` vs acted0 FP `0.038–0.047`. 3-seed PU acc: `clean 99.3%`, `noise_stale 99.5%`, `jitter_illum 95.8%`, `combined_ood 82.1%` (sup `86.4%`, L1 `70.1%`). | All 6 checkpoints saved; frozen `pooled_id` cal channel used on held-out `combined_ood` (`28%` OOD FP vs `4%` cal). |
| **Rung 0 (Clean exact)** | Reproduces `m2_delayed_question.json` to `1.11e-16`. 4-role exact clean: `86.3% vs 73.1%` (`B=2`), `95.8% vs 89.1%` (`B=3`). | Exact discrete reference bound. |
| **Rung 1 (Noisy 36×36 RGB, known map, N=512)** | Frozen `PU-soft4` adaptive beats fixed on `noise_stale` (`85.7% vs 74.6%`, `+11.1 pp [+2.2,+19.7]`) and `jitter_illum` (`90.3% vs 67.7%`, `+22.6 pp`; beats hard `71.2%` by `+19.1 pp`). | On unseen `combined_ood`, frozen `soft4` beats hard (`40.3% vs 11.6%`) yet **loses to fixed** (`40.3% vs 53.4%`, `-13.1 pp [-19.2,-6.9]`); seed-0 test-labelled oracle channel recovers `61.9% vs 56.0%`, isolating calibration shift. |
| **Rung 2 (Clean binary, opaque perms, N=512)** | 8 balanced held-out perms out of 24 (uniform 24-perm prior, equal-price `0.05`). `sandbox_cal_c8` (`B=2`): adaptive `70.4% vs 61.4%` cal-fixed (`+9.0 pp [+1.0,+17.3]`) & `50.7%` replay. | 8 clicks cost `0.40` (net Q2 `0.261`; `-1.068` under standard `0.24` push fees, which also leak `Flash` and lift `zero_cal` `30.5% -> 55.7%`). `faulty_room_cal_c4` leaves stale map unidentifiable (`H=3.178`, `100%` defer, `99.0%` Q3). `wrong_map` (`-67.4%`) & `remap_after_cal` (`-29.8%`) drive `17.8–25.0%` wrong repairs. |
| **Rung 3 (Combined noisy RGB + opaque perms, 3 seeds × 256 layouts)** | `noise_stale` `sandbox_cal_c8`: `PU-soft4` hits **`78.6%`** (`B=2`, `map_acc=50.7%`) vs `64.1%` fixed (`+14.5 pp [+5.0,+23.5]`), `62.4%` replay (`+16.2 pp [+8.0,+24.1]`), `70.6%` hand rule, `25.0%` blind; and **`90.6%`** (`B=3`, `1.0%` wrong) vs `78.7%` fixed (`+11.9 pp [+5.0,+19.4]`). | On `combined_ood` (`B=2`), frozen `soft4` rescues hard collapse (`4.6% -> 40.2%`, wrong `12.4% -> 1.3%`), while adaptive vs fixed is inconclusive (`+1.8 pp [-3.9,+7.4]`). Calibration must be amortized across sessions to beat deferral net of fees. |
| **Rung 4 (Literal stale-frame 2-bay audit)** | Distinct Bay A/B tiles (`204/432` px) make `face_B` leak staleness immediately (`0.5623` nats IG); matched base bays restore `0.000` nats IG (`0/4,096` action-inferred context errors). | Clarifies exact visual condition for literal frozen-camera 0-IG composition. |

## 2. Earlier Completed Studies (Pages 61–67, Corrected at `a50a0ee`)

- **M1 (`m1_boundary.json`):** 5/5 fresh draws (`0.08596–0.08671` vs `0.09054` fixed; beats equal-fee randomized hull `0.1058`; ties 2-line rule `0.08487`; reverses `p_work >= 0.6`).
- **M2 (`m2_delayed_question.json`):** 6-state three-way conflict (`Excl / Cand1 / Flash`), 7/7 byte-identical memory flips.
- **M3 / M3B (`m3_raw_vision.json`, `m3b_fullboard.json`):** Cropped `12×12` & uncropped `36×36` (800 steps, 3 seeds, `q96`) zero-label vision + separate 1-seed eval-channel informed planner bound (`0.19826 -> 0.16597`).
- **M4 (`m4_compose.json`):** 256×96 streams/fit (from 384 generated), simulator response bits + supplied `(view, sw)` & 6-channel factorization, 80–100% (mean 92%) comp, `0.02145` vs `0.02361` fixed (`0.02118` opt), `88.9%` exact Bayes decoder acc.
- **M5 (`m5_recovery.json`):** Active probing cuts post-restart deferral `32.7% -> 11.9%` (fixed) and `27.5% -> 11.1%` (random, 0% censored); two-line rule drops to `0.7049` on changing lamps (well below passive HMM `0.7756`, slightly above `0.70` defer-only).
- **M1B / M2B (`m6_prior_adapt.json`):** Unlabelled `M=64` prior EM rescues `B=2` Q2 (`0.700 -> 0.757`) and exposes `InfoGain` vs `BrierGain` objective mismatch (`BrierGain` matches fixed through `p_work = 0.90`: `0.1387 vs 0.1388`; mismatched prefix `0.90 -> 0.20` harms by `+0.0792`).

## 3. Canonical Manuscript & Verification Commands

- **Single paper:** `paper/main.pdf` (**85 pages**, **77 source files** in `paper/afterimage-tex.zip`, **57 checked stages**, **77 bookmarks**, **136 internal links**, **0 blank pages**, **0 Overfull/undefined/missing-char errors**).
- **Tectonic path:** `C:\Program Files\WindowsApps\OpenAI.CodexPrimaryRuntime.v26-1130-87-0_26.1130.87.0_x64__3k8sg7r9htsxt\dependencies\native\tectonic\tectonic.exe`.

Verify everything without PyTorch (~9s):
```powershell
$env:OPENBLAS_NUM_THREADS="1"; $env:OMP_NUM_THREADS="1"; $env:MKL_NUM_THREADS="1"
.\.venv-cpu\Scripts\python.exe -m scripts.check_unnamed
.\.venv-cpu\Scripts\python.exe -m scripts.check_physical_audit
.\.venv-cpu\Scripts\python.exe -m scripts.check_adaptive_diagnosis
.\.venv-cpu\Scripts\python.exe -m scripts.check_delayed_question_ladder
.\.venv-cpu\Scripts\python.exe -m unittest tests.test_delayed_question_ladder tests.test_adaptive_diagnosis tests.test_unnamed tests.test_physical_audit tests.test_splits
```

## 4. Next Open Frontiers

1. **Online OOD-channel adaptation & multi-session amortization:** Test whether updating the 4-bin emission channel online from unlabelled wait pairs in the deployment room eliminates Rung 1's `-13.1 pp` `combined_ood` calibration-shift reversal, and evaluate multi-session amortization (`K = 1, 2, 4, 8` rooms sharing one hidden mapping) to identify the exact break-even session count where net Q2 beats deferral.
2. **Continuous online regime tracking for M1B:** Replace static fixed-prefix prior EM with a discounted changepoint filter to cure the `+0.0792` mismatched-prefix failure.
3. **Prospective confirmatory protocol draft:** Draft one narrow, preregistered protocol for explicit owner approval before evaluating any new locked layout cohort.
