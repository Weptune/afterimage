> **Historical document.** For the current project, see the [README](../../README.md) and [contributor guide](../../CONTRIBUTING.md).

# Afterimage | 16 December 2026

## Current work — Leaving a record before a reset

The [90-page manuscript](../../paper/main.pdf) adds the [physical-record pilot](../evidence/physical-record/README.md) on page 73 with Figure 45 and Appendix O on page 90. After a memory reset, the reader retrieves a missing clue and checks for stale images. Three positions support 85% recall and perfect detection of the opening-frame replay, versus 85% recall and 70% camera accuracy at the best two-position payoff. Later replay after the move fools the frozen rule every time. The proof and pilot use supplied marker positions and an independent starting reference. The build checks 61 stages and 85 sources.

The [preservation record](../PRESERVATION_2026_12_16.md) documents the verified local snapshot of both workspaces, seven Git branches, 6,922 run files and 19 handoff attachments.

## Earlier work on 16 December 2026 — Calibrating evidence and pricing the next check

The [88-page manuscript](../../paper/main.pdf) now covers online detector calibration, neural button representations and optional stopping on pages 70–72 and 88. See the [results and reproduction guide](../evidence/epwm-self-cal/README.md), [neural development history](../evidence/epwm-self-cal/DEV_HISTORY.md) and [exact stopping plan](../EPWM_REPAIR_STOPPING_PLAN.md). The build checks 60 stages and 82 source files. Verified 140 internal links and 81 bookmarks. The 47 targeted tests passed. A fresh replay of validation from the final checkpoints matched the stored aggregate scores.

Active plus idle calibration improves the occluded adaptive condition from 39.1% to 52.0% in the supplied working fixture and fails when the corruption is action-only. The separate map tracker cuts wrong repairs after a remap from 27.2% to 12.1%. The final structured neural model reaches 64.3% on noisy stale-frame development episodes against 35.0% and 36.5% for flat baselines. Earlier evaluation-pool contact is disclosed. The added camera calibration context has an inconclusive neural effect. The saved neural model uses a frozen scalar detector and still fails under silent remapping.

Given the true map, a known repair question and two optional checks at 0.05 each, exact net reward is 0.729 under the frozen noisy detector channels. At roughly 0.0663 per check the planner defers immediately. A hypothetical perfect map for 0.40 clears the deferral baseline after 14 rooms under those conditions. The actual eight-click calibration scored 0.644 across 16 rooms with mandatory checks. Under a symmetric pair of named targets, scalar histories without a map anchor leave repair ambiguous, even across rooms.

## Previous delayed-question results

The [85-page paper](../../paper/main.pdf) corrects the M4/M3B/M5 descriptions against code and adds a two-page, four-rung delayed-question ladder under noisy uncropped $36\times 36$ RGB and anonymously permuted buttons (pp. 68–69, Figures 40–41, Table 30), with Appendix M on page 85. See the [prospective plan](../DELAYED_QUESTION_LADDER_PLAN.md), [results and reproduction guide](../evidence/delayed-question-ladder/README.md), [durable continuation guide](../ANTIGRAVITY_RESUME.md) and [standalone source](../../paper/afterimage-tex.zip). The build checks 57 stages and 77 source files. Verified 136 internal links, 77 bookmarks and zero blank pages. All 42 targeted tests in `test_delayed_question_ladder`, `test_adaptive_diagnosis`, `test_unnamed`, `test_physical_audit` and `test_splits` passed without PyTorch.

- **Delayed-question ladder — Combined Rung 3 (`noise_stale` + held-out opaque equal-price buttons, pp. 68–69):** Using 3-seed zero-label `FullBoardChangeCNN-PU` trained on 6,144 boards, frozen strictly on 2,048 disjoint calibration boards (0 test leakage; 6 saved checkpoints; literal replayed stale frames + matched $\sigma=14$ noise; wait vs. acted-unchanged FP 0.040 vs. 0.043), and evaluated on 42 disjoint sign patches (`3 seeds × 256 layouts`), adaptive `PU-soft4` reaches **78.6%** at $B=2$ (`Q1=0.1035`, `Q2=0.774 / net 0.274`, `Q3=96.6%`, `map_acc=50.7%`), beating calibration-conditioned fixed (`64.1%`, `+14.5 pp [+5.0, +23.5]`), independent replay (`62.4%`, `+16.2 pp [+8.0, +24.1]`), hand rule (`70.6%`) and history-blind (`25.0%`). At $B=3$, `PU-soft4` reaches **90.6%** (`1.0%` wrong, `98.2%` Q3) vs. `78.7%` fixed (`+11.9 pp [+5.0, +19.4]`).
- **Verified failure boundaries (pp. 68–69):** (1) **Calibration price & leakage:** 8 equal-price clicks cost `0.40` (net Q2 `0.761 -> 0.261`; `-1.068` at standard `0.24` push fees), while standard `0.03/0.24` pricing leaks `Flash` (`zero_cal` `30.5% -> 55.7%`). (2) **Unidentifiable faulty-room calibration:** under `stale_camera`, mapping entropy stays at `3.178` nats (`log 24 = 3.178`), Q2 defers `100%` (`0.0%` wrong), Q3 hits `99.0–99.3%`. (3) **Unseen `4×4` occluder calibration shift:** frozen `soft4` rescues Rung 3 from hard-threshold collapse (`4.6% -> 40.2%`, wrong `12.4% -> 1.3%`), yet on Rung 1 frozen adaptive (`40.3%`) loses to fixed (`53.4%`, `-13.1 pp`; test-labelled oracle channel recovers `61.9% vs 56.0%`). (4) **Wrong maps, remaps & literal frozen camera:** wrong/remapped controls collapse to `-25%..-69%` (`17.8–25.0%` wrong); Rung 4 shows a literal frozen opening frame with distinct bays leaks staleness via `face_B` (`0.5623` nats IG; matched base bays restore `0.000` nats). All locked cohorts (`A–D`) and reserved ranges remain untouched.

## Previous snapshot, 15 December 2026 (Adaptive boundaries, composition, prior vs. objective mismatch & uncropped full-board vision)

The [82-page paper](../../paper/main.pdf) adds seven pages on adaptive boundaries, delayed questions, raw-RGB diagnostics, closed-loop recovery, zero-exposure multi-step composition, prior-vs.-objective mismatch and uncropped $36\times 36$ vision (61–67), with methods on page 82 (Appendix L). See [Plan 1](../ADAPTIVE_DIAGNOSIS_PLAN.md), [Plan 2](../COMPOSITIONAL_DIAGNOSIS_PLAN.md), [results and reproduction guide](../evidence/adaptive-diagnosis/README.md), [durable continuation guide](../ANTIGRAVITY_RESUME.md) and [standalone source](../../paper/afterimage-tex.zip). The build checks 55 stages and 73 source files. Verified 130 internal links, 74 bookmarks and zero blank pages. All 36 targeted tests in `test_adaptive_diagnosis`, `test_unnamed`, `test_physical_audit` and `test_splits` passed without PyTorch.

- **Zero-exposure multi-step composition (p. 66, corrected against code):** In the 2-bay room with five primitives and simulator-supplied binary push/light response bits (illustrative `12x12` RGB tiles return each commanded bay's base tile without motion/LED in stale mode), turning/toggling on step 1 yields 0/432 pixel diffs (0.000 nats IG), trapping greedy 1-step InfoGain at 0% composition and 50.0% exact Bayes mode accuracy (0.0559 exact / 0.0568 learned MSE). Across 5 draws (`18601–18605`; **256 training streams × 96 steps per fit** from 384 generated streams; 0/0 exposure to withheld routes), exact enumeration of 4-step lookahead over a learned post-state-factored (6-channel) model composes with 80–100% path probability (mean 92%), beating the informed best fixed sequence (0.02361, 88.8% Bayes acc) on **5/5 draws** (0.02126–0.02178, mean 0.02145; exact Bayes decoder accuracy 88.9% on gathered histories; informed adaptive optimum 0.02118), while an unfactored 20-cell ablation fails on MSE (0.03219). Flipping the step-3 response bit reverses step 4 in 5/5 draws; `shared_power` stays at 50.0%.
- **Prior mismatch vs. objective mismatch & uncropped $36\times 36$ vision (p. 67, corrected against code):** Updating only $\hat{\pi}$ from `M=64` unlabelled prefix boards rescues M2 `B=2` Q2 repair (0.7000→0.7571, +9.6 pp norm. gain) yet *worsens* Q1 MSE under Shannon `InfoGain` at $p_{\text{work}}\in[0.5,0.8]$ (objective mismatch); switching to 1-step `BrierGain` closes 88–99% of the working-heavy gap and matches fixed through $p_{\text{work}}=0.90$ (0.1387 vs. 0.1388), while a mismatched prefix (0.90→0.20) harms MSE (+0.0792). Dropping the $12\times 12$ crop, a zero-label 46,705-param `FullBoardChangeCNN` (800 steps, 3 seeds, $q_{96}$ threshold, 2,400 pairs/rung on 42 disjoint patterns) scores 100.0% on `noise_stale`, 96.6–96.9% on `illum/jitter/distractor` and 76.3% on `combined_ood` (88.6% sup.; exact equality 47.8–51.0%). Separately, for detector seed 0, an informed planner using hard ($q_{90}$) vs. 4-bin channels estimated from labelled evaluation pairs under true physical rates reduces `combined_ood` adaptive risk 0.19826→0.16597 (fixed 0.19849→0.16696; adaptive gain +0.00023→+0.00099).
- **Adaptive boundary, delayed questions, cropped vision & recovery (pp. 61–65):** Five fresh draws (`18101–18105`) beat informed fixed (0.09054) at 0.08596–0.08671 and the equal-fee randomized fixed frontier (0.1058), tie a 2-line rule (0.08487) and reverse for $p_{\text{work}}\ge 0.6$; 6-state delayed questions expose a 3-way first-action conflict and 7/7 byte-identical memory flips; cropped zero-label `CNN-PU` reaches 97.0–99.9% on five nuisances and 80.8% on the $4\times 4$ occluder; active probing cuts post-restart deferral to 11.1–11.9% under fixed/randomized outages (0% censored) while losing on weak motors and display echo. All reserved cohorts remain closed.

## Previous unnamed-states snapshot, 15 December 2026

The [72-page paper](../../paper/main.pdf) adds five pages on discovering equipment failures and choosing experiments (56–60), with methods on page 72. See the [development plan](../UNNAMED_STATES_PLAN.md), [results and reproduction guide](../evidence/unnamed-states/README.md) and [standalone source](../../paper/afterimage-tex.zip). The build checks 49 stages and 65 source files. Verified 106 links and 67 bookmarks. All 145 targeted tests passed.

A first failure can be flagged by deliberately testing something expected to move. Learning from repeated failures without equipment labels produced three persistent states on three independent samples. One state marked stalled boards with 93.65% sensitivity and a 1.71% false positive rate. The repair planner avoided costly errors on the fixed outage but skipped 35.14% of repairs after restart. The display could still hide a working motor.

Both fits with a ninth command learned when to try a flash, an excluded door or a candidate. On a balanced four-condition forecast task they achieved .08781 and .08612 mean squared error against the informed fixed optimum .09054 and adaptive optimum .07881. The learner sees ranked actions and registered image differences. The action menu, information rule and rank are supplied. No reserved cohorts were used.

Next, test whether the learned tree generalizes to unseen equipment mixtures, ordinary video noise and new layouts. Separate forecast gain from repair value and retain the exact fixed and adaptive comparisons. The first light result alone is matched by copying the last flash.

## Previous physical checks, 15 December 2026

The previous 66-page draft added a physical test of the lamp interpretation and a test of the motor itself. See the [plan and subsequent decisions](../PHYSICAL_AUDIT_PLAN.md) and [evidence with reproduction commands](../evidence/physical-audit/README.md). The standalone source archive compiled from 59 files. Verified 102 internal links and 61 bookmarks. All 136 targeted tests passed.

All three frozen visual systems made identical choices on 2,048 new layouts. We count them once. The basic planner pays for a physical push on 20.03% of boards and solves 95.15% on streams with occasional reversals. With a dead motor it mistakes stillness for confirmation. Given a model of possible permanent breakdown, all ten refits test an excluded door on the fifth silent push. Forbidding the action costs only one or two extra pushes in this case and helps in some others.

Allowing for a breakdown and restart avoids almost all false repairs in a fixed outage by increasing deferral. A display that echoes the original lamp error remains indistinguishable from a healthy result. The movement detector, action menu and fault alternatives are supplied. These experiments use a small simulated world and new development streams. All reserved cohorts remain closed.

## Earlier image-based results, 15 December 2026

The previous 61-page build added a visual test of correlated failures. See pages 49–51 and 65, the [experiment plan](../VISUAL_DIAGNOSTIC_PLAN.md) and the [archive and commands](../evidence/visual-diagnostic/README.md). Development only. All 124 targeted tests passed. The source archive compiled from 55 files. Verified 98 internal links and 56 bookmarks.

Nine predictors trained on randomly inspected images. The first family reached 90.50% correct. The colour-preserving variant could anticipate which lamp would repeat another but often bought both. We used the frozen networks’ forecasts to place doors in a common order and estimated a joint outcome table with 8,192 additional training boards. On 256 fresh layouts each of three fits solved 4,096 of 4,096 cases with at most one faulty colour group. It also failed every one of 4,096 cases with two or three faulty groups. Swapping the target, switch and faulty groups gives identical pixels under every inspection. Timing mattered, with 90.22% after independent schedule replay at the same average spend.

The action set, tile registration, possible lamp appearances, ordering rule and finite search are supplied. The next study above tests a different observation through mechanical intervention.

## Earlier fallible reference results, 15 December 2026

The previous 57-page build introduced [fallible inspection and timing](../evidence/fallible-reference/README.md) on pages 45–48 and 64. The [plan](../FALLIBLE_REFERENCE_PLAN.md) records the sequence of development experiments. The source archive builds in a clean directory with 52 files. Verified 95 internal links and 52 bookmarks. All 112 targeted tests passed.

In 32 bays the frozen visual policy can almost reach the single-query limit even with 16 plausible targets, but loses badly when the instrument reverses answers. With two candidates the correct door and the polarity of the instrument are jointly ambiguous. A separate controller learns when to spend one of four checks on a known non-target. At 0.03 per check it solves 94.65% on both 90% and 10% truthful instruments. Timing matters on changing devices. Exchanging the schedules across paired streams reduces net reward from 0.706 to 0.686 with two targets. A random sensor still wastes money. A device stuck on no passes every control.

The next study above removes the supplied candidate set. Asymmetric errors remain a separate question.

## Earlier visual scaling results, 15 December 2026

The [visual scale and inspection results](../evidence/visual-scale/README.md) now appear on pages 40–44 and 63. The archive scorer reconstructs 81 latch runs and 12 active systems. All 102 targeted tests passed. The source archive compiled independently with 49 source files. Verified 91 internal links and 47 bookmarks. All new work uses development data.

At 600 updates, the 112K recurrent network scored 49.90% on a focused prediction that the larger models solved. With six times the updates it reached 100%. The 30.6M model only received the three selected frames. On full pictures ordinary image loss left decisions at chance. Using paired fault interventions alongside image loss on temporal summaries restored 100% without event timestamps. Input normalization is consequential.

At 32 bays the original RGB repair network reached 99.96% when given the new inspection policy. The reverse exchange left it at 75%. We train with four and eight doors and test with up to 32 aligned sign strips. There are at most two plausible targets. The next study above varies ambiguity and reference reliability. Keep the current 32-bay comparison as a development result and protect all reserved cohorts.

## Previous sensor results, 14 December 2026

The [46-page manuscript](../../paper/main.pdf) now follows the sensor experiments through a repaired camera and a healthy world that exactly imitates a fault. See [pages 34–39 and the archived experiments](../evidence/active-recheck/README.md). All 94 targeted tests passed. The original reconstruction covers 25 trained policy scores and the paired stream decisions. A separate check covers all 30 width runs and seven direct measurement budgets. We verified 41 bookmarks, 89 internal links and the 45 files in the TeX archive. Development only.

The one-check planner takes exact wiring recovery from 44.84% to 90.52% under clipping. A frequency monitor misses swaps, so an occasional trusted comparison is necessary under our uniform population. A designed check of the correction gets 95.71% in the first 32 episodes after an unexpected repair. A separate network trained on sparse comparisons improves from 50.78% with random fields at the same purchase events to 61.00%. The most common available label ties it. Identical histories under a healthy device cost 88.01 unnecessary checks per 100 histories.

The width study on page 39 changes the decision to spend a check. Across 705 to 530,433 parameters every run scored 62.24% when required to make one check. The known-direction expected ceiling is 64.34%. Scaling the raw visual models and their data remains open.

The next open question is how to choose evidence when the reference can also fail. Preserve the matched healthy controls. Distinguish two agreeing but dependent devices from independent evidence. Specify when the true cause is identifiable before training. Continue in the single manuscript.

## Previous calibration study

The [40-page manuscript](../../paper/main.pdf) adds a physical wiring diagnostic on pages 31–33. The [new evidence](../evidence/active-calibration/README.md) includes exact schedules, raw responses, fitted sensor readers and an independent scorer. All 82 targeted tests passed. There are 35 bookmarks and 82 verified internal links. This is development work. No reserved cohorts, external submission or push.

Six chosen compound measurements distinguish all 4,096 tables. Nine are necessary and sufficient in the worst case with one wrong answer. Two wrong reports can defeat the check. A learned seven-weight tick reader matched a hand rule at 128 fresh angles but both failed under cropping. The original inspection models remain frozen.

## Previous manuscript revision

The [single integrated paper](../../paper/main.pdf) now covers the full experimental sequence. See the [paper guide](../../paper/README.md) for its page map, build command and archive. The source and figures in the ZIP were compiled in isolation. The PDF has 32 bookmarks and 77 verified internal links. Both archived analysis checks passed again. This was a manuscript revision with no new training or reserved evaluations.

## Latest development results

The latest runs used development data only. All 75 targeted tests passed.

- After two exchanges the best full lookup on the rounded route recovers 26.7–33.3% of physical destinations. Keeping two decimals of soft state distinguishes all required answers on the finite grid. Six trusted source observations calibrate the operators.
- Modular visual planners now consume rendered frames. Supervision remains on exchange, offer and flash reading. The mixture learns the initial board from downstream outcomes with a frozen token-trained planner. It recovers opposite pairs exactly on the nominal test and compresses 24 displayed boards into 4–10 codes. All five planners pass every nominal pair. The direct reader failed in two runs.
- On a separate block at 12 rotations, four-event registration raised mean complete-pair success from 9.7% to 89.5%. Across all eight wheels the aligned result is 25,744/28,800. All 2,880 original seed-one actor replays agree with the simulator latch.
- The 125 prediction files, new weights and scripts are archived. All jobs finished. Future work should hold out board designs, remove additional supervision, benchmark under variable action times and test a physical measurement learned from an image. The current nominal boards come from a small fixed template set. Do not describe this as a general learned visual simulator.

## Previous cycle, superseded

# Afterimage | 14 December 2026 | codex/memory-action

The latest completed development cycle starts from b268959. Read docs/evidence/memory-action/README.md and docs/MEMORY_ACTION_PLAN.md. The previous 22-page draft included the new experiments and the earlier negative controls. All 67 targeted tests passed. No local training jobs are outstanding. No sealed cohorts were used. No merge or publication.

- 20 matched inspection models trained, all five learned routing runs reached the optimal 0.90 on unseen two-exchange histories. Only 4 of 30 decoded moves matched physical motion, all 30 preserved opposite pairs. Post-hoc rounding preserved 0.90 through tested sequences of 32 exchanges.
- Exact and fitted finite memories verified the three versus four message boundary under different future evidence. The gradient learner was less reliable than exhaustive fitting.
- Second image initialization on fold 0 replicated the supplied visual filter (192/192 decisive pairs) on the original byte-matched frame pools. Remaining folds and seeds are incomplete.
- The new scorer verifies raw archived outputs without weights. All new fitted planner and filter checkpoints are local. Large images are regenerable. Historical cloud-only checkpoints and pending symbolic sweeps should not be assumed available.
- Next test the four-way indistinguishability of moves under an additional observation that can distinguish physically different routes. Implement a visually grounded active policy, evaluate the camera shift and compare stronger baselines. Keep these tasks exploratory.

## Historical status at the previous handoff, superseded

# Live status (updated 14 December 2026, 11:45 IST)

Branch `claude/next-cycle` in the cloud workspace. Last sync to the owner's PC: `5a37a4f` (start of cycle).

## Completed (development)

- Inventory and ledger: all 15 programmed-rotation, 15 learned-transition and 15 MLP-head carousel
  runs have raw rows in the cloud workspace (`docs/evidence/ledger/coverage.md`). Symbolic MLP held-out
  is 5/2,160 (not 0); GRU fold 2 seen is 1,319/1,440.
- Timing v2: every carousel count is unchanged across the four timings.
- One-number memory equals the six-state filter (max difference 1.2e-7 on traces).
- Learned-transition marginal score (501/2,160) is tie-breaking: exact class averaging gives 0,
  matched random perturbations give 480-579.
- RGB component substitution: fold-0 recomposition failure is entirely the photo-bay head.
- Pixel world model: imagines closed shutters after every repair; no positive margin anywhere.
- Four-door simulator, exact passive/parity/noisy/active problems, orbit principle (tests pass).
- Four-door parity, seed 1: filter and learned-transition 100% held-out pairs (folds 0-2 so far);
  pairwise-table readout exactly 0 pairs; MLP and bay-set heads near chance even on seen pairs.
- Filter interventions (fold 0): swapping only the parity probability moves 100% of answers.

## Running (cloud; stops when the session ends)

| Job | Command file | Progress |
|---|---|---|
| Four-door parity images, seed 1 remaining folds, then perception-label comparators, then seeds 2-5 | `runs/queue/fourdoor2.txt` (copy in `jobs/`) | fold 3 of 6 |
| Symbolic parity learners (6 folds x 5 seeds x 4 models) | `jobs/token_learners.sh` | fold 1 of 6 |
| Active learners (3 folds x 5 seeds), then noisy learners, then a 20k-update active run | `jobs/token_learners.sh`, `jobs/active_long.sh` | fold 1 of 3 |
| Learned event times (assistance ladder) | `jobs/learned_time.sh` | pool building |

## Paused (to free CPU for the four-door work; restart with `bash jobs/run_queue.sh jobs/recover_previous_cycle.txt`)

- Previous-cycle recovery: mixed-curriculum seeds d0-i2, d0-i3 done; d0-i4 finishing; d0-i5, d1-i2 not
  started. Per-layout-colour structured runs (q4) and matched latch targets (q3) not started.

## Next

Archive four-door rows, generate numbers, write results into the paper, build and proofread the PDF,
claim ledger, confirmatory protocol draft, bundle to the PC.
