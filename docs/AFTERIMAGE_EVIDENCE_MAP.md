# Afterimage evidence map

Updated 16 December 2026 after the physical-record pilot. The earlier evidence inventory is preserved below. Read [the continuation prompt](archive/ANTIGRAVITY_START_HERE.md) for the assignment. The [single paper](../paper/main.pdf) is the narrative. This is a retrieval index. Main text page numbers locate the studies in the current manuscript. Earlier appendix anchors can be resolved using the linked source. Some historical work only motivated those pages. **A directory appearing here does not give its results confirmatory status.**

Directory links open the evidence, entry links open a selected file, and manuscript links lead to the editable source. Counts include tracked files recursively, including metadata and figures. They are never counts of experiments or independent samples.


## Start here • How the cart decides what to test

| Directory | Entry | Files | Pages and source | What to look for |
| --- | --- | ---: | --- | --- |
| [physical-record](evidence/physical-record/) | [README.md](evidence/physical-record/README.md) | 3 | 73, 90 · [pilot](../paper/physical_record.tex) [methods](../paper/physical_record_methods.tex) | One physical edit carries a missing clue and exposes an opening-frame replay. Later replay defeats the frozen rule. |
| [epwm-self-cal](evidence/epwm-self-cal/) | [README.md](evidence/epwm-self-cal/README.md) | 19 | 70–72, 89 · [epwm](../paper/epwm.tex) [epwm_methods](../paper/epwm_methods.tex) | Online vision calibration, silent remap tracking, neural button dynamics, and exact repair stopping. |
| [delayed-question-ladder](evidence/delayed-question-ladder/) | [README.md](evidence/delayed-question-ladder/README.md) | 12 | 68–69, 88 · [delayed_ladder](../paper/delayed_ladder.tex) [delayed_ladder_methods](../paper/delayed_ladder_methods.tex) | Four-rung delayed-question ladder combining literal noisy `36x36` RGB (3-seed zero-label `FullBoardChangeCNN-PU` frozen strictly on 2,048 cal boards, 6 saved checkpoints) and 8 held-out opaque equal-price button permutations; calibration price, stale unidentifiability, unseen-occluder calibration shift, matched RGB traces and Rung 4 literal frozen-camera audit. |
| [adaptive-diagnosis](evidence/adaptive-diagnosis/) | [README.md](evidence/adaptive-diagnosis/README.md) | 12 | 61–67, 87 · [adaptive_diagnosis](../paper/adaptive_diagnosis.tex) [adaptive_methods](../paper/adaptive_methods.tex) | Exact 51-mixture map, 5-seed replication & 2-line rule (M1); 6-state delayed questions & memory edits (M2); zero-label CNN-PU raw-RGB ladder (M3); randomized-outage recovery (M5); zero-exposure response-bit composition (M4, corrected); prior vs. objective mismatch `BrierGain` (M1B/2B); uncropped `36x36` zero-label vision & 1-seed eval-channel analysis (M3B, corrected). |
| [unnamed-states](evidence/unnamed-states/) | [README.md](evidence/unnamed-states/README.md) | 35 | 56–60, 86 · [unnamed](../paper/unnamed.tex) [unnamed_methods](../paper/unnamed_methods.tex) | First encounter, unlabelled state discovery, transfer to repairs, light challenge and exhaustive adaptive checks. Start with summary.json, sequence-0 and sequence-1, then inspect the raw logs. |
| [physical-audit](evidence/physical-audit/) | [README.md](evidence/physical-audit/README.md) | 16 | 52–55, 85 · [physical](../paper/physical.tex) | Paired lamp histories, motion with known hardware models, restart, action receipts and echo. Supplies boards.npz and fit.npz used downstream. |
| [visual-diagnostic](evidence/visual-diagnostic/) | [README.md](evidence/visual-diagnostic/README.md) | 70 | 49–51, 84 · [visual_diagnostic](../paper/visual_diagnostic.tex) | Learned RGB predictions, redundant readings, joint table, perfect nominal and catastrophic majority failure. Supplies joint-training.npz. |
| [fallible-reference](evidence/fallible-reference/) | [README.md](evidence/fallible-reference/README.md) | 61 | 45–48, 83 · [fallible](../paper/fallible.tex) | More targets, inverted and random references, paid negative controls, timing and stuck answers. Distinguish full perception and supplied candidates. |
| [visual-scale](evidence/visual-scale/) | [README.md](evidence/visual-scale/README.md) | 114 | 40–44, 82 · [visual_scale](../paper/visual_scale.tex) | Width, update and data controls, full-movie predictions, 32-bay transfer, policy and repair exchanges. |
| [active-recheck](evidence/active-recheck/) | [README.md](evidence/active-recheck/README.md) | 52 | 34–39 · [recheck](../paper/recheck.tex) | Learned checks, hidden swaps, changing hardware, trusted comparisons, recovery, matched healthy twins, 30-run scale check. |
| [active-calibration](evidence/active-calibration/) | [README.md](evidence/active-calibration/README.md) | 22 | 31–33 · [calibration](../paper/calibration.tex) | Exact wiring test schedules, errors, camera readings and cropping. The nine-test guarantee has a one-error assumption. |
| [second-question](evidence/second-question/) | [README.md](evidence/second-question/README.md) | 172 | 27–30 · [second_question](../paper/second_question.tex) | Rounded versus soft state, physical lookup, deliberately wrong calibration, visual transfer, alignment. |
| [memory-action](evidence/memory-action/) | [README.md](evidence/memory-action/README.md) | 68 | 21–26 · [s5_decisions](../paper/s5_decisions.tex) [inspection](../paper/inspection.tex) | Message capacity, matched choice of camera and transfer, predictive matrices, second visual initialization, long sequences. |

## The relational core • Why the next question matters

| Directory | Entry | Files | Pages and source | What to look for |
| --- | --- | ---: | --- | --- |
| [fourdoor-development](evidence/fourdoor-development/) | [PREDICTIONS.md](evidence/fourdoor-development/PREDICTIONS.md) | 108 | 17–26 · [s4_parity](../paper/s4_parity.tex) [s6_mechanism](../paper/s6_mechanism.tex) [s5_decisions](../paper/s5_decisions.tex) | Opposite parity, interventions, noisy information, active study and failed shortcuts. Read both prediction notes and the per-run folders. |
| [carousel-folds-development](evidence/carousel-folds-development/) | [folds_table.md](evidence/carousel-folds-development/folds_table.md) | 140 | 14–16 · [s3_carousel](../paper/s3_carousel.tex) [imagined_repairs](../paper/imagined_repairs.tex) | Three folds of matched histories, compact equivalence, symbolic controls, perception and imagination failures. |
| [carousel-timing-v2](evidence/carousel-timing-v2/) | [table.md](evidence/carousel-timing-v2/table.md) | 2 | 14–16, 65 · [s3_carousel](../paper/s3_carousel.tex) | Timing control for the carousel, check which stimulus changed and when. |
| [ledger](evidence/ledger/) | [coverage.md](evidence/ledger/coverage.md) | 2 | 13–26 · [s2b_principle](../paper/s2b_principle.tex) [numbers](../paper/numbers.tex) | Coverage and expected runs behind generated macros. This folder differs from the old dream-era ledgers. |
| [same-odds-development](evidence/same-odds-development/) | [README.md](evidence/same-odds-development/README.md) | 38 | 12–16 · [latch](../paper/latch.tex) [s3_carousel](../paper/s3_carousel.tex) | Early equal-odds construction, latch controls and carousel pairs. Prefer the later fold sweeps for aggregate estimates. |
| [recolor-development](evidence/recolor-development/) | [README.md](evidence/recolor-development/README.md) | 9 | 12–13 · [latch](../paper/latch.tex) | Channel permutation and paint shortcuts, frozen model, label access and nuisance controls. |
| [latch-development](evidence/latch-development/) | [README.md](evidence/latch-development/README.md) | 14 | 12–13 · [latch](../paper/latch.tex) | Old native decisions, probe rescue, action forks and missing image consequences. Also see artifacts/latch-v1. |
| [door-sequence-development](evidence/door-sequence-development/) | [README.md](evidence/door-sequence-development/README.md) | 31 | 10–11 · [door_sequences](../paper/door_sequences.tex) | Sequential world model pilot, sign visibility and memory retention. Single training seed. |
| [painted-route-development](evidence/painted-route-development/) | [README.md](evidence/painted-route-development/README.md) | 8 | 7–11 · [painted_route](../paper/painted_route.tex) | Repainting, stripe baseline, occlusion, route replay. Steering was supplied. |
| [door-identity-pilot](evidence/door-identity-pilot/) | [README.md](evidence/door-identity-pilot/README.md) | 2 | 7–11 · [door_identity](../paper/door_identity.tex) | Location versus sign identity on moving doors. Why heading alone lost its advantage. |

## Completed locked studies and the development work around them

| Directory | Entry | Files | Pages and source | What to look for |
| --- | --- | ---: | --- | --- |
| [confirmatory-final](evidence/confirmatory-final/) | [README.md](evidence/confirmatory-final/README.md) | 5 | 4 · [s2_failure](../paper/s2_failure.tex) | Locked A/B. Recurrence passed, navigation missed criteria. Overall inconclusive. Read the original primary_table.json. |
| [confirmatory-r3-cd](evidence/confirmatory-r3-cd/) | [README.md](evidence/confirmatory-r3-cd/README.md) | 6 | 5–6 · [s2_failure](../paper/s2_failure.tex) | Locked C/D. Both answers at the junction. Confirmed under its protocol. Read verdict.json and both cohort summaries. |
| [dev31-mechanistic-audit](evidence/dev31-mechanistic-audit/) | [agreeing_vs_contradicted_dev30.json](evidence/dev31-mechanistic-audit/agreeing_vs_contradicted_dev30.json) | 4 | 6 · [s2_failure](../paper/s2_failure.tex) | Development-only gate penalties, query dependence and timing checks after C/D. |
| [dev32-baselines-and-angles](evidence/dev32-baselines-and-angles/) | [summary.json](evidence/dev32-baselines-and-angles/summary.json) | 72 | 6 · [s2_failure](../paper/s2_failure.tex) | Fixed heading comparator, angle shifts. Do not transfer its development number to the locked cohorts. |
| [round3-selective-update](evidence/round3-selective-update/) | [README.md](evidence/round3-selective-update/README.md) | 6 | 5–6 · [s2_failure](../paper/s2_failure.tex) | Training variants, quality estimates and bypass audit behind the selective junction model. |
| [round2-epistemic-v2](evidence/round2-epistemic-v2/) | [README.md](evidence/round2-epistemic-v2/README.md) | 4 | 5–6 · [s2_failure](../paper/s2_failure.tex) | Fog, reliability and recontact. Earlier development response to A/B limitations. |
| [gate-audit-20261209](evidence/gate-audit-20261209/) | [README.md](evidence/gate-audit-20261209/README.md) | 4 | 4–5 · [s2_failure](../paper/s2_failure.tex) | Trade-offs of the first-layer gate including degraded evidence and multiple cycles. |
| [natural-recurrence-20261209](evidence/natural-recurrence-20261209/) | [README.md](evidence/natural-recurrence-20261209/README.md) | 4 | 4 · [s2_failure](../paper/s2_failure.tex) | Unedited histories, initial errors and post-correction recurrence. Separate stationary and moving branches. |
| [executed-nav-20261209](evidence/executed-nav-20261209/) | [README.md](evidence/executed-nav-20261209/README.md) | 4 | 4 · [s2_failure](../paper/s2_failure.tex) | Development closed loop. Counts real simulator collisions and open passage. Earlier stationary decisions are different. |

## Development diagnostics that motivated the maze tests

| Directory | Entry | Files | Pages and source | What to look for |
| --- | --- | ---: | --- | --- |
| [arch-compare-20261208](evidence/arch-compare-20261208/) | [README.md](evidence/arch-compare-20261208/README.md) | 47 | 4 · [s2_failure](../paper/s2_failure.tex) | Architecture comparisons, attention manipulations and blind-gap probes. |
| [natural-latency-20261208](evidence/natural-latency-20261208/) | [gru-baseline.json](evidence/natural-latency-20261208/gru-baseline.json) | 1 | 4 · [s2_failure](../paper/s2_failure.tex) | GRU timing baseline. Check the horizon and readout. |
| [dark-reemergence-20261208](evidence/dark-reemergence-20261208/) | [README.md](evidence/dark-reemergence-20261208/README.md) | 3 | 4 · [s2_failure](../paper/s2_failure.tex) | Return to darkness and influence of history after correction. |
| [dose-response-20261208](evidence/dose-response-20261208/) | [README.md](evidence/dose-response-20261208/README.md) | 3 | 4 · [s2_failure](../paper/s2_failure.tex) | Strength of a history perturbation and outcome readouts. |
| [evidence-strength-20261208](evidence/evidence-strength-20261208/) | [README.md](evidence/evidence-strength-20261208/README.md) | 3 | 4 · [s2_failure](../paper/s2_failure.tex) | How degraded evidence changes updating. |
| [matched-history-20261208](evidence/matched-history-20261208/) | [README.md](evidence/matched-history-20261208/README.md) | 3 | 4 · [s2_failure](../paper/s2_failure.tex) | Regularized directions, calibration, matched controls, orthogonal perturbations and precontact validity. |
| [dream-replication-20261208](evidence/dream-replication-20261208/) | [README.md](evidence/dream-replication-20261208/README.md) | 7 | 4 · [s2_failure](../paper/s2_failure.tex) | Five replacement GRUs, reused development worlds, ledger versus prior, donor dependence and real glimpse. |

## Historical work • Provenance and rejected shortcuts

| Directory | Entry | Files | Pages and source | What to look for |
| --- | --- | ---: | --- | --- |
| [dream-contamination-v1-handoff](evidence/dream-contamination-v1-handoff/) | [audit.json](evidence/dream-contamination-v1-handoff/audit.json) | 1 | 4 · [s2_failure](../paper/s2_failure.tex) | Original handoff audit. Do not conflate old and replacement checkpoints. |
| [dream-contamination-v1-pilot](evidence/dream-contamination-v1-pilot/) | [five-seed-s1729-p0.9.json](evidence/dream-contamination-v1-pilot/five-seed-s1729-p0.9.json) | 16 | 4 · [s2_failure](../paper/s2_failure.tex) | Early five-seed donor interventions with and without planted persistence. |
| [dream-contamination-v1-sweep](evidence/dream-contamination-v1-sweep/) | [s1729-blind12.json](evidence/dream-contamination-v1-sweep/s1729-blind12.json) | 15 | 4 · [s2_failure](../paper/s2_failure.tex) | Early blind-horizon sweep. |
| [dream-contamination-v1-blank](evidence/dream-contamination-v1-blank/) | [s1729-blind12.json](evidence/dream-contamination-v1-blank/s1729-blind12.json) | 5 | 4 · [s2_failure](../paper/s2_failure.tex) | Blank-frame comparison. |
| [dream-contamination-v1-ledger](evidence/dream-contamination-v1-ledger/) | [s1729-blind12.json](evidence/dream-contamination-v1-ledger/s1729-blind12.json) | 5 | 4 · [s2_failure](../paper/s2_failure.tex) | First ledger intervention receipts. |
| [dream-contamination-v1-ledger2](evidence/dream-contamination-v1-ledger2/) | [s1729-blind12.json](evidence/dream-contamination-v1-ledger2/s1729-blind12.json) | 5 | 4 · [s2_failure](../paper/s2_failure.tex) | Later ledger variant, keep its controls and cohort separate. |
| [dream-contamination-v1-reality-check](evidence/dream-contamination-v1-reality-check/) | [analysis.json](evidence/dream-contamination-v1-reality-check/analysis.json) | 11 | 4 · [s2_failure](../paper/s2_failure.tex) | Own and swapped manifests and direct-recontact analysis. |
| [dream-contamination-v1-validity](evidence/dream-contamination-v1-validity/) | [armprobe-persistence0.9-s1729.json](evidence/dream-contamination-v1-validity/armprobe-persistence0.9-s1729.json) | 25 | 4 · [s2_failure](../paper/s2_failure.tex) | Early probe-validity and arm-specific comparisons. |
| [view-codes](evidence/view-codes/) | [calibration.json](evidence/view-codes/calibration.json) | 7 | 3 · [wall_recall](../paper/wall_recall.tex) | Turn-indexed visual memory and bank-only swaps. |
| [look-return](evidence/look-return/) | [comparison.json](evidence/look-return/comparison.json) | 2 | 3 · [wall_recall](../paper/wall_recall.tex) | Full look, return and blind clips with matched transition count. |
| [head-comparison](evidence/head-comparison/) | [matched-comparison.json](evidence/head-comparison/matched-comparison.json) | 3 | 3 · [wall_recall](../paper/wall_recall.tex) | Saturation and normalized head experiment. |

## Earlier stand-alone records

These include timing and hardware checks, baseline training, observation images, original dreams and pilot memory traces. Use [the wall study](wall_memory_study.md), [the upstream audit](upstream_audit.md) and [the research log](archive/RESEARCH_LOG.md) for definitions.

[cases.png](evidence/cases.png) · [counterfactuals.png](evidence/counterfactuals.png) · [cuda-extended-timing.json](evidence/cuda-extended-timing.json) · [cuda-local-timing.json](evidence/cuda-local-timing.json) · [cuda-memory.json](evidence/cuda-memory.json) · [cuda-smoke-training.json](evidence/cuda-smoke-training.json) · [cuda-study.json](evidence/cuda-study.json) · [cuda-upstream-trace.json](evidence/cuda-upstream-trace.json) · [extended-timing.json](evidence/extended-timing.json) · [feedforward-training.json](evidence/feedforward-training.json) · [horizon.png](evidence/horizon.png) · [local-timing.json](evidence/local-timing.json) · [memory-pair.png](evidence/memory-pair.png) · [memory.json](evidence/memory.json) · [reset-training.json](evidence/reset-training.json) · [sequence-training.json](evidence/sequence-training.json) · [study.json](evidence/study.json) · [upstream-dream.png](evidence/upstream-dream.png) · [upstream-observation.png](evidence/upstream-observation.png) · [upstream-trace.json](evidence/upstream-trace.json)

## Coverage

50 evidence directories (including `physical-record/` [3 files], `epwm-self-cal/` [19 files], `adaptive-diagnosis/` [12 files] and `delayed-question-ladder/` [12 files] added 15 December 2026 on top of the 46-directory / 1,255-file `a7c07c1` snapshot) and 20 stand-alone files under `docs/evidence`. Local runs, code, paper figures and upstream artifacts live elsewhere. When adding work, append a row here, update the page references and leave the original verdicts intact.
