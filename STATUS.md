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
