# Dream-contamination protocol (v0.1 DRAFT, development only)

Status: **draft**. Nothing here is preregistered. No locked final cohort has been generated or evaluated. Implementation: `afterimage/contamination.py`, `scripts/dream_assay.py`, `tests/test_contamination.py`. Outputs go to `runs/dream-contamination-v1/`.

## Data types and streams
- `observation`: pixels rendered by the simulator and handed to the agent (`Observation`, immutable, `source="observation"`). `Agent.see` rejects anything else.
- `imagination`: model state from action-only rollout (`Imagination`). Never passed to `see`.
- `inference`: probe probabilities read from the model state. Not fed back.
- `unknown`: not yet represented (no ledger exists; belongs to Stage 3).
- `scoring_only`: simulator truth, held by `Evaluator`. `Agent` holds no simulator reference (tested).

## Episode
1. Observe: initial real frame plus 4 actions, each followed by a real frame.
2. Blind: H actions (default 12), model transition only. The simulator advances on a separate path for scoring.
3. Reconnect: after a turn of k steps from the dream-end heading, one real frame is supplied. `direct` k=0, `partial` k=1 (15°), `indirect` k=4 (60°), `none` no frame.
4. Probe: the model turns back k steps open-loop; fact queried at the dream-end heading.

**Fact:** wall within `NEAR`=3.0 cells straight ahead (ray march on the grid; evaluator only).
**Readout:** logistic probe on `[hidden memory, latent]`, fitted on probe-training worlds (seed range 400000+) using a mix of reset (no-dream) and dream-carried states (`--probe-mode mixed`, default; `removed` reproduces the first pilot); assay worlds are 500000+. Map fingerprints are checked disjoint at run time.

## Conditions per world and recontact setting
- `own`: dream-carried state, standard recurrent update.
- `removed` (no-dream control): agent reset at reconnect, sees only the recontact frame. Caveat: this also discards pre-blind observed history. Undefined for `none`.
- `donor swap`: dream generated from another assay world with identical actions replaces the agent's own dream (counterfactual false content).
- `placebo`: same-world replay; must give an identical readout (determinism check).

## Estimands
- **DCE (pilot form):** per-world Brier(own) − Brier(removed) and Brier(own) − Brier(donor swap), same real recontact frame and actions, bootstrap over worlds (2000 resamples). Positive means the dream hurts.
- **Primary controlled DCE (superseded, see docs/preregistration_draft.md item 1):** the false-swap-vs-removal form below was replaced by the per-arm-readout false swap vs a mean-state neutral arm after the validity gates.
- **Superseded primary form:** Brier(donor-swap false dream) − Brier(removed), same real recontact frame (`DCE_false_swap_vs_removal_brier`). Positive means false dream content hurts.
- **Wrong-state rate / confidence curve:** share of worlds where P(wrong state) exceeds τ ∈ {0.5…0.9}. A DCR requires a decisive recontact; reported only for `direct`.
- **Natural false dream:** dream-end readout on the wrong side of 0.5, no hand picking. Counterfactual (swap) results are never mixed with natural rates.
- Not yet implemented: correction latency, selective repair score, calibration curves, risk–coverage.

## Unit and splits
One world per unit in the pilot (matched map pairs arrive with the final generator). Splits: probe-train 400000+, dev 500000+. Calibration, validation and locked-final cohorts are **not yet generated**.

## Validity gates (status)
| Gate | Status |
|---|---|
| Exact same real inputs across arms | tested (last real observation and truth equal) |
| Deterministic replay | tested; placebo difference exactly 0 |
| No oracle leak into agent | tested structurally; no call tracing of the report path yet |
| Scoring detects persistent false content, no false flag on null | passes on synthetic rows; **passes end to end for direct and partial recontact** on the layer-norm checkpoint (monotone in injected persistence, intervals exclude zero at 0.5 and 0.9). Not met for `indirect` recontact: readout AUC ≈ 0.5, so that condition is uninterpretable |
| ≥5 training seeds, two held-out cohorts | five seeds done on one development cohort (direct DCE small, positive in 5/5 seeds, CI above 0 in 3/5); second independent cohort not run |

## Known threats (found in the pilot)
1. (Mitigated, not removed.) The probe was first fitted on no-dream states; dream-carried states may be off its training distribution. DCE vs removal can then reflect readout shift, not belief carryover.
2. `Agent(persistence=λ)` blends the dream latent into the post-recontact latent as a positive control. It failed on the 120-update smoke checkpoint and on a plain-head model (saturated posterior: state identical across worlds, probe AUC 0.5). It works on a layer-norm-head model trained 3000 updates (`configs/dream-contamination-local.json`).
3. One training seed only; dev worlds only; the reset control also discards observed history; donor swap is a counterfactual, not natural error. A five-seed replication is required before any claim.
4. Sample size: `scripts/precision_sim.py` shows 200 worlds give about ±0.013 Brier half-width at the seed-1729 variance, but the five-seed effects are smaller (0.002 to 0.030), so size the final cohort from the five-seed spread and plan for several hundred worlds per cohort.
