# Preregistration DRAFT (not frozen, not submitted anywhere)

Everything below is a proposal built from **development** data (dev cohorts 500000+ and 600000+, five training seeds of the layer-norm model). Nothing has been run on a locked final cohort and none has been generated. Freeze (hash) this file, the cohort manifests and the scorer before generating final cohorts.

## Question and hypotheses
Does a false open-loop dream measurably worsen later predictions after the same real evidence returns (H1), is source-aware updating better at preventing it (H2, needs the Reality Ledger, not built), and so on (H3, H4 need the active-check policy, not built). Only H1 is testable today.

## Primary estimand (H1)
Per-world Brier(donor-swap false dream) − Brier(blank-dream control), direct recontact (k=0). The blank control runs the same blind actions from an all-zero state, so only dream content differs (`DCE_false_swap_vs_blank_brier`). The reset control (`..._vs_removal_brier`) is secondary because it also changes the dynamics, blind horizon 12, same real recontact frame and actions. World is the unit; 95% bootstrap CI over worlds; training seeds reported separately (five). Decision: content-specific contamination is supported only if the across-seed mean is positive and the world-level CI excludes zero in at least 4 of 5 seeds in **both** final cohorts. Development data (third cohort, blind 12) gave a mean of 0.005 with 1 of 5 seeds above zero, so the expected outcome is a null result with an upper bound of roughly 0.01 Brier; plan and write the paper for that case.

## Pre-specified secondary and sensitivity analyses
- Partial recontact (k=1); blind horizons 4, 12, 30 (all reported, none chosen post hoc).
- Reset control and the history-preserving "stale" control, reported but not decisive (reset changes dynamics; stale holds a wrong pose).
- Wrong-state confidence curve at τ = 0.5 to 0.9 for direct recontact.
- Positive control (persistence 0.9) must give a positive world-level CI in all seeds or the run is declared invalid.
- `indirect` (k=4) is excluded from inference because the wall readout has AUC about 0.5 there (development finding); it is reported as a null-signal condition.

## Design
Two independently generated final cohorts, at least 400 worlds each (development effect sizes are 0.002 to 0.03 Brier with per-world SD about 0.10, so 400 worlds give about ±0.009 half-width; see `scripts/precision_sim.py`). Probe fitted on separate calibration worlds, mixed reset and carried states. Splits by map fingerprint, disjointness asserted at run time. Models: `configs/dream-contamination-local*.json`, 3000 updates, seeds 1729 to 1733 (frozen before final evaluation; do not retrain after seeing final results).

## Exclusions and reporting
No world is excluded post hoc. Report all worlds, any failures, natural false-dream rates (separately from counterfactual swap effects), raw per-world records, hashes and runtimes.

## Known deviations from PROJECT_PLAN.md
Natural-error cohort analysis, DCR with a preregistered threshold, correction latency, selective repair, calibration curves and the active reality check are not yet implemented.
