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

## Resolved design decisions (candidate; owner approval pending; validity gate now PASSED on development data, see item 4)
1. **Primary estimand (revised after two failed validity gates, see item 4):** per-arm-readout false-swap effect. Neutral arm = dream started from the average post-observation state of calibration worlds (seeds 900000+), same blind actions, same real recontact; arms are read with probes each fitted on that arm's own states on probe-training worlds (`DCE_false_swap_vs_neutral_armprobe_brier`). Per-arm probes remove readout-calibration shift. Reset, stale, blank and shared-probe variants are secondary.
2. **Primary condition:** direct recontact, blind 12. Partial recontact and blind 4 and 30 are secondary and fully reported. Indirect (60°) is excluded from inference (probe AUC about 0.5).
3. **Decision rule:** supported only if the across-seed mean is positive and the world-level 95% CI is above zero in at least 4 of 5 seeds, in both cohorts A and B. Anything else is reported as no reliable effect.
4. **Run validity (positive control):** the persistence-0.9 arm must give a world-level CI above zero for the primary estimand in all five seeds in cohort A, otherwise the run is INVALID and the null is not interpretable. Persistence is applied only to arms that contain dream content (a blank dream has none); the first version applied it to the blank arm too and the primary estimand failed to detect it, which is why this rule was changed on development data before any final run.
   **History: this gate FAILED twice before the final design.** With persistence applied only to the false-swap arm, the primary estimand detected the injected persistence in 3 of 5 seeds (effects 0.143, -0.007, -0.070, 0.066, 0.103; seeds 1730 and 1731 do not, and in 1731 the blank arm is itself worse than a persisted false dream because the all-zero state is out of distribution). Before the first fix (persistence also on the blank arm) it detected it in 0 of 5 (effects 0.00 to 0.02), while the reset-control estimand detected it in 5 of 5 (0.13 to 0.16). Gate not loosened. A second attempt (mean-state neutral arm, shared probe) detected the planted persistence in 2 of 5 seeds (effects 0.088, -0.001, -0.142, -0.072, 0.119). The shared probe was the cause: arms differ in state distribution so Brier differences mixed carryover with readout shift. Third design (mean-state neutral arm, per-arm probes) on fresh cohort 1300000+: planted-persistence effect 0.048, 0.054, 0.054, 0.043, 0.010, world-level CI above zero in **5 of 5 seeds (gate PASSED)**; the weakest seed (1733) has a detection floor of about 0.01 Brier. Unmodified model, fresh cohort 1400000+: direct 0.002 (per seed -0.002, 0.007, -0.008, 0.013, -0.001; 0 of 5 above zero), partial 0.005 (1 of 5). The primary estimand and its gate were chosen on development cohorts 1200000+ to 1400000+, so the final cohorts remain untouched.
5. **Cohorts:** A = seeds 2000000+400, B = 3000000+400, unique map fingerprints, disjoint from eight development splits (`scripts/freeze_final.py`, `docs/final_freeze_manifest.json`). Training seeds 1729 to 1733; models are not retrained after the freeze.
6. **Analysis:** `scripts/final_analysis.py` (verifies file hashes against the manifest, world counts and the validity rule, then applies the decision rule). Tested only in dry-run mode on development data.
7. **Runtime estimate (2-core CPU, measured on development runs):** about 8 minutes per seed per cohort per persistence arm at 400 worlds, so 5 seeds x 2 cohorts x 2 arms is about 20 runs, roughly 2.7 hours. Run sequentially with `scripts/dream_assay.py --worlds 400 --dev-base <cohort start> [--persistence 0.9]`.
8. **Not part of the confirmatory run:** ledger and reality-check results stay development-only until their own preregistered cohorts exist.
