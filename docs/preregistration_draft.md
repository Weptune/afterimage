# Candidate preregistration for the donor-state experiment

**Draft, 8 December 2026.** The manifest at `205c793` identifies the earlier candidate. Its source hashes predate the turn repair and run validation. The two reserved final cohorts have no reported outcomes. The [corrected development replication](evidence/dream-replication-20261208/README.md) uses five replacement weights. Review the matched-history design and dependence assumptions before recording a replacement digest.

## Primary question and decision

On direct recontact after 12 blind actions, quantify Brier(donor state) minus Brier(mean-state control) per world, each arm evaluated by its own probe trained on 150 separate worlds. The historical JSON key is `DCE_false_swap_vs_neutral_armprobe_brier`. The donor may agree with the recipient. A wrong-dream-only analysis would require its own eligibility rule and validated precontact readout. Keep all candidate worlds in the primary analysis.

Use the original five model seeds (1729–1733), two cohorts of 400 distinct worlds starting at 2000000 and 3000000, and persistence settings 0 and 0.9. The historical rule requires a positive across-seed mean and world-bootstrap lower 95% limit above zero in at least four seeds in **each** standard cohort. The planted-arm lower limit must exceed zero for every seed in cohort A. Report the planted control in B separately. Failure of the validity check makes the study inconclusive. Report means and intervals for each seed even when the decision is negative. An equivalence claim requires a prospectively justified margin and corresponding interval analysis.

The donor for row i is also a recipient in another row. Evaluate donor reuse in the uncertainty calculation on development data before registration. Recheck the positive control on fresh development worlds after the probe/turn change. Prespecify any dependence correction and secondary schedule (partial recontact and blind 4/30) before final data collection. The commands below cover the primary horizon only. The ledger and active looks are separate exploratory studies.

## How to run after registration

Run modules from the repository root with the CPU environment. Verify exact checkpoint bytes, use a clean source commit and create a separate candidate with `python -m scripts.freeze_final --checkpoint-template "runs/replication-20261208/s{seed}/sequence/step-003000.pt" --output docs/replication_freeze_manifest.json`. Record its printed canonical SHA-256 outside the run outputs. The historical manifest cannot validate the revised runner.

```powershell
# Set $lock to the independently recorded digest.
foreach ($cohort in 'A','B') {
  $start = if ($cohort -eq 'A') {2000000} else {3000000}
  foreach ($seed in 1729..1733) {
    foreach ($arm in '0','0.9') {
      & $py -m scripts.dream_assay --checkpoint "runs/replication-20261208/s$seed/sequence/step-003000.pt" --out "runs/final-$cohort-$arm-s$seed" --worlds 400 --probe-worlds 150 --blind 12 --dev-base $start --persistence $arm --manifest docs/replication_freeze_manifest.json --lock-sha256 $lock
      if ($LASTEXITCODE) {throw "Assay failed for $cohort $seed $arm"}
    }
  }
}
& $py -m scripts.final_analysis --manifest docs/replication_freeze_manifest.json --lock-sha256 $lock --cohort 'A=runs/final-A-0-s{seed}' --cohort 'B=runs/final-B-0-s{seed}' --pc 'A=runs/final-A-0.9-s{seed}' --pc 'B=runs/final-B-0.9-s{seed}'
```

Save every run's rows, summary, model digest and registered source. The analysis checks the checkpoint identity, settings, lock, expected seeds and map fingerprints, matched sensor streams and recomputed direct results. The historical control failures and changes in estimand remain in RESEARCH_LOG.md. The original duration estimate was about 2.7 CPU hours for 20 runs.
