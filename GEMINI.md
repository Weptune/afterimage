# Continuing afterimage

Start on the branch `codex/dream-study-handoff`, based on the five-seed development study at `205c793`. Read [the paper draft](docs/paper_draft.md), [protocol](docs/dream_contamination_protocol.md), [preregistration draft](docs/preregistration_draft.md) and [plan](PROJECT_PLAN.md). Commit new work in milestones and write the command, runtime, files, failure cases and interpretation to the research log. Keep previous evidence and run directories intact.

## Current evidence

Five replacement GRUs finished 3000 updates each on the RTX 3050, seeds 1729–1733. The corrected assay produced +0.0076 Brier after direct recontact (1/5 positive intervals) and +0.0664 with planted persistence (5/5). The historical CPU study gave +0.002 and 0/5 in the ordinary condition. The development worlds were reused across these two studies. A new same-action test uses 100 independent pairs of mazes and a fixed probe per model. Read [the results and reproduction commands](docs/evidence/dream-replication-20261208/README.md) first. The locked final outcomes remain unmeasured.

A simulator replay found opposite wall facts in 47 of 100 donor pairs on the unmodified-model cohort and 44 of 100 on the planted-control cohort. Swapping the entire state also changes observed history. The historical primary score measures donor-state substitution and decodability under separate probes. A claim about a specific false dream requires establishing what the donor model predicted before recontact. The calibrated ledger and one-glance results are separate development experiments.

## First session on Windows

From the repository root, fetch the branch, use the pinned CPU setup and run the development-only checks below. Existing users can reuse the CPU environment. Each assay output directory must be fresh.

```powershell
git fetch origin
git switch codex/dream-study-handoff
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/setup.ps1 -Device cpu
$py = ".\.venv-cpu\Scripts\python.exe"
& $py -m unittest discover -s tests -v
& $py -m scripts.audit_donors
& $py -m scripts.dream_assay --checkpoint artifacts/rotation-v1/gru/step-000120.pt --worlds 4 --probe-worlds 12 --blind 2 --dev-base 1510000 --out runs/gemini-smoke
& $py -m scripts.describe_donor_strata runs/gemini-smoke
```

Expect donor geometry disagreement counts of 44 and 47. The bundled smoke checkpoint exercises the pipeline. The original paper checkpoints are unavailable. The replacement models and every raw row are in the local handoff archive. Extract it, clone its Git bundle, and copy its `runs` folder into the clone as described in the replication report. The GitHub branch alone does not contain those files. Matching a seed does not guarantee matching weights. Check the five digests in the new evidence summary. Preserve the [historical manifest](docs/final_freeze_manifest.json).

## Work order

1. Rebuild the replication summary from the archive and check the paired-action figure. The paper draft separates historical CPU results from the corrected replication.
2. Implement the matched-history experiment in the [execution queue](PROJECT_PLAN.md#current-execution-queue-for-gemini-and-claude). Deliver the per-pair trace, precontact forecasts, common postcontact readout and positive and negative controls before scaling training.
3. Use new development worlds for tuning, log their fingerprint ranges in the freeze script, and keep the two reserved final cohorts closed until registration. Benchmark ledger shrinkage against a prior-only baseline and compare one-glance policies at equal observation budgets.
4. Register the estimand, dependence-aware interval, minimum meaningful effect and selection rule for a replay. Then run the frozen protocol once on both final cohorts and publish the intervals regardless of direction.

## Final evaluation

The checked-in historical manifest predates the audit. Generate a separate manifest after the reviewed protocol and implementation are committed. Use the replacement checkpoint template and output path in the preregistration draft. Record its printed digest with the agreed protocol before evaluation. The final commands are given in [the preregistration draft](docs/preregistration_draft.md). The original CPU estimate was roughly 2.7 hours for 20 primary-condition runs. Re-estimate on a development cohort with the revised code. Reserve separate time for secondary horizons, report production and any retraining. Check current repository visibility before sharing artifacts. Draft public-facing material from measured results.
