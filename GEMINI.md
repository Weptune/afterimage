# Continuing afterimage

Start on the private branch `codex/dream-study-handoff`, based on the five-seed development study at `205c793`. Read [the paper draft](docs/paper_draft.md), [protocol](docs/dream_contamination_protocol.md), [preregistration draft](docs/preregistration_draft.md) and [plan](PROJECT_PLAN.md). Commit new work in milestones and write the command, runtime, files, failure cases and interpretation to the research log. Keep previous evidence and run directories intact.

## Current evidence

The development study now includes five trained GRU seeds, the recontact assay, a calibrated Reality Ledger and four one-glance policies. Direct recontact gave a mean donor-minus-neutral Brier difference of +0.002. None of the five world-level intervals excluded zero in the positive direction. Injected persistence passed the development check in all five seeds. The final cohorts remain unused.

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

Expect donor geometry disagreement counts of 44 and 47. The bundled checkpoint is for exercising the pipeline. The five paper models are 3000-update layer-normalized GRUs with seeds 1729–1733. Restore each to `runs/dream-contamination-v1/train-ln-s<seed>/sequence/step-003000.pt` from the original training workspace. Compare `Get-FileHash -Algorithm SHA256` against `checkpoint_sha256` in [the historical manifest](docs/final_freeze_manifest.json). Summary JSONs are tracked under `docs/evidence/dream-contamination-v1-*`. The raw training runs and checkpoints were ignored by Git. The private repository had zero GitHub Releases on 8 December. Earlier runs used a different Python/PyTorch environment. Matching a seed alone cannot establish identical weights.

## Work order

1. Fetch the five original checkpoints from the training machine and verify all five byte hashes against the historical candidate manifest. If they are lost, train a separately versioned replication, rerun development controls and register the replacement hashes.
2. Repeat the instrumented development assay. Publish per-world donor truth, precontact readout and matched real-input checks. Fit a dream-time readout on independent worlds and validate calibration at the actual intervention time. Estimate donor effects separately for agreement and conflict. Add a matched-history donor and a common readout or native forecast to isolate content from history and readout changes.
3. The outbound turn update for partial and indirect recontact has been repaired. Refit all probes on development worlds, including those used for the direct score. Keep the earlier values labeled with their original implementation. Compare the ledger against shrinkage toward the prior without a ledger. Treat entropy-guided inspection as exploratory until it beats both random and fixed policies under equal budgets.
4. Write one definitive protocol with the target effect, minimum meaningful effect and uncertainty rule before testing. Lock the source, checkpoint bytes, cohorts and scorer. Run the registered standard and planted arms on both untouched cohorts. Publish the resulting intervals and decision even if the experiment is inconclusive.
5. Use a recorded trial selected by a rule set before final evaluation. Show sensor disconnect, donor intervention, real frame, pre/post forecasts and the aggregate across worlds. Export the figure, replay and paper from the same raw rows. Keep the older rotation video labeled Study 0.

## Final evaluation

The checked-in historical manifest predates the audit. Regenerate it after the reviewed protocol and implementation are committed using `python -m scripts.freeze_final` with the five identified checkpoints present. Record its printed digest with the agreed protocol before evaluation. The final commands are given in [the preregistration draft](docs/preregistration_draft.md). The original CPU estimate was roughly 2.7 hours for 20 primary-condition runs. Re-estimate on a development cohort with the revised code. Reserve separate time for secondary horizons, report production and any retraining. Keep the repo private and draft public-facing material from measured results.
