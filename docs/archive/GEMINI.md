> **Historical document.** For the current project, see the [README](../../README.md) and [contributor guide](../../CONTRIBUTING.md).

# Afterimage | Current Antigravity entry point

**Start with [ANTIGRAVITY_START_HERE.md](ANTIGRAVITY_START_HERE.md).** Read all twelve sections in order, in chunks if needed. Use the [evidence map](../AFTERIMAGE_EVIDENCE_MAP.md), [current status](STATUS.md) and [single manuscript](../../paper/main.pdf). The 15 December 2026 research checkpoint is `a7c07c1` on the local `codex/integrated-paper` branch. Stay on its current descendant. Check for a more recent `docs/ANTIGRAVITY_RESUME.md` before starting duplicate jobs.

The first locked study, A/B, was inconclusive overall. The second, C/D, passed its registered criteria. Both are complete. Preserve the locks and every protected range. Pages 56–60 and Appendix K are the latest development results at this handoff. Continue in `paper/main.tex` and rebuild `paper/main.pdf`.

## Historical record only

All sections below this point reflect an early maze study. Their branch, proposed jobs, pending verdicts and instructions are obsolete. Do not run the old commands as an onboarding checklist.

### Continuing afterimage (archived)

Start on the branch `codex/dream-study-handoff`, based on the five-seed development study at `205c793`. Read [the paper draft](../paper_draft.md), [protocol](../dream_contamination_protocol.md), [preregistration draft](../preregistration_draft.md) and [plan](PROJECT_PLAN.md). Commit new work in milestones and write the command, runtime, files, failure cases and interpretation to the research log. Keep previous evidence and run directories intact.

## Current evidence

**Resume in the existing checkout** at `C:\Users\abhin\afterimage` on `codex/dream-study-handoff`. The checkout contains the replacement weights and newer work beyond the replication archive and the remote branch. Check `git status --short --branch` and the existing run directories before starting jobs. The [matched-history results and figure](../evidence/matched-history-20261208/README.md) are the latest completed intervention study. Continue from the work order below.

| To find | Start here |
|---|---|
| Research question, paper claims and remaining experiments | [Paper draft](../paper_draft.md), [project plan](PROJECT_PLAN.md), [related work](../related_work_matrix.md) |
| What was tried, why the controls changed, and remaining weaknesses | [Research log](RESEARCH_LOG.md), [progress](PROGRESS.md), [known issues](KNOWN_ISSUES.md) |
| Earlier wall memory and subsequent five-seed replication | [Study 0](../wall_memory_study.md), [replication report and restore commands](../evidence/dream-replication-20261208/README.md) |
| Matched-history intervention, sham, readouts and raw records | [Implementation](../../afterimage/matched_history.py), [assay runner](../../scripts/matched_history_assay.py), [aggregate](../evidence/matched-history-20261208/summary.json), `runs/matched-history-v2-20261208/s<seed>-p<arm>/` |
| Weights and auxiliary benchmarks | `runs/replication-20261208/s<seed>/sequence/step-003000.pt`, [ledger vs prior](../evidence/dream-replication-20261208/ledger-vs-prior.json), [donor dependence](../evidence/dream-replication-20261208/dependence-check.json), `runs/reality-check-20261208/` |
| Split definitions and rules for locked evaluation | [Protocol](../dream_contamination_protocol.md), [preregistration draft](../preregistration_draft.md), [freeze script](../../scripts/freeze_final.py) |

Five replacement GRUs finished 3000 updates each on the RTX 3050, seeds 1729–1733. The corrected assay produced +0.0076 Brier after direct recontact (1/5 positive intervals) and +0.0664 with planted persistence (5/5). The historical CPU study gave +0.002 and 0/5 in the ordinary condition. The development worlds were reused across these two studies. A new same-action test uses 100 independent pairs of mazes and a fixed probe per model. Read [the results and reproduction commands](../evidence/dream-replication-20261208/README.md) first. The locked final outcomes remain unmeasured.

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

Expect donor geometry disagreement counts of 44 and 47. The bundled smoke checkpoint exercises the pipeline. The original paper checkpoints are unavailable. The replacement models and every raw row are in the local handoff archive. Extract it, clone its Git bundle, and copy its `runs` folder into the clone as described in the replication report. The GitHub branch alone does not contain those files. Matching a seed does not guarantee matching weights. Check the five digests in the new evidence summary. Preserve the [historical manifest](../final_freeze_manifest.json).

## Work order

1. Finish the one-glance comparison on cohort 1850000. At handoff all five own-dream row files existed. Check swap-arm jobs and outputs before launching anything. For each seed and dream type, verify the full set of 100 world IDs for every policy and budget, uniqueness of those rows, and observations actually spent. Then run [the benchmark reporter](../../scripts/benchmark_reality_check.py). Report paired gains and collateral flips against both fixed and random looks. Include inconclusive or adverse comparisons.
2. Close the matched-history study record. Check each arm's manifest, seed, checkpoint hash and raw rows. Report signed target shifts alongside absolute wall-versus-sham shifts, off-heading effects and native RGB error. A signed sham near zero can conceal large individual perturbations. Treat the 481 eligible cases as model–world evaluations on 100 shared worlds. Preserve the failed pilot and stratify by seed where selectivity is weak.
3. Update the paper, research log, progress, plan and evidence index with both benchmarks. Commit the scripts alongside their summaries and regenerate the portable handoff with the new raw rows. The existing replication archive predates matched history.
4. Pursue the next mechanistic question on fresh development worlds. Direct observation preserves the GRU memory vector while recomputing the posterior latent. Could an edit that is quiet in the first corrected prediction reappear when vision is removed again? Before running, specify post-recontact blind horizons, identical action streams, a matched sham, planted persistence and a no-edit baseline. Score target and off-heading forecasts as well as native predictions against simulator truth at each actual endpoint. Record negative outcomes and register any final test separately. Final cohorts A and B remain reserved.

## Final evaluation

One paper-critical example is seed 1731. Its unedited precontact latent readout had AUC .499, yet the wall edit shifted that readout by +.786. Moving a probe score demonstrates that the intervention can steer the score. Evidence that the model uses the edited wall content also needs an independent behavioral measure, such as a target-specific change in its native forecast. Keep this seed visible in the table and interpretation.

The checked-in historical manifest predates the audit. Generate a separate manifest after the reviewed protocol and implementation are committed. Use the replacement checkpoint template and output path in the preregistration draft. Record its printed digest with the agreed protocol before evaluation. The final commands are given in [the preregistration draft](../preregistration_draft.md). The original CPU estimate was roughly 2.7 hours for 20 primary-condition runs. Re-estimate on a development cohort with the revised code. Reserve separate time for secondary horizons, report production and any retraining. Check current repository visibility before sharing artifacts. Draft public-facing material from measured results.
