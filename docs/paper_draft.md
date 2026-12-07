# Afterimage: Can a World Model Tell What It Saw from What It Dreamed?
## Measuring and correcting dream contamination after sensory recontact

**DRAFT, development evidence only. WARNING: the blank-control contamination estimate (0.005) fails its own positive-control validity gate (detects injected persistence in 3 of 5 seeds), so it cannot be read as evidence of absence; see KNOWN_ISSUES.md.** Every number below comes from development cohorts (seeds 500000 and up), five training seeds of one small model family, and a deterministic raycaster. Nothing was preregistered or run on a locked final cohort. No novelty claim is made: the closest paper (Revisit with Evidence, 2611.37026) has not been read. Numbers marked [DEV] must be replaced by locked-cohort results before any submission.

## Abstract
We ask whether content a recurrent world model generated while its sensors were disconnected persists as a false belief after real observations return, and whether a source-aware ledger and a one-glance reality check can limit the damage. In a controlled raycaster assay (observe, blind dream, recontact, probe) with a counterfactual false-dream swap, a no-dream-content control and a persistence positive control, we find [DEV] that false dream content raises Brier error by 0.005 over a neutral blank-dream control (five seeds; interval above zero in one of five), against 0.017 over a reset control, which mostly reflects the difference between rebuilt and carried state rather than dream content. The assay detects injected persistence (0.10 to 0.18). A minimal provenance-linked ledger, with shrinkage weights fitted on a disjoint calibration cohort, improves proper score and risk-coverage when no real view covers a queried fact (Brier +0.091, AURC 0.473 to 0.380) without hurting observed facts. An entropy-guided single look beats random looks by 0.03 to 0.04 Brier gain but not reliably per seed, and a second look adds nothing over random. We report this as a development-stage result with a likely null for content-specific contamination in this setting.

## 1. Introduction
Plausible generated frames do not show that a model tracks evidence. We study a temporal failure mode: after an explicitly sensor-disconnected rollout, does model-generated content survive the return of real observations? We do not claim that source labels, memory swaps or hallucination detection are new. The contribution we test is the controlled dream, recontact, revision and limited-verification protocol and its estimands.

## 2. Related work (abstract level, incomplete)
See `docs/related_work_matrix.md`. Memory and revisit benchmarks (MIND, MemoBench, R2M-Bench, WorldMemBench) test consistency on return, hallucination work (MMBench2, MEND) detects and corrects errors, and Interactive Neural Computers performs memory transplantation. Revisit with Evidence, which separates observations, estimates and hypotheses, is unread; a novelty statement waits for it.

## 3. Task and estimands
Episode phases, sources (`observation`, `imagination`, `inference`, `unknown`, `scoring_only`) and leakage barriers are specified in `docs/dream_contamination_protocol.md`. The wall-ahead fact (3 cells) is read by a logistic probe on the frozen state, fitted on separate worlds. The primary controlled estimand is Brier(donor-swap false dream) minus Brier(blank-dream control) with the identical real recontact frame; the world is the analysis unit.

## 4. Models
Baseline: a recurrent (GRU) world model with a layer-norm observation head, 3000 updates, five seeds (1729 to 1733). A plain observation head saturates its posterior (state identical across worlds, probe at chance) and cannot be assayed. Reality Ledger: `docs/reality_ledger.md`.

## 5. Results [DEV]
**Assay validity.** Probe AUC from rebuilt states is about 0.99 (direct) and 0.97 (partial) and about 0.5 for 60° views, which are excluded from inference. Replays are deterministic and arms share real inputs (tests).
**Contamination.** Table of controls (direct recontact, blind 12): vs reset 0.017 (3/5 seeds above zero), vs stale history 0.06 lower (the stale state holds a wrong pose), vs blank 0.005 (1/5), own dream vs blank 0.000. Dream length (reset control): 0.028, 0.012, 0.008 at 4, 12 and 30 blind steps, the opposite of H1's expected direction.
**Ledger.** Direct 0.000, partial 0.000, indirect +0.020, none +0.091 Brier gain; AURC 0.443 to 0.401 and 0.473 to 0.380. A first version with fixed 0.5 shrinkage hurt partial views by 0.057 in every seed (reported in `docs/reality_ledger.md`).
**One-glance check.** Budget 1, uncertainty minus random +0.041 (own) and +0.033 (swap), minus fixed +0.017 and +0.013; budget 2 minus random −0.024 and −0.022; oracle corrects 0.81 facts per look against 0.47.

## 6. Limitations
One toy fact type; one model family and size; deterministic raycaster; fixed start pose; probe and weights fitted per model; blank state out of distribution; same worlds reused across seeds in one cohort; no natural-error cohort analysis, correction latency, selective-repair metric or noise stress tests; no learned gate or learned look policy; development data throughout.

## 7. Discussion
The defensible reading today is a development-stage negative or weak result for content-specific carryover, a validated assay with positive control, and a source-aware ledger whose gain comes from not trusting dreamed readouts under ambiguity. Confirmatory runs on two locked cohorts, a full-text related-work review and a second architecture are required before any claim beyond that.

## 8. Reproducibility
Code at the repository revision recorded in each run manifest; commands in `scripts/`; raw rows in `runs/dream-contamination-v1/` (not versioned) and summaries in `docs/evidence/`.
