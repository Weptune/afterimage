# Afterimage: Can a World Model Tell What It Saw from What It Dreamed?

> **Development update, 8 December 2026.** With identical blind actions in two fresh mazes, five replacement GRUs ranked the maze facing a wall higher 70.4% of the time on average. After sensory recontact, ordinary donor-state substitution produced a wholly positive error interval in one seed. Planted persistence did so in all five. The historical and replacement studies used distinct weights. [Replication report and figure](evidence/dream-replication-20261208/README.md)

## Measuring and correcting dream contamination after sensory recontact

**DRAFT, development evidence only.** The contamination estimand went through three designs because the first two failed their positive-control gate; only the third (per-arm readouts) is validated, and earlier numbers (0.005 against a blank control, 0.017 against a reset control) are reported only as superseded. Every number below comes from development cohorts (seeds 500000 and up), five training seeds of one small model family, and a deterministic raycaster. Nothing was preregistered or run on a locked final cohort. The literature comparison is in progress. Numbers marked [DEV] must be replaced by locked-cohort results before any submission.

## Abstract
We ask whether content a recurrent world model generated while its sensors were disconnected persists as a false belief after real observations return, and whether a source-aware ledger and a one-glance reality check can limit the damage. In a controlled raycaster assay with a donor-state swap, a no-dream-content control and a persistence positive control, we find [DEV] no reliable donor-minus-neutral difference after direct recontact: donor-state substitution changes Brier error by 0.002 against a neutral in-distribution control read with per-arm probes (per-seed range -0.008 to 0.013, no positive lower confidence limit across the five seeds), while the same assay detects planted persistence in all five seeds (0.010 to 0.054). A reset control gives 0.017, which mostly reflects rebuilt versus carried state. A minimal provenance-linked ledger, with shrinkage weights fitted on a disjoint calibration cohort, improves proper score and risk-coverage when no real view covers a queried fact (Brier +0.091, AURC 0.473 to 0.380) without hurting observed facts. An entropy-guided single look beats random looks by 0.03 to 0.04 Brier gain but not reliably per seed, and a second look adds nothing over random. A corrected replication with five retrained models gave +0.0076 after direct recontact (1/5 positive intervals) and +0.0664 with planted persistence (5/5). Across 54 fresh maze pairs with identical actions and opposite endpoint wall labels, per-model ranking accuracy before recontact was 63–76%. A causal effect of a confirmed false belief after sensory recontact remains unresolved.

## 1. Introduction
Plausible generated frames do not show that a model tracks evidence. We study a temporal failure mode: after an explicitly sensor-disconnected rollout, does model-generated content survive the return of real observations? We do not claim that source labels, memory swaps or hallucination detection are new. The contribution we test is the controlled dream, recontact, revision and limited-verification protocol and its estimands.

## 2. Related work (abstract level, incomplete)
See `docs/related_work_matrix.md`. Memory and revisit benchmarks (MIND, MemoBench, R2M-Bench, WorldMemBench) test consistency on return, hallucination work (MMBench2, MEND) detects and corrects errors, and Interactive Neural Computers performs memory transplantation. Revisit with Evidence links geometry updates to sensor support and validates them against historical views (sections 3.2 and 3.4).

## 3. Task and estimands
Episode phases, sources (`observation`, `imagination`, `inference`, `unknown`, `scoring_only`) and leakage barriers are specified in `docs/dream_contamination_protocol.md`. The wall-ahead fact (3 cells) is read by logistic probes on the frozen state, fitted on separate worlds, one per arm. The primary controlled estimand is Brier(donor-swap false dream) minus Brier(neutral mean-state dream), each read with its own probe, with the identical real recontact frame; the world is the analysis unit.

## 4. Models
Baseline: a recurrent (GRU) world model with a layer-norm observation head, 3000 updates, five seeds (1729 to 1733). A plain observation head saturates its posterior (state identical across worlds, probe at chance) and cannot be assayed. Reality Ledger: `docs/reality_ledger.md`.

## 5. Results [DEV]

### Historical CPU study
**Assay validity.** Probe AUC from rebuilt states is about 0.99 (direct) and 0.97 (partial) and about 0.5 for 60° views, which are excluded from inference. Replays are deterministic and arms share real inputs (tests).
**Contamination.** Validated estimand (direct recontact, blind 12, fresh cohort): 0.002 (per seed -0.002, 0.007, -0.008, 0.013, -0.001; 0/5 intervals wholly above zero); own dream vs neutral -0.006. Positive control: 0.048, 0.054, 0.054, 0.043, 0.010 (5/5 above zero). Superseded designs: a shared probe gave 2/5 detection and the blank control 3/5, so their small positive effects (vs reset 0.017, vs blank 0.005) are not interpreted. Dream length was swept only with the reset control (0.028, 0.012, 0.008 at 4, 12 and 30 steps) and has not been re-run with the validated estimand.
**Ledger.** Direct 0.000, partial 0.000, indirect +0.020, none +0.091 Brier gain; AURC 0.443 to 0.401 and 0.473 to 0.380. A first version with fixed 0.5 shrinkage hurt partial views by 0.057 in every seed (reported in `docs/reality_ledger.md`).
**One-glance check.** Budget 1, uncertainty minus random +0.041 (own) and +0.033 (swap), minus fixed +0.017 and +0.013; budget 2 minus random −0.024 and −0.022; oracle corrects 0.81 facts per look against 0.47.

### Replacement models and matched-action pairs

Five GRUs were retrained for 3000 updates using the original seed configurations and mixed precision on an RTX 3050. In the corrected direct-recontact assay, mean donor-minus-neutral Brier was +0.0076 (one positive lower interval) and planted persistence was +0.0664 (five positive lower intervals). The postcontact assay reused historical development worlds. A separate blind-state probe fitted on 150 worlds reached AUC 0.518–0.716 against donor wall geometry.

To test whether the starting image contributed information beyond the action script, we ran 100 new pairs of mazes with identical blind actions within each pair and a single initial image per maze. In 54 pairs, one endpoint faced a nearby wall and the other did not. Correct rankings were 41, 39, 41, 35 and 34 of 54 in model-seed order. Four of five pair-bootstrap 95% intervals exceeded chance. A forecast can exploit visual layout cues from the initial frame. These data establish a predictive contribution from the image in this task and leave open how an erroneous prediction affects a model after recontact. [Figure, full intervals and score definitions](evidence/dream-replication-20261208/README.md)

## 6. Limitations
One toy fact type; one model family and size; deterministic raycaster; fixed start pose; probe and weights fitted per model; blank state out of distribution; same worlds reused across seeds in one cohort; no natural-error cohort analysis, correction latency, selective-repair metric or noise stress tests; no learned gate or learned look policy; development data throughout.

## 7. Discussion
The defensible reading today is a small donor-minus-neutral development estimate in this model family. A planted control was detected across all five seeds. Estimating a detection floor requires varying the injection strength. In the separate ledger experiment, shrinkage toward the observed base rate improved scores when no real view covered the query. Confirmatory runs on two locked cohorts, a full-text related-work review and a second architecture are required before any claim beyond that.

## 8. Reproducibility
Code at the repository revision recorded in each run manifest; commands in `scripts/`; raw rows in `runs/dream-contamination-v1/` (not versioned) and summaries in `docs/evidence/`.
