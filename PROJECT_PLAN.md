# afterimage research plan

> **Scope check:** this roadmap now covers both parts of the project: (1) every material requirement in the original build brief and (2) the focused visual-memory research program and paper. The original brief used the working name *Hypnagogia*; the accepted project name is **afterimage**, and this plan, repository, interface, and paper use afterimage. See the [assignment traceability and acceptance matrix](docs/assignment_traceability.md) for a requirement-by-requirement audit, current evidence, and remaining work. “Implemented” below means code or an artifact exists; it does not imply every proposed scale-up or publication-quality result is complete.

## What success means

afterimage is both a runnable research instrument and a defensible study. It is complete when a new contributor can set it up on supported Windows hardware, reproduce the pinned upstream baseline and the frozen reference results, run the strict observation-disconnected Dream mode without leakage, inspect honest comparisons and failure cases, and export the same data to a usable static research page and video. The paper is complete when its central claim survives a preregistered held-out test, independent training seeds, meaningful controls, uncertainty analysis, and a literature review that supports only appropriately narrow novelty language.

The project is **not yet at that finish line**. The initial end-to-end implementation is unusually broad and several showcase artifacts already exist, but the strongest current wall-recall result is on a fixed-position, deterministic raycaster and a deliberately selected paired challenge cohort. The main remaining risk is scientific scope: turning that result into a controlled, independently replicated claim and extending it beyond exact-position rotation without making the paper depend on an unvalidated grander claim.

For a detailed current-state audit, including what is done, partial, and pending, see [assignment traceability](docs/assignment_traceability.md). The stages below make that audit actionable.

## Goal

Turn afterimage into a reproducible research project on when an action-conditioned visual world model remembers a place, retrieves the relevant evidence, and predicts a view after the sensor goes blind. Build the paper around interventions that expose what memory causes a model to predict. The longer-term ambition is to extend this from fixed-position camera rotation to spatial memory across movement and world edits.

The central question is not whether two forecasts differ. It is whether the correct history makes a forecast closer to its own world, whether swapping that history shifts the forecast toward the donor world, and whether the model succeeds when exact replay cannot answer the query.

## Current result

Three separately initialized compressed visual-memory models each selected the correct wall in 256 of 256 recipient forecasts on one fixed cohort of 128 matched map pairs. Swapping only their visual codes shifted every forecast toward the other world's wall. Swapping the GRU state preserved the original choice. The recurrent baseline chose at chance. The test included left and right rotations, blind full turns, short excursions, 0–200 observed waits and withheld headings.

This establishes visual recall and angular interpolation in a deterministic raycaster at a fixed camera position. It is a strong project demonstration and a promising paper result. It does not establish general spatial mapping, navigation after walking, real-world robustness or novelty over all existing memory-augmented world models. All three checkpoints use the same paired test maps and inherited base weights, so they are not three independent evaluations. A full RGB store with known camera geometry has slightly lower pixel error than the compressed model.

## Research thesis and novelty strategy

Do not describe memory augmentation, persistent visual memory, memory transplantation, or out-of-view change evaluation as novel in themselves. A preliminary literature check already found direct overlap: *Interactive Neural Computers* (submitted 24 Nov 2026) reports swapping explicit donor memory to causally change a world model's rendered output; MIND evaluates memory consistency and revisitation under actions; MemoBench tests changed objects disappearing and reappearing. WorldMem and other spatial-memory systems also retrieve views for consistent revisits. These works make the broad framing and the proposed memory-swap operation prior art.

**Current novelty verdict: not established; likely narrow and incremental as currently scoped.** The candidate distinction is the exact controlled task: pixel-identical anchor observations from matched hidden maps, a common blind action script, prediction of an unobserved angular view, and crossed visual-code/recurrent-state interventions scored against both possible worlds. That is a specific evaluation protocol, not a new world-model architecture, and even that distinction needs a paper-by-paper comparison before it can be claimed. The current 128-pair result is a promising project demonstration, not sufficient evidence of research novelty or generalization.

The contribution can become more compelling if the study shows something existing benchmarks do not directly isolate: whether a model's retained visual evidence, rather than recurrent state, pose oracle, nearest-frame copying, or decoder bias, is sufficient to determine a counterfactual *action-conditioned novel view* under controlled uncertainty. The hidden-edit extension is not automatically novel either; MemoBench is close on off-screen changes. It would need to add a distinct capability test, for example selective transfer of edit-relevant geometry under uncertain pose while preserving unrelated scene facts, with explicit memory/state cross-swaps and matched compute/storage baselines.

Treat that as a research hypothesis. Before using “novel,” make a comparison table against Interactive Neural Computers, MIND, MemoBench, WorldMem, Video World Models with Long-term Spatial Memory, and causal interchange-intervention work. State exactly which benchmark axis, estimand, model class, or result is absent from each closest study. If no consequential gap remains, reposition afterimage as a careful replication/diagnostic portfolio study rather than implying a novel method.

## Phase 1: make the result reproducible

- Clone the private GitHub repository onto a second clean machine and follow CLAUDE.md.
- Reproduce CPU tests and the bundled checkpoint's 128-pair scores without using local runs.
- Confirm pinned code, dependency versions, checkpoint hashes, dataset hashes and CPU/GPU decision agreement.
- Add a manifest validator that rejects train/test map overlap, mismatched anchor hashes, inconsistent actions, missing targets, mismatched checkpoint IDs and corrupt archive hashes.
- Make study collection and scoring resumable and atomic. Emit one run manifest with source revision, commands, hardware, precision, timings, parameters, pair eligibility and exclusions.
- Keep all outputs in machine-readable form. The rounded showcase images must never replace float forecasts used in analysis.

## Phase 2: lock a statistically meaningful benchmark

Create separate development, validation and final cohorts by map fingerprint and seed range. Freeze the final cohort before model tuning. Use at least 256 matched pairs per final cohort and two independently generated cohorts. Record every attempted candidate and rejection. Keep the visible-difference challenge set, but also include a representative distribution of target differences and ambiguous cases.

Balance turn direction, heading, query angle, exposure length, delays, detours, wall-difference magnitude, map seeds and rendering settings. Test both remembered and withheld views. Preregister the exact matching rule, tie tolerance, outcome definition, thresholds, model selection rule and stopping criterion.

Use the map pair as the primary sampling unit. Report pair-bootstrap intervals and between-training-seed variation separately. The two lanes in one pair and multiple recipients from the same pair are dependent. Do not claim 256 independent examples from 128 pairs.

### Required controls

- Original and normalized GRU, with and without the full look-return training clip.
- Empty memory, random memory, wrong-heading memory and time-shuffled memory.
- Visual-code swap, GRU-only swap, full swap and same-world placebo.
- Exact saved-frame copy, nearest-view copy, shifted RGB cache, and full RGB with known camera geometry.
- Oracle renderer, labeled explicitly as simulator ground truth.
- Multiple memory capacities measured in total bytes, including metadata and indexes.

For each pair report recipient error to both possible walls, donor-preference margin, exact tie status, image error and the actual forecast pixels. Verify that visual-memory swapping causes the predicted image to follow the donor and that GRU-only swapping does not. Include cases where no method can distinguish the two targets.

## Phase 3: establish training and architecture effects

Run at least five independent model initialization seeds. Separate the normalization, context length, open-loop horizon, view codec and retrieval changes into controlled ablations. Match data, transitions, optimizer updates or compute as appropriate, and explain any comparison that cannot hold every budget fixed.

Evaluate memory capacity, codec width, calibration data volume, update count, blind horizon, delay, coverage and query distance from the nearest stored view. Compare learned calibration with the known camera transform. Measure both paired wall-choice accuracy and pixel error. Include training and inference time, peak memory, storage bytes and latency.

Add camera changes, variable turn increments, field of view, resolution, palette and ray-rendering variations. Introduce action noise, dropped observations and uncertain heading. Report how retrieval confidence changes when a view is missing or odometry is wrong.

## Phase 4: move beyond a fixed camera

The current 24-slot memory assumes fixed position and exact discrete turns. Extend carefully.

1. Add a pose-graph memory of local learned views, still using privileged relative pose only as a separately labeled oracle.
2. Add translation trajectories and route reversals. Test loops, detours, new approach directions, long gaps, partial overlap and no-overlap transitions.
3. Replace exact pose with action odometry, then introduce controlled noise and drift. Test whether revisits can correct accumulated error.
4. Add an object or wall edit that occurs out of view. Test that unchanged regions persist, edited regions update, and the change remains after occlusion and a new visit.
5. Only then learn memory writes, merging, retrieval and uncertainty. Compare learned retrieval against fixed geometric rules at matched byte and compute budgets.

The high-value final task is a counterfactual revisit. Two worlds look identical at the anchor, one hidden wall is edited, the model observes evidence, then moves blind and returns by a new route. Swapping the memory should switch only predictions affected by that edit. This pairs visual spectacle with a scientifically interpretable causal result.

## Phase 5: paper

Working title: Afterimage: Intervening on Visual Memory in Action-Conditioned World Models.

Proposed outline:

1. Abstract with the frozen test result, baseline, interval, and limits.
2. Introduction explaining why aggregate rollout error does not show whether the model retained a specific visual fact.
3. Related work on recurrent model-based memory, persistent video/world-model memory, view synthesis and causal interventions.
4. A formal paired-world task definition, intervention rules and scoring estimands.
5. Model and training methods, including the negative posterior diagnosis and memory architecture.
6. Benchmark construction, candidate eligibility, map splits, hardware, seeds, compute budgets and statistical unit.
7. Results for recall, withheld-view prediction, swaps, controls, ablations, uncertainty and movement generalization.
8. Limitations covering the procedural raycaster, pair selection, fixed position and exact action tracking.
9. Conclusion restricted to the behavior actually measured.

Required paper assets include a frozen test manifest, reproducible figure scripts, pair-level data, exact checkpoint digests, commands, environment record, bibliography, failure cases and a concise film rendered only from stored experimental outputs. Verify every table against the raw data. Make any final-test changes trigger a new held-out cohort.

## Literature starting point

- Mastering Memory Tasks with World Models, on recurrent state-space memory for model-based reinforcement learning.
- Video World Models with Long-term Spatial Memory, on geometry-grounded revisits in generated video.
- WorldMem, on state-indexed memory-frame retrieval for world simulation.
- Beyond Pixel Histories: World Models with Persistent 3D State, on learned scene, camera and renderer state.
- Inducing Causal Structure for Interpretable Neural Networks, on interchange interventions.
- Causal Triplet, on intervention-centric representation evaluation under distribution shift.

These are starting references, not a complete novelty search. Update the literature review before selecting a venue or making a priority claim.

Additional close work found in the December 2026 novelty check:

- *Interactive Neural Computers* directly reports a donor-memory transplant that changes rendered output while holding other state fixed. This is especially close to the proposed intervention; compare the experiment designs and task differences before claiming novelty.
- *MIND* benchmarks memory consistency, revisitation and action control in interactive video worlds.
- *MemoBench* benchmarks a changing object disappearing and returning in its updated state, making the proposed hidden-edit extension overlapping prior work.

## Execution sequence

**First**, verify a fresh clone and the bundled results. **Second**, make the manifest and scorer robust, then run five training seeds across two locked cohorts. **Third**, produce a paper-quality control comparison with map-pair intervals. **Fourth**, prototype pose-aware memory on a walk-away and revisit benchmark. **Fifth**, add the out-of-view edit intervention if pose and retrieval results hold up. **Finally**, freeze tests, run the final experiment, draft the paper from raw results and publish only when the owner chooses to change repository visibility.

## Selected primary references

- [Mastering Memory Tasks with World Models](https://arxiv.org/abs/2403.04253)
- [Video World Models with Long-term Spatial Memory](https://arxiv.org/abs/2506.05284)
- [WorldMem](https://arxiv.org/abs/2504.12369)
- [Beyond Pixel Histories: World Models with Persistent 3D State](https://proceedings.mlr.press/v306/garcin26a.html)
- [Inducing Causal Structure for Interpretable Neural Networks](https://proceedings.mlr.press/v162/geiger22a.html)
- [Causal Triplet](https://proceedings.mlr.press/v213/liu23a.html)
- [Interactive Neural Computers](https://arxiv.org/abs/2611.32811)
- [MIND: Benchmarking Memory Consistency and Action Control in World Models](https://arxiv.org/abs/2602.08025)
- [MemoBench: Benchmarking World Modeling in Dynamically Changing Environments](https://arxiv.org/abs/2606.27537)
