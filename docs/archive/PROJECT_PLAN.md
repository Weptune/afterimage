> **Historical document.** For the current project, see the [README](../../README.md) and [contributor guide](../../CONTRIBUTING.md).

# Afterimage: Can a World Model Tell What It Saw from What It Dreamed?

## Status on 8 December 2026

Twenty trained models spanning four five-seed architecture/training families (`gru-baseline`, `blind-gru`, `transformer-blind`, `transformer-tagged`, seeds `1729–1733`, CUDA, 3000 updates on identical data) now cover nine controlled development studies; final cohorts A (`2000000+`) and B (`3000000+`) remain untouched and verified 100% map-fingerprint disjoint from all 27 development splits:

1. **Donor-swap replication & same-action blind ranking (`docs/evidence/dream-replication-20261208/README.md`):** Direct donor-minus-neutral Brier averaged `+0.0076` (`1/5` positive IID intervals; circular block bootstrap widens intervals by ≤3.1%) and planted persistence averaged `+0.0664` (`5/5`). On 54 fresh discordant same-action maze pairs (`1600000+`), precontact ranking accuracy was `70.4%` (`gru-baseline`, `4/5`) and `74.4%` (`blind-gru`, `5/5`).
2. **Matched-history blind-state wall intervention, dose–response & SNR (`docs/evidence/matched-history-20261208/README.md`, `dose-response-20261208/README.md`, `evidence-strength-20261208/README.md`):** On 100 fresh shared worlds (`1800000+`, `481/500` eligible; failed pilot on `1700000+` preserved), baseline GRUs showed no reliable positive carryover (`−.025` direct, `1/5` > 0; `−.024` partial, `0/5` > 0; native RGB `+.00008`) while detecting planted persistence down to `λ* = 0.20` (`5/5`, `dev14`) and wiping `+0.70` beliefs even on `SNR = 0.00` uniform gray fog (`−0.0038`, `dev15`).
3. **Post-recontact dark re-emergence & 20-model architectural dissociation (`docs/evidence/dark-reemergence-20261208/README.md`, `arch-compare-20261208/README.md`):** Both GRU families (`gru-baseline` and `blind-gru`) show **`0/5` dark re-emergence** across all horizons (`dev13`, `dev17`, and `dev20` unedited donor swaps: `r = −0.435 / −0.287`). In contrast, **Causal Transformers** (`transformer-blind` and `transformer-tagged`) look corrected at `h=0` (`0/5` positive untagged) yet suffer strong **latent afterimages** when vision goes dark again: `5/5` seeds rebound at stationary `h=2` (`+0.085 / +0.116`), `5/5` tagged seeds rebound at moving `h=4` (`+0.105` shift, `+0.089` Brier, `+0.00048` RGB, `4/5` full behavioral), and on **100% unedited donor dreams (`dev20`, zero synthetic edits)** correlation jumps from `r = −0.27 / −0.20 (h=0)` to **`r = +0.874 / +0.894 (h=2, 5/5)`** (`24×` opposite-dream Brier harm `+0.262 / +0.267`, `5/5`).
4. **Why soft tags fail (H2 falsified) and hard structural KV provenance succeeds (`dev17`, `dev19`, `dev20`):** Direct attention inspection (`attention-mass.json`) shows `76–85%` of post-recontact dark attention in `transformer-blind` — and still `70–85%` in `transformer-tagged` — targets stale pre-recontact imagined keys (`4..15`) vs `6–9%` on the fresh recontact token. Inference-time **`provenance_mask`** (`afterimage/provenance.py`, zero retraining) eliminates dark re-emergence across **10/10 Transformers (`0/5`, `0/5`)**, boosts unedited `baseAUC` (`0.869 → 0.946`, `0.863 → 0.962`), cuts stationary `h=12` center RGB MSE by `37%` (outperforming `kv_flush` and `full_reset`), and achieves the lowest moving `h=4` unedited Brier (`0.1252 / 0.1331` vs `0.1939 / 0.1928` standard).
5. **Auxiliary repair benchmarks:** Calibrated Reality Ledger gains on uncovered views matched a prior-only baseline (`0/5`), and the 5-seed one-glance benchmark (`1850000`, `10,000` rows) found H3 cleanly negative.

The stages below describe the overall research design. Resume at the current execution queue near the end.

**Research plan, implementation blueprint, and Claude handoff**

**Project:** afterimage

**Working tagline:** *A world model's hallucinations can become its memories.*

This plan replaces the earlier paper direction centered on fixed-position wall recall. That experiment remains an important pilot and diagnostic result; it is no longer the paper's main question. The new research program asks whether a predictive world model can separate sensory evidence from its own imagined content, recover when its dream was wrong, and spend limited observations to check the most consequential uncertainty.

The complete original assignment is still in scope: Windows/RTX 3050 setup, upstream reproduction and audit, strict Dream mode, training, experiments, local instrument, figures/video, static site, tracking documents, attribution, and reproducible release. The [assignment traceability matrix](../assignment_traceability.md) maps those requirements to current evidence and remaining acceptance work.

## The hook

Show the model a maze, disconnect its sensors, and let it imagine a route. The imagined route invents a wall. Then reconnect it to reality. Does it treat its own imagined wall as if it had seen it? Does it revise the false belief when a real view contradicts it? If it gets only one brief glimpse of the world, can it choose the best view to check—and then correct the false part without forgetting what was actually observed?

The central question is:

> **When imagination and observation disagree, can a world model tell which is evidence, which is a hypothesis, and what it still needs to check?**

The project studies **dream contamination**: the causal influence of model-generated content on later beliefs and predictions after the sensor reconnects. It pairs this with an ambitious **one-glance reality check**: under a limited observation budget, can the model inspect the most decision-relevant uncertainty and selectively revise its world state?

This is a research proposal, not a claim that current models already possess reliable source awareness. “Saw,” “dreamed,” “inferred,” and “unknown” are operational categories in the task. They do not imply human-like consciousness or memory.

## Why this direction

The repository already has a functioning distinction between observation-conditioned prediction and open-loop Dream. The earlier work found that a compact recurrent baseline could produce plausible frames while losing action-specific spatial detail, and that a separate visual-memory variant could recover a withheld wall in the fixed-position task. Those results provide working machinery and a compelling failure laboratory.

The wall result alone now faces a crowded area. Recent work already studies world-model memory and revisits; *Interactive Neural Computers* directly uses donor-memory transplantation to alter generated output. Large-scale work studies predictable and preventable hallucinations; other work detects, localizes, and corrects latent hallucination. *Revisit with Evidence* explicitly separates immutable observations from estimates and generated hypotheses. The new proposal therefore moves the central question from “does memory affect a prediction?” to a temporal failure mode: **does a model mistake its own unsupported prediction for evidence after returning to the world, and can one carefully chosen observation repair that mistake?**

This exact contribution is not guaranteed novel. The first phase must test it against the closest work, especially hallucination correction, evidence-conditioned generation, active perception, and source monitoring. The project must not claim that source labels, uncertainty, memory swaps, or hallucination detection are individually new. The possible contribution is the controlled, action-conditioned **dream → recontact → belief revision → limited verification** protocol, its causal measurement of dream carryover, and a selective-repair method that protects grounded facts while correcting unsupported ones.

## Current evidence and limits

The repository contains a pinned Mini Dreamer reproduction and audit; a modular deterministic predictor; frozen open-loop Dream; a local browser instrument; six core rollout studies; a wall-memory transplantation study; a static research site; real figures and a recorded intervention video; CPU and RTX 3050 evidence; and automated tests. The strongest existing wall-recall result is on a deterministic raycaster, fixed camera position, and one paired cohort. It is a pilot, not independent confirmation of the new thesis.

Do not delete or silently relabel this evidence. Keep it as **Study 0: wall recall and memory intervention**, clearly marked as prior work that motivates the new question. The new contamination benchmark needs its own protocol, cohorts, model runs, raw data, and claims.

## Research questions and falsifiable hypotheses

### RQ1 — Does a false dream persist after reality returns?

After an open-loop rollout predicts a false but plausible scene fact, do later action-conditioned predictions remain biased toward that dream even when the model receives the same informative real observations as a matched no-dream control?

**H1:** In the source-blind recurrent baseline, longer and more confident wrong dreams increase post-recontact error or delay correction, beyond the effect of the real observation stream alone.

### RQ2 — Does evidence source affect belief revision?

With matched visual content and actions, does the model update differently when content is an actual sensor frame, its own generated frame, an inferred map hypothesis, or a deliberately corrupted/implanted memory?

**H2:** A model with an explicit evidence ledger and source-aware update rule will reduce false-dream carryover and improve calibration after strong contradictory observations, while retaining more valid previously observed facts than a blunt reset or overwrite strategy.

### RQ3 — Can the model choose a useful reality check?

Given only one or a small fixed budget of sensor glimpses, can it choose a viewpoint/action that most efficiently distinguishes between competing world hypotheses and then revise only the unsupported local belief?

**H3:** A learned or uncertainty-guided check policy will outperform random inspection and fixed-route inspection on error corrected per observation, under matched interaction budgets. It must not merely seek easy views or exploit simulator coordinates.

### RQ4 — What should happen when evidence cannot settle the question?

When the true hidden feature remains occluded, can the model preserve uncertainty rather than converting a plausible dream into a confident fact?

**H4:** Source-aware belief outputs will improve proper scoring and selective risk under unresolved ambiguity, without harming accuracy on directly observed facts.

All hypotheses are open. A clear failure to reject is a valid result. Do not tune on final cohorts or redefine outcomes after observing them.

## Operational protocol

Use the existing raycaster first because it provides exact, cheap ground truth and controlled camera actions. Expand to more complex scenes only after the causal assay is valid.

### One episode

1. **Observe:** The agent receives an initial real image and a limited sequence of real observations/actions. These are the only sensory evidence available to the model.
2. **Go blind:** Freeze parameters. The agent receives actions but no observations, simulator coordinates, map, replay writes, or online training signal. It recursively predicts a sequence. The simulator follows the same actions on a separate scoring-only path.
3. **Create a dream event:** Include both naturally occurring model errors and preregistered controlled counterfactual dream traces. The natural-error cohort estimates real failure behavior; the controlled cohort identifies causal effects. Never present simulator-selected ground truth as model input.
4. **Reconnect:** Return sensor access at a prespecified location. Use balanced recontact conditions: a direct view that decisively contradicts the dream, a partially informative view, an ambiguous view, and no new discriminating view. Record the exact same real observation/action stream across paired dream interventions.
5. **Probe:** Ask the model to predict a held-out view/action consequence. Score whether the false dream continues to influence its belief, whether true observed facts persist, and whether uncertainty tracks the evidence.
6. **Reality check:** In a separate budgeted condition, allow one or a few extra observations. The model chooses where/how to look. Score information gained, errors corrected, unnecessary observations, and selective preservation of correct facts.

Keep different output streams separate in code and artifacts:

- `observation`: pixels actually supplied by the renderer to the agent.
- `imagination`: model-generated latent/frame/action rollout, never upgraded to observation merely because it was generated recursively.
- `inference`: a belief or map hypothesis derived from observations and model dynamics.
- `unknown`: a query whose truth is not supported by current evidence.
- `scoring_only`: simulator truth and coordinates available only to evaluator code.

The simulator and model must run behind separate interfaces. Add assertions and call tracing so evaluator targets cannot leak into the encoder, belief updater, action selector, or report-generation path.

## Proposed model: the Reality Ledger

Do not begin with a large model. Add the smallest explicit source-aware state that can test the thesis, then scale only when results justify it.

### A. Evidence ledger

Store observation records separately from inferred scene facts and dreamed rollout state. Each record should have a stable ID, source type, time/step, action history or relative pose estimate, confidence/reliability, and parent evidence IDs. Real observation records are immutable. A generated frame may be retained for planning or analysis, but it must remain marked as generated. Derived beliefs point back to the observations that support them.

### B. Belief state

For the toy task, maintain queryable local facts such as wall/no-wall/unknown and a calibrated probability or score. Keep evidence confidence separate from visual decoder confidence. A visually crisp generated frame is not itself strong evidence.

### C. Update rule

Compare new sensor evidence against current predictions and beliefs. Provide ablations for a simple source-tagged learned gate, a fixed conservative evidence rule, and the standard recurrent update. Keep dreamed state available for generating and evaluating counterfactuals, while preventing it from masquerading as a fresh independent measurement. Support local revision and explicit unresolved conflict.

### D. Provenance and uncertainty output

For each queried fact or region, the instrument should be able to display: current estimate, confidence, `observed / inferred / dreamed / unknown` status, supporting observation IDs, conflicting evidence, and last update event. This report must be generated from the model's actual ledger, not narrated after the outcome is known.

### E. Selective reality check

Rank candidate looks by expected reduction in decision-relevant uncertainty per observation cost. Compare learned selection with random, fixed, entropy-only, and simulator-oracle choices. The oracle is a ceiling only. Report whether a selected view was reachable and whether its observation genuinely resolved the target.

### F. Preservation constraints

The updater must not solve false-dream correction by clearing the whole map. Evaluate the unaffected, previously verified facts. The ambition is **surgical correction**: retract unsupported dream-origin claims, preserve supported observations, and remain uncertain where the sensor cannot decide.

## Primary outcomes

Freeze definitions and thresholds before the final test.

- **Dream Contamination Rate (DCR):** among false dream-origin facts followed by a prespecified decisive real observation, fraction still assigned to the wrong state above a preregistered confidence threshold at the probe horizon. Report the full confidence curve, not only one threshold.
- **Dream Carryover Effect (DCE):** paired change in wrong-world preference or proper score when the dream trace is counterfactually swapped/removed while the post-recontact real observation and action sequence stay fixed. This is the principal causal estimand.
- **Correction latency:** number of post-recontact steps or observations until the model's belief crosses the correct decision threshold.
- **Selective repair score:** corrected false facts minus collateral flips of previously supported facts, normalized by number of real observations consumed.
- **Calibration:** Brier score, log loss and reliability plots for map-fact/view outcomes; risk–coverage curves for abstention. Use calibration data separate from validation and test.
- **Decision value:** accuracy or task reward after the limited reality-check budget, compared at equal real-observation cost.
- **Visual rollout quality:** MSE/MAE/SSIM/PSNR and justified perceptual metrics remain secondary. Plausible pixels alone do not demonstrate a correct belief.
- **Resource costs:** training transitions and wall-clock time, peak VRAM/RAM, parameter count, ledger bytes, update latency, and look-selection latency.

The map pair or generated world is the primary sampling unit. Report training-seed variation separately. Bootstrap at the world/pair level; do not count frames, view angles, recipients, or repeated queries as independent samples.

## Required conditions and baselines

### Dream/recontact conditions

- No-dream control: same real observations and actions, without the intervening imagined rollout.
- Correct dream: model rollout is consistent with hidden truth.
- Natural false dream: first eligible error selected by a preregistered rule, not hand-picked showcase clips.
- Counterfactual false dream: controlled alternate rollout used only to estimate causal effect; clearly separate from natural error rate.
- Strong, weak, ambiguous, and absent recontact evidence.
- Short/long dream horizons; multiple dream confidence/error severities; same-world and donor-world dream swaps.
- Recontact from same view and a new view; when possible, direct and indirect evidence about the same hidden fact.

### Model/control comparisons

- Frozen original/recurrent afterimage model with its standard state update.
- Source-tag inputs only, without an explicit ledger or update gate.
- Reality Ledger with source-aware belief update.
- Ledger with no dream persistence; ledger with full reset; ledger with naive overwriting.
- Randomized source tags and time-shuffled evidence as negative controls.
- Dream-only, observation-only, and crossed dream/observation state interventions; same-world placebo.
- Last-frame persistence, feedforward predictor, exact-frame retrieval, nearest-frame retrieval, known-pose/full-RGB cache, and labeled simulator oracle.
- For active inspection: random look, fixed route, uncertainty-only, information-gain baseline if implementable, and simulator-oracle best view.

Match data, initialization seeds, training transitions, parameter counts where practical, update counts, and compute. Report unmatched budgets explicitly. Existing transplantation work is a control and an inherited capability, not the novelty claim.

## Novelty position and related work

The area is crowded. In particular, *Interactive Neural Computers* performs donor-memory transplantation; MIND, MemoBench, MBench, WorldMemBench, and R2M-Bench cover different forms of memory consistency and revisits; MMBench2 studies world-model hallucination detection and mitigation; MEND studies latent hallucination detection/localization/correction; and *Revisit with Evidence* distinguishes immutable observations, estimates, and generated hypotheses in an agentic video-generation pipeline. Related work also studies active perception, epistemic uncertainty, source monitoring, and self-generated rollouts.

Therefore, do **not** claim “first world model with memory,” “first memory transplant,” “first hallucination benchmark,” or “first provenance-aware generator.” The candidate research gap is narrower: **causally measure whether content generated during an explicitly sensor-disconnected rollout persists as a false belief after matched sensory evidence returns, and test whether a cost-bounded reality check can correct only the unsupported parts.** The literature review must verify whether the exact temporal intervention, paired evidence stream, and repair estimand are already present. If they are, refine the question or present afterimage as a replication/diagnostic study.

Before preregistration, create `docs/related_work_matrix.md` with columns for: model/task, real vs generated histories, explicit source/provenance, controlled dream corruption, recontact observations, causal intervention, uncertainty/calibration, active verification budget, selective correction, simulator access, and released artifacts. Read the closest papers in full and record differences with page/section references. The novelty claim must be approved by evidence, not by title.

## Roadmap and gates

### Stage 0 — Reproduce and protect the current project

- Follow README and CLAUDE in a fresh environment; reproduce CPU smoke and existing reference data.
- Preserve the current wall-memory study as Study 0. Hash its cohort and checkpoints; do not rewrite old outputs.
- Add a new research log section and clean run namespace such as `artifacts/dream-contamination-v1/`.
- Deliverable: clean-clone report, exact environment manifest, known blockers, baseline reproduction comparison.

**Gate:** another operator can reproduce the baseline and identify the old study as pilot evidence without relying on undocumented local state.

### Stage 1 — Related-work and protocol freeze

- Build the related-work matrix, including the recent papers cited below and papers discovered through their references/citations.
- Implement a minimal factored raycaster episode generator with paired worlds, same-anchor checks, controllable true/false dream trajectories, observation-budget actions, and deterministic score-only traces.
- Specify causal estimand, condition eligibility, natural-error selection, thresholds, exclusion flow, analysis unit, calibration split, and seeds before final evaluation.
- Run only on development worlds while protocol bugs are repaired.
- Deliverables: paper-style protocol in `docs/dream_contamination_protocol.md`, generator/scorer, manifest schema, test cases, preregistration draft.

**Gate:** verify exact paired real inputs, no oracle leak, deterministic replay, and that the assay detects deliberately persistent false content while not flagging ordinary uncertainty.

### Stage 2 — Baseline contamination assay

- Run standard afterimage and a no-dream control on matched real observation/action streams.
- Estimate natural false-dream frequency by horizon and scenario before selecting any correction method.
- Run counterfactual dream-swap/removal conditions to estimate DCE, with same-world placebo and identical recontact observations.
- Include decisive, partial, ambiguous, and absent evidence; report the appropriate outcome for each rather than grouping them.
- Deliverables: raw per-episode records, manifests, baseline DCR/DCE, calibration, failure gallery, runtime/VRAM estimates.

**Gate:** the effect is reproducible across at least five independent training seeds and two independent held-out world cohorts, or the paper explicitly reports why it is not. Scale final sample size using a documented power/precision simulation on development data; do not tune sample size after final outcomes.

### Stage 3 — Implement Reality Ledger

- Add typed observation/imagination/inference/unknown records, stable provenance IDs, uncertainty, and provenance-linked beliefs.
- Add the smallest source-aware update rule and selective correction. Keep the original baseline callable and checkpoint-compatible.
- Add unit/integration tests for immutable observations, no promotion of dreams to evidence, correct provenance linkage, local correction, uncertainty preservation, and model freeze in Dream.
- Compare standard recurrence, source tags only, explicit ledger, reset, overwrite, and oracle ledger at matched budgets.
- Deliverables: architecture note, API contract, ablation configs, tests, logs and checkpoint manifests.

**Gate:** improvement must reduce post-recontact false belief without merely clearing memory, reducing confidence globally, or exploiting privileged simulator labels.

### Stage 4 — One-glance reality check

- Give the agent a fixed budget of one observation, then a small-budget extension (for example, three).
- Implement reachable candidate views and compare random, fixed, uncertainty/information, learned and oracle selection.
- Score corrected errors per observation, the cost of checks, collateral fact loss, and final task performance.
- Test whether the chosen look remains useful with noisy odometry, changed turn sizes, missing/dropped frames, and ambiguous scenes.
- Deliverables: active-check evaluator, selection-policy comparison, intervention viewer showing the selected view and resulting revision.

**Gate:** policy gains persist under equal observation/action budgets and no simulator coordinates enter the policy. If not, report the negative result and keep active verification as future work.

### Stage 5 — Scale and adversarial stress

Scale the *question*, not just the parameter count:

1. More generated maze layouts, resolutions, textures/palettes, view geometry, and hidden wall/object facts.
2. Translation, revisits from new headings, route detours, partial/no overlap, noisy odometry, and variable action controls.
3. Local dynamic edits while unobserved, stale memories, conflicting observations, source-tag corruption, missing provenance links, and donor-memory poisoning.
4. Multiple simultaneous dreamed facts, different confidence levels, and interactions where one wrong belief changes which verification action is useful.
5. If local hardware and implementation warrant it, a second environment family or recorded visual domain. Preserve ground-truth/action access for evaluation, but keep that access out of the model.

For each scale-up, prove that the same causal protocol remains meaningful. Do not jump to a large video foundation model merely for spectacle. Report whether results transfer across architecture, simulator family, and observation style.

### Stage 6 — Paper, demo, and artifact release

- Lock final cohorts, configs, models, scorer and analysis code. Execute all preregistered seeds/conditions; retain failed runs and exclusions.
- Have an independent clean analysis reproduce every table/figure from pair-level raw data.
- Write the paper from actual results, including negative findings and limits; keep claim strength within measured scope.
- Regenerate site, plots, evidence viewer, and 60–90 second video exclusively from frozen outputs.
- Rehearse the full handoff on a clean Windows machine and a CPU-only path. Tag code/data/protocol releases with hashes. Keep repository visibility private unless the owner requests public release.

## Run integrity, statistics, and hardware discipline

- Separate train, development, calibration, validation, and locked final worlds by map fingerprint. Freeze final manifests before selecting checkpoints or thresholds.
- Use at least five independent training seeds and two independently generated held-out cohorts for confirmatory results. Report training-seed variation and world-level intervals separately.
- Use matched pairs/worlds as the statistical unit. Use paired/bootstrap intervals at that level; repeated frames and queries are not independent.
- Report all candidate generation, exclusions, natural-error selection, tie handling, ambiguous cases, missing data, and deviations.
- Save source revision, exact command, config, seed, dataset/cohort hash, checkpoint hash, environment/dependency versions, GPU/VRAM, precision, timings, peak memory, action and observation trace, and score-only manifest per run.
- Keep raw float outputs. Round only for display. Make scoring scripts verify hashes, split disjointness, input trace equality and absence of missing/corrupt records.
- Estimate full-run duration on the RTX 3050 and CPU before a long schedule. Use staged pilot runs and conservative presets. Never silently switch device, precision, data budget, or stopping rule.

## Demo concept: “One Reality Check”

Build the viewer around one clear, real trial, not a dashboard of arbitrary metrics:

1. The model sees a real view. The evidence ledger stamps it `OBSERVED`.
2. The sensor disconnects; a counter increments while the model dreams. Show both ground truth and predicted scene, with the simulator clearly marked as evaluator-only.
3. The dream invents a wall. The frame is stamped `IMAGINED`, never `OBSERVED`.
4. The model reconnects to a real view that contradicts the dream. Show confidence before and after, evidence IDs, and whether the false belief persists.
5. In the one-glance condition, let it choose where to look. Show the chosen action, the actual new observation, and any local belief repair.
6. End with the measured DCR/DCE and uncertainty, sample count at the correct unit, baseline comparison, and one failure case.

The film should be compelling because the false belief is visible and the correction is measured. Never use fabricated outputs or select a final-test success after seeing outcomes.

## Paper blueprint

**Working title:** *Afterimage: Can a World Model Tell What It Saw from What It Dreamed?*

**Possible subtitle:** *Measuring and correcting dream contamination after sensory recontact.*

1. **Abstract:** exact task, model classes, frozen test size, main paired effect and interval, limits.
2. **Introduction:** good-looking imagination is not evidence that a model tracks evidence; ask whether self-generated errors survive sensor return.
3. **Related work:** recurrent/RSSM memory, explicit memory and swaps, long-term world/video memory benchmarks, hallucination detection/correction, source/provenance-aware generation, active perception and belief revision.
4. **Task and estimands:** formal episode phases, source types, paired counterfactual construction, DCR/DCE and reality-check utility.
5. **Models:** original baseline, source-tag baseline, Reality Ledger, active-check policy; exact architecture and update equations.
6. **Benchmark:** simulator facts, map generation, paired anchors, error cohorts, splits, sources, controls, observation budgets, leakage barriers.
7. **Results:** natural dream error, causal dream carryover, response to evidence strength, uncertainty calibration, selective correction, one-glance value, seed/world variation.
8. **Ablations and stress tests:** no provenance, no gate, reset/overwrite, dream swap, source corruption, noise, edits, capacity and compute.
9. **Failure analysis:** stubborn false dreams, overcorrection, forgetting verified facts, false confidence under ambiguity, poor verification choices.
10. **Discussion/limitations:** raycaster simplification, evaluator truth, task-specific provenance, sample scope, no human-like memory claim, external validity.
11. **Artifact statement and reproducibility:** exact commands, hashes, manifests, figure generation, hardware and license/attribution.

The central claim is earned only if the preregistered results support it. If the effect is absent, the paper becomes a rigorous negative study of whether prediction errors persist after recontact. If the Reality Ledger helps, report trade-offs; do not present the architecture as universally superior.

## Current execution queue for Gemini and Claude

1. **Completed (development):** Five replacement GRU weights, donor-swap replication, paired blind ranking, donor-reuse dependence, ledger-vs-prior, one-glance benchmark (`1850000`), matched-history (`1800000`, failed pilot `1700000` preserved), baseline dark re-emergence (`1900000`), dose–response (`1910000`), and SNR overwrite (`1920000`).
2. **Completed (development):** 20-model cross-architecture study (`gru-baseline`, `blind-gru`, `transformer-blind`, `transformer-tagged`), natural-error latency (`1950000`), 100% unedited donor-swap dark re-emergence (`1970000`), direct attention-mass mechanism (`attention-mass.json`), inference-time KV provenance benchmark (`1960000`), and completed `docs/related_work_matrix.md` (`docs/evidence/arch-compare-20261208/`).
3. **Next — Owner review & preregistration freeze:** Review [preregistration draft](../preregistration_draft.md) (confirm whether locked cohorts A and B will evaluate the baseline GRU donor-swap/matched-history protocol, the Causal Transformer latent-afterimage + `provenance_mask` protocol, or both). Generate the separate freeze manifest from the approved commit, record its SHA-256 externally, and run the locked protocol once on untouched final cohorts A (`2000000+`) and B (`3000000+`). Publish all intervals regardless of direction.
4. **After locked evaluation:** Export the final recorded trial using the prespecified deterministic replay rule, regenerate figures and paper solely from locked raw rows, and optionally test re-darkening training (`observe → blind → recontact → blind_again`) for soft provenance tags. Keep Study 0 labeled as prior pilot work.

See [GEMINI.md](GEMINI.md) for branch, commands, artifacts and recovery paths.

## Selected primary literature

- [Interactive Neural Computers](https://arxiv.org/abs/2611.32811) — explicit memory and donor-memory transplant.
- [Revisit with Evidence: Agentic Video Generation with Spatial Memory](https://arxiv.org/abs/2611.37026) — distinguishes observations, estimates, and generated hypotheses in a verification loop.
- [Hallucination in World Models is Predictable and Preventable](https://arxiv.org/abs/2606.27326) — MMBench2, coverage-linked hallucination prediction and mitigation.
- [MEND: Label-Free Detection, Localisation, and Correction of Latent Hallucination in World Models](https://arxiv.org/abs/2609.39182).
- [MIND: Benchmarking Memory Consistency and Action Control in World Models](https://arxiv.org/abs/2602.08025).
- [MemoBench: Benchmarking World Modeling in Dynamically Changing Environments](https://arxiv.org/abs/2606.27537).
- [MBench: A Comprehensive Benchmark on Memory Capability for Video World Models](https://arxiv.org/abs/2606.00793).
- [WorldMemBench: A Comprehensive Benchmark for Memory of Video World Models](https://arxiv.org/abs/2610.19063).
- [R2M-Bench: Evaluating Revisit Memory via Relative Consistency in Interactive Video World Models](https://arxiv.org/abs/2608.27328).
- [WorldMem](https://arxiv.org/abs/2504.12369) and [Video World Models with Long-term Spatial Memory](https://arxiv.org/abs/2506.05284).
- [Inducing Causal Structure for Interpretable Neural Networks](https://proceedings.mlr.press/v162/geiger22a.html) and [Causal Triplet](https://proceedings.mlr.press/v213/liu23a.html) for intervention methodology.

This bibliography is a living starting point, not a completed novelty search. Update it before preregistration and again before paper submission.
