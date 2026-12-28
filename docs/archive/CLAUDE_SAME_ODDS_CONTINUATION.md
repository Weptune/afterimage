> **Historical document.** For the current project, see the [README](../../README.md) and [contributor guide](../../CONTRIBUTING.md).

# Afterimage | Can a model learn the relationship that makes a later clue useful?

Claude, continue the research from your completed same-odds experiments. Take ownership of implementation, training, analysis, reproducibility and the manuscript. We are making **one ambitious, readable paper**. I want a reader to solve the opening puzzle, understand why several plausible models fail, and see a fair test of a better way to remember. Start executing in this session. Work through the milestones as far as available compute and evidence allow. Use long training runs to develop the independent scorer, inspect episodes, work on figures and challenge the interpretation.

The central question is whether a model can **learn a relationship that remains useful when a familiar event occurs in an unfamiliar combination**. The most exciting outcome would be a visual world model that generalizes under ordinary observations and a practical training signal. A repeatable failure with a precise explanation is also valuable. Try equally hard to falsify each proposed explanation.

## 1. Recover the current state and avoid repeating finished work

At handoff the owner's local branch is `claude/same-odds`, tip `da325ecec6e62ebaedd979597de5039a3b88450c`. It contains `9ef0a73` (implementation), `a24bef4` (first evidence) and `da325ec` (fixed identities and curricula). The last checked GitHub main was `cfe497473b14594415bcf93f396c5d938cf9d672`. Check the current tree and ancestry. Preserve newer work. If the three commits are absent, look for the existing branch and any supplied Git bundle before reimplementing them. Use the bundled import instructions only where needed.

Read `docs/evidence/same-odds-development/README.md`, `PREDICTIONS.md`, `tables.md`, the archived rows, and the recent research log. Read `CLAUDE_AFTERIMAGE_RESEARCH_PROMPT.md` for the broader vision, `artifacts/latch-v1/INDEPENDENT_REVIEW.md` for the frozen checkpoint audit and `CLAUDE.md` for the earlier paper. This assignment updates their priorities. Inspect `paper/main.tex` and the compiled manuscript. Use the actual code, archived rows and original protocols to resolve discrepancies.

Inventory your real workspace. Find the original supervised checkpoints, curriculum runs, per-episode carousel predictions, training logs, data digests and code revisions. The owner's committed evidence includes carousel aggregate results, while individual learned carousel predictions were missing from that folder at handoff. Recover them from the training workspace where possible. Hash and archive them. If a run is missing, label a replacement honestly. Keep re-evaluation of an original checkpoint distinguishable from retraining. A bundle of source commits can only carry tracked material.

Run the latch and carousel tests and reproduce cheap checks first. Keep the original results addressable by commit. Generate fresh reports in new output directories. Inspect `scripts/report_same_odds.py` before using it. Its current file discovery can skip unavailable runs. Add an explicit completeness check for any release table.

## 2. Correct the scientific record before expanding training

Make a short correction note linked from the evidence README. Update the report generator wherever it supplies incorrect text. Preserve the record of earlier predictions and failed runs. The following findings came from an independent audit. Verify each against the code and rows.

**Supervision.** In `scripts/latch_supervised.py` the default classifier predicts safe bay, lamp and fault side. The replicated 3-seed improvement from 50% to 100% added **both** recorder color and current left-door color. Adding just one of those had one seed per ablation. Removing fault supervision still left the lamp head. The genuinely route-only curriculum runs used a different batch construction and budget. In `scripts/carousel_supervised.py` the baseline predicts both repair bay and jammed identity. Its component-supervised variant adds order, flash bay, photo bay and photographed identity. Write an explicit target matrix for every model. Distinguish labels used for training, inputs supplied at inference, and quantities measured afterward. Check old checkpoint head names when metadata is incomplete. Flag uncertain entries.

**Scoring.** In `latch_decision_audit.csv`, every float margin on both sides is negative. Under the implemented sign convention, both imagined outcomes are closer to an open door. The scorer prefers left on all 768 episodes. The original statement that the right door looks blocked is incorrect. The true-frame positive control passes. The mirrored and candidate-swapped variants transform predictions and references together or undo a sign change. Treat these as consistency controls. Test true scene reflection by rendering mirrored inputs and transforming the corresponding actions before inference. Compare the distributions of signed margins, tie behavior, calibration and actual route choices. Inspect whether the planned world-model decision head reads a state after the action it is meant to choose. Remove action leakage or condition explicitly on each hypothetical action and score both.

**Replication.** Reconcile the actual numeric probe outputs. The earlier report's “third decimal” summary conflicts with one aligned score changing from 64.5% to 66.7%. Save the largest absolute discrepancy, tolerance, hardware and library versions. Check initialization order when recreating the review's random network. In the original probe script a trained-model instance consumed RNG draws before constructing the random comparator. Reusing the seed alone may instantiate different weights. Compare state hashes and save random checkpoints or deterministic generation recipes.

**Interpretation.** The evidence shows that certain readers recover facts and particular models struggle to use them. Attributing all failures to one optimization mechanism is premature. The color equality relation interacts with a binary fault. A theorem about independent Boolean or Gaussian inputs does not automatically describe this RGB sequence distribution. Derive conditional target probabilities for the actual factor distribution. Include the two door colors, their sampling without replacement, timing, and the deliberately biased curriculum. Check whether a pair of cues becomes informative conditional on the layout. Treat leap complexity as a source of experimental predictions. Preserve its misses. The run-start timestamps reconstructed from logs do not establish when text was written. Label historical predictions by what can be independently verified. For all new predictions, commit a dated file with hypotheses and success, failure and ambiguous outcomes before launch. Record its commit hash in each run manifest.

## 3. Fix the split allocator and paired evaluation first

**Prevent collisions.** The curriculum currently uses `7_000_000 + 100_000 * (seed - 1729) + step`. At seed 1730 it enters the development namespace, at 1731 the tuning namespace and at 1738 the reserved namespace. The reported seed-1729 runs are unaffected by this particular issue. Audit actual generated IDs across tasks. The carousel training range also depends on steps times batch size. Check its upper bound against the reader-fit range before longer runs. Keep model initialization, data stream, layout split, augmentation and evaluation randomness separate. Use a common training stream across methods in the principal comparison. Vary data randomness deliberately in a separate robustness check. Preserve a legacy reproducer for old runs. Test boundaries, resuming, parallel jobs, oversized budgets and an attempted reserved-range collision. Validate without generating reserved episodes.

**Fix the paired test.** The symbolic reference's pixel checks and the learned classifier's paired metric currently operate on different constructions. In the learned evaluation, `dev_episodes` samples the final arrangement separately. Replaying the deterministic generator yielded only 93 of 432 decisive opposite-order pairs with identical final arrangements. In 140/432 the correct repair bay was even the same. The historical 288/432 figure measures both jammed identities correct on the original pairing. It does not establish that two matched repair actions were correct.

Factor the pixel-audited logic in `scripts/carousel_reference.py` into a shared generator consumed directly by every learned and reference scorer. Give each branch a stable ID. Verify pre-decision frames and actions bytewise, with visibility flags, timestamps, order and final arrangement in the audit. Save hashes and visual difference masks. Require:

- Same history, different photographs. Use a single cloned state at the boundary where possible. Compare every branch with a clean replay. Keep the final arrangement fixed. Include all three possible photograph identities in a balanced way.
- Opposite cyclic histories, identical late evidence. Hold the starting anchor fixed where possible. Use separate earlier states. From shutter closure through the choice, the camera input must be identical. Match the flash bay, exact photograph, final arrangement and timing. The correct object and repair bay must both change on decisive cases.
- Equivalent histories. A change to an irrelevant appearance or nuisance should preserve the answer. Include easy cases where the photograph directly identifies the jammed object.

Generate the identity question on a read-only branch immediately after the photograph, before the final shuffle is revealed. Score the repair decision separately after the final reveal. A diagnostic query must never feed its true answer back to the acting system. Save raw probabilities for both questions. Report each endpoint and their agreement. Indicate whether a repair actually advances the simulator or follows deterministically from a chosen bay.

## 4. Make the 100% versus 0% result earn its interpretation

The current fixed-color model scored 720/720 on familiar decisive examples, 432/432 on easy ones and 0/144 on held-out ones. The latter are two structural triples, both with displacement +1 modulo three, repeated across identities and appearances. The opposite-order explanation was checked on only 48 of the 144. Recover the original rows or rerun all 144 and classify all errors. Preserve the original holdout exactly as a historical comparison.

Run a stronger **three-fold structural generalization experiment**. This construction has already been checked combinatorially. Confirm it independently in code.

Let s be either cyclic orientation, f the flash bay, j the photographed bay and k the photographed object. Use zero-based indices. For each fold choose one unordered pair of distinct bays from {0,1}, {0,2}, {1,2}. Hold out every example whose unordered set {f,j} equals that fold's pair. Hold out both directions, both orientations and all three photographed objects together. Train a fresh model for each fold. Keep all simple f = j examples available to training unless running a separately declared ablation.

Each fold contains 12 held-out elementary cases out of 54, leaving 42 training cases. Every held-out orientation, displacement and photographed identity occurs elsewhere in training. Every decisive case is tested exactly once across the three folds. Both members of a decisive opposite-history pair are held out together. For one final arrangement per pair on 24 layouts, expect 288 held-out episodes or 144 pairs per fold. Enumerating additional permutations creates repeated measures. Unit-test these counts, leakage and class balance. Check any symmetry augmentation against fold membership after transformation.

Compare at least the following explanations using actual predictions:

1. The exact cyclic rule, `(k + s * (f - j)) % 3`.
2. The opposite-order rule.
3. Copying the photographed door.
4. A simple rule that ignores order and a training-frequency predictor conditioned on the available factors.
5. A nearest-seen-combination heuristic with predeclared distance and tie breaking.

In the original split, the same ordered pair of bays can appear only with the opposite orientation in training. That can encourage a particular wrong answer. On the new folds, the entire unordered bay pair disappears from training. If the failure vanishes or changes form, that finding changes the claim. Report it. Test fixed identities first to separate rule application from visual matching. Then repeat the decisive comparison with identities randomized per layout and visually grounded by reference images.

## 5. Turn the color shortcut into a controlled discovery

The original two mixed curricula each reached 656/768, or 85.4%. Both made identical choices. A simple description reproduced **all 768 choices of both models**: choose the bay opposite the fault and account for swapping only when one sign is blue-dominant. All 384 no-swap choices were correct. On swaps, all 34 layouts with blue were correct and all 14 red-green layouts failed. Complete four-case performance was 136/192.

Try to break that explanation. Freeze the original two models if available. Without retraining, make paired recolorings that consistently exchange the dominant sign channels on the recorder and matching signs. Hold glyphs, lighting, geometry, background, timing, fault, placement, lamp and safe answer fixed. Change only sign and recorder paint. Never permute the red fault signal or unrelated lamp. Verify the intervention by pixel masks. Include at least one transformation that preserves blue membership and one that removes or introduces blue. Keep contrast and brightness plausible within training support. Add brightness-matched and nuisance controls.

Before evaluation write the exact predicted behavior of a blue-membership rule, a genuine identity matcher and a no-swap predictor on each pair type. Report prediction agreement, confidence changes and correctness under recoloring. Plot all six consistent channel permutations for one episode beside aggregate counts. Repeat across initializations. Check whether other models choose another privileged color. A shortcut that varies by seed is scientifically interesting.

Then train a fair route-only comparison with identical data, supervision, steps and batch construction. Compare the original curriculum, balanced presentation of color pairs and paired recoloring with a consistency loss. Test on new glyphs, unfamiliar appearances and a condition where dominant color alone cannot distinguish objects. Use only transformations the actor could plausibly learn or clearly label simulator-assisted augmentations. A consistency loss receives a known pairing and invariance assumption. Give the ordinary comparator access to the same paired data. If a cheap RGB rule still solves the task, report it next to the learned methods.

## 6. Build a solution whose advantage can be measured

My preferred scientific bet is to learn **what observations refer to** while keeping a compact representation of which object arrangements remain possible. Compare it with a simpler system that remembers the ordered observations and retrieves them when the next question arrives. Demonstrate what the additional structure buys.

Start with three separable tests:

- **Reasoning with true visual events.** Give competing models the same correct observed events with hidden world state excluded. Establish whether the difficulty survives perfect perception. Test the generic learner, a small relational model and the exact solver.
- **Perception with a common solver.** Give each learned reader the same underlying reasoning routine. Measure component accuracy on held-out cases, then feed predicted components into the exact rule. This is especially important for the old model. If every component is right, calculate what accuracy is available by composing those actual predictions, episode by episode. Save the gap to its native head. A programmed solver demonstrates recoverability under that prior.
- **End-to-end behavior.** Train matched RGB systems and score native identity prediction and repair decisions on the same unseen combinations. Keep a genuine action-conditioned future-image predictor in the final comparison. The successful 378k-parameter sequence classifiers have a different scientific role from the original generative world model.

For the structured baseline, maintain a distribution over compatible object-to-bay mappings. Start with exact enumeration for three objects. At each observation compute a likelihood from RGB features, combine it with the prior over mappings, normalize safely, and derive a prediction for the damaged object and later destination. Use visibility flags and actions consistently. Report whether each update, prior, mapping and visual extraction step was learned, supplied or hard-coded. Compare hard early commitment, marginal-only storage, unrestricted history attention, an explicit order-memory algorithm and a learned relational alternative. Give every principal comparison the same supervision and matched tuning effort. A hard-coded cyclic formula is a reference solution.

For the ambitious learned route, try reference-image matching with shared weights across objects and a learned transition that applies the same operation at each relative position. Train on RGB and final decisions or observed outcomes. Explore self-supervised agreement between repeated views, temporal masking, and equivariance to relabeling. Pick one hypothesis at a time. Include the unstructured architecture with the same additional losses and the structured model without each loss. Avoid giving the method ground-truth assignments through crops, pairing, identity labels, event timestamps or augmentations without disclosure.

**Success means transfer.** If a generic model matches the structured approach, measure sample efficiency, retained state size, robustness to missing clues, compute and latency. If the only successful system needs privileged labels, quantify the minimum needed. If both models fail, localize the bottleneck with the true-event and common-solver tests. Preserve an ordinary full-history model with enough capacity to win.

## 7. Make causal claims that survive scrutiny

The successful latch classifiers flip correctly under fault-only and recorder-only input changes and restore the original answer under both. Verify all effects jointly on the same base examples. In an exhaustive set of correctly classified cases, many of these input results follow directly from accuracy. Present them as behavioral consistency checks. Internal interventions should answer a harder question.

Study stored event tokens, later positions, the decision position and the complete layer output separately. Compare real alternate inputs, edited states with downstream recomputation, isolated cached edits and full donor replacement. Add identity patches, norm-matched unrelated patches, same-answer donors with different visual content and carefully matched shams. Record donor and recipient IDs, prediction probabilities, affected positions, activation change and agreement with natural counterfactuals. Verify the edited state has a computational path to the chosen output. A final-layer change to positions the classifier never reads is a structural negative control.

The current broad sham changes answers in up to roughly 30% of examples. Inspect whether the sham replaces entire later regions carrying changed layout content. Compare matched shams at each intervention size. Report off-distribution behavior and avoid reading flip percentages as additive shares of stored information. Establish replication across seeds. For the carousel, patch early order while holding all later observations fixed. The strongest result would be a selective change to the late conclusion on decisive cases, with preserved easy cases and unrelated facts.

## 8. Choose one extension that forces a better explanation

Prioritize the corrected three-fold experiment and a convincing learned comparison. Then choose one extension based on the clearest remaining objection.

**If the three-door task reduces to remembering one bit**, build a four-door carousel with freely permuted signs, random starts, overlapping local views and one visible swap of neighboring doors before hidden rotation. Vary relative distances and final permutations independently. Train on elementary operations and test unseen compositions. Compare the strongest generic model and the cheapest exact algorithm. Verify that a reader can solve each episode from the visible information alone. Treat transfer to a new number of objects and transfer within a known size as separate claims.

**If the advantage depends on maintaining uncertainty**, build two histories with equal current confidence but different optimal inspection actions. Give the agent two noisy records it can pay to inspect. Construct the generative distribution and enumerate expected utility for every choice before training. Require a strictly positive optimal-action gap in each paired example. Include always-inspect, never-inspect, fixed-confidence, random and exact-planner controls. Compare utility, inspection cost, regret, probability calibration and chosen record. A particularly valuable replay would show two identical-looking decisions where different remembered relationships make different questions worth asking.

Choose the extension that contributes most to the central claim. Move secondary variations to the supplement. Use remaining compute for replication before adding another environment.

## 9. Evidence, replication and execution

Start with fast deterministic audits and new paired evaluations of existing checkpoints. Time a short pilot on actual hardware. Use one seed across all folds to debug the design. Aim for at least five independently trained seeds for the central comparison across all three folds when feasible. Separate exploratory choices from the later locked evaluation. If resources bind, cut the number of model variants first. Keep failed fits and their reasons. Log optimizer, updates, unique histories, examples, transitions, parameters, tuning budget, data stream and wall time. Save resumable checkpoints with optimizer state, random states and exact next batch.

My preferred primary measure is **both repair actions correct on an exactly matched opposite-history pair from a held-out combination**. Also report prereveal identity accuracy, both identities correct, per-episode accuracy, incorrect flips, complete counterfactual groups, calibration where applicable, familiar-case performance and unrelated-fact retention. Derive each chance reference using the actual conditional information available. Pair by stable IDs. Keep variants from a base layout together during resampling. Report results by seed and fold, distinguish training variation from test-scene uncertainty, and state that three folds reuse the same task structure. Never present hundreds of recolorings as hundreds of independent structural generalizations.

Before opening a new confirmatory evaluation, write a narrow preregistration, choose the effect worth detecting, justify the sample size using development variability, freeze code, weights, cohorts, metric, exclusions and decision thresholds, and rehearse from raw rows on development data. Protect the existing reserved range beginning at 7,900,000 and historical A–D records. Keep the owner's existing approval boundary for reserved evaluation. Continue all independent development work and writing while it is pending.

Build a lightweight public scorer that recomputes claims from raw predictions without weights. Reject missing or duplicate IDs, altered labels, incomplete pairs, mixed checkpoints, unexpected folds, invalid probabilities and stale manifests. Save unrounded predictions. Test shuffle invariance, tamper cases and one-command reconstruction in a clean directory. Record what is actually present in the public artifact and which models require separate retrieval.

## 10. Write one paper that a human wants to finish

Read the current PDF before editing. Use a short working title such as **Afterimage — When the same clue means different things**. Choose the final title after replication. Write for a reader who has never encountered this codebase. Begin with two pictures of a carousel and a question the reader can answer. Give the mathematical explanation after the intuition.

Plan the argument around three questions. Can a predictor preserve one fact while revising another? Can it assign a later observation to the correct moving object? Can it apply that relationship in an unfamiliar combination? Use the original locked C/D result as a credible starting point, preserve the inconclusive A/B decision and give the strongest simple baselines prominent placement. Distinguish the frozen image predictor, supervised classifier, fitted probe, symbolic solver and proposed learned model by name everywhere. Keep exploratory and confirmatory results identifiable.

Build the following from actual trace IDs and generated tables:

1. Two aligned histories, equal marginal odds, a pixel-identical late photograph and reveal, and two different correct repair actions. Invite the reader to choose before showing the answer.
2. A compact comparison showing information available to a reader, output of the native system, and the effect of additional supervision. Include the random-backbone control.
3. A paired recoloring replay. Keep the fault, clue meaning, identity, geometry and answer fixed. Let the reader see whether paint alone changes a decision.
4. A generalization matrix with orientation, flash bay and photographed bay. Mark held-out cells clearly. Show all folds and individual seed points, plus the strongest ordinary model.
5. One mechanism or active-inspection figure if it changes the conclusion. Show at least one informative failure. Prefer fewer legible panels to a dense gallery.

Separate sensor input from annotations, predictions and observed outcomes. Use deterministic episode selection. Build an accessible short silent replay, source bundle and PDF. Inspect every compiled page at normal reading size, check the references against primary sources and trace every headline number back to rows. Search for the closest prior work in relational generalization, visual binding, smoothing, parity learning, activation patching and selective memory. State what earlier work already explains. Keep one main paper and one coherent supplement. Remove duplicated chronology and unsupported causal language as you integrate the results.

## 11. What to deliver and when

**First substantive update:** show the supervision correction, protected seed allocation tests, the 432-pair audit, the three-fold truth-table verification, and a real matched replay. Give me actual rescored results if weights are available. Record the exact missing artifacts otherwise and continue with a reproducible replacement pilot. Report the latest commit and which jobs are genuinely running.

**Second update:** show the recoloring controls and the first cross-fold comparison. Include the strongest observation against your preferred explanation. Tell me what the next run could resolve.

**Research milestone:** give me the strongest matched, replicated baseline and proposed model comparison, the raw rows, the independent scorer, a readable figure and the remaining uncertainty. Keep a brief handoff with actual paths, commands, checkpoints and next steps so another session can resume.

**Final deliverables:** one polished manuscript and supplement, a buildable source archive, figures and replays with trace IDs, reproducible code, tests, manifests, CPU reconstruction and a claim-to-evidence table. Keep public release and submission for my explicit instruction.

Begin now. Be persistent, keep the experiments honest, and spend your effort on the comparison most likely to change our conclusion. I want to know whether the model can carry a relationship through uncertainty and use it correctly the first time it encounters a new combination.
