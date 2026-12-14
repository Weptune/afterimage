# Same odds, different answer: development evidence, 14 December 2026

Development only. Nothing here touches the reserved latch range (7,900,000+) or historical A/B/C/D data. The assignment is `CLAUDE_AFTERIMAGE_RESEARCH_PROMPT.md`, which builds on `artifacts/latch-v1/INDEPENDENT_REVIEW.md`. All numbers below are generated from the files in this folder by `python -m scripts.report_same_odds --out docs/evidence/same-odds-development`, which also writes `tables.md`.

## In one paragraph

The latch world model stores the facts it needs. Readers recover the fault side, the recorder colour and the current left colour from its history. Yet nothing trained on the safe-bay label alone learns to combine them. This is true of readers on the frozen model (3,000 and 30,000 updates) and of a supervised RGB sequence Transformer trained end to end (three seeds). None of them fits even the training data. The label is a three-way XOR of facts seen at different times, so it is uncorrelated with every single fact and every pair, and gives gradient descent no first-order signal about which moments matter. The same Transformer reaches 100% in three of three seeds when one extra head also predicts the recorder colour, or the current left colour. Input interventions on those models behave exactly as the logic requires. The information is not in one place: it is copied forward into later stored states and into the decision position's own first-layer state, in different proportions for different seeds. The three-door carousel ("same odds, same photograph, different answer") is built and verified: an exact enumerator, every partial-evidence ceiling, 192 + 192 rendered pairs, and a recorded paired replay. It reproduces the latch pattern on a second task. With door identities made visually fixed, a label-only learner stays at chance, while one with component heads learns every seen combination. That learner then fails all 144 episodes of the held-out combinations, answering as if the order were reversed: it learned a table, not the cyclic rule. Curricula that use only the decision label did not produce a general comparison. A mixture of easy and full episodes reached 85% with a colour-keyed shortcut.

## 1. Reproduction of the independent findings

| Check | Result |
|---|---|
| Checkpoint `runs/latch/s1729-tagged-c24/step-006000.pt` SHA-256 | `9ad407cc…1532`, matches `artifacts/latch-v1` |
| `independent_audit.py` | Exact match: left advantage min 0.625; fixed-early 245 margins changed (max 0.0236); fixed-late 183; rescue aggregates selective 74.6 / 64.9 / 49.9 / 77.1, spatial 74.2 / 62.7 / 49.9 / 67.9; rename 16/16 identical pixels |
| `independent_probe.py` | 42 of 50 values identical. All 100% component readouts, the 100% hand rule and lamp 99.9% reproduce. Eight near-chance values differ in the third decimal (floating point on another platform). Aligned nonlinear probe: 77.2 / 69.8 / 66.7 here against 77.9 / 69.0 / 64.5 |
| C/D verdict from archived rows | `CONFIRMED` |

## 2. Decision audit (is the 50% a scoring artefact?)

`python -m scripts.latch_decision_audit --out runs/latch/decision_audit.json`. 48 development layouts (7,100,000+), 16 cases each, 768 episodes. The original rule compares the model's imagined outcome frames for the two bays with renders of an open and a jammed door, on the pixels where those renders differ.

| Scoring variant | Correct | Chose left |
|---|---:|---:|
| original (quantized frames) | 50.0 | 100.0 |
| float frames | 50.0 | 100.0 |
| true outcome frames (positive control) | 100.0 | 50.0 |
| both candidates set to the left prediction | 50.0 | 0.0 |
| neutral picture (the reveal frame) | 50.0 | 0.0 |
| average outcome image (layouts 7,600,000+) | 50.0 | 41.7 |
| mirrored image | 50.0 | 100.0 |
| bays swapped | 50.0 | 100.0 |
| logistic calibration on 24 layouts (7,500,000+) | 50.0 | 100.0 |

The scorer gets every episode right on true frames and has no side preference of its own. The calibration fitted weight 0 and bias 0, because the margin carries no information about the answer. The model's own predictions say "left opens, right is blocked" in every episode (float left advantage min 0.63, median 1.12, max 4.77). Rescoring cannot recover the answer. Per-episode rows: `latch_decision_audit.csv`.

## 3. What the frozen world model's memory makes accessible

`python -m scripts.latch_access --out runs/latch/access/access.json`. Reader training: layouts 7,500,000–7,500,079 (1,280 episodes). Validation: 7,500,080–7,500,095. Test: 7,100,000–7,100,047 (768 episodes, held-out sign patterns). Three reader seeds, 3,000 Adam updates, best validation checkpoint. Readers:

- **summary**: an MLP on the model's current memory and latent at the reveal;
- **history**: attention pooling over every stored token, content only, no event times;
- **marked**: the same, plus one-hot marks at the event, clue and reveal steps (privileged timing);
- **aligned**: an MLP on the three correct latents (privileged timing).

Test accuracy (%), mean of three reader seeds. Chance is 50 for two-way targets and 33 for colours.

| Backbone, reader | Safe bay | Lamp | Fault side | Recorder colour | Current left colour |
|---|---:|---:|---:|---:|---:|
| trained, summary | 50.0 | 98.3 | 51.0 | 49.0 | 87.3 |
| trained, history | 50.0 | 100.0 | 100.0 | 95.7 | 81.7 |
| trained, marked | 50.0 | 100.0 | 100.0 | 95.7 | 80.9 |
| trained, aligned | 84.8 | 65.8 | 100.0 | 99.0 | 90.1 |
| trained, fault frames removed from the input, history | 50.0 | 50.0 | 50.0 | 98.6 | 87.2 |

- The hand rule applied to three aligned component readers scores 93.5 / 93.5 / 93.2 on the trained model, and 50% when the fault frames are removed.
- More layouts do not help the history reader. It stays at 50.0 with 12, 24, 48 and 96 layouts, while the aligned reader goes 69.6, 79.3, 87.8, 84.8.
- A sanity check with the same reader code reaches 100% on XOR of two bits among 30 noise dimensions.

**Random networks, reconciled.** Under these MLP readers, three random networks (torch seeds 10,000–10,002) exposed the lamp but left fault and recorder near chance. The review had reported strong random features. `python -m scripts.latch_random_reconcile` puts both probes on the same single-frame latents:

| Network | Fault, ridge | Fault, MLP | Recorder, ridge | Recorder, MLP | Left colour, ridge | Left colour, MLP |
|---|---:|---:|---:|---:|---:|---:|
| review's random network (seed 1729) | 100.0 | 100.0 | 97.4 | 81.2 | 96.0 | 89.7 |
| random 0 | 95.8 | 69.8 | 60.9 | 36.7 | 73.0 | 51.3 |
| random 1 | 79.7 | 56.2 | 78.6 | 51.0 | 51.7 | 41.1 |
| random 2 | 95.8 | 72.9 | 85.2 | 55.2 | 75.8 | 65.1 |
| trained | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 93.8 |

Both reports are right. Much of each single-frame fact is linearly available from a random encoder, but how much varies with the initialization. Ridge recovers more than the MLP recipe. Training makes all three facts perfectly available. So "the facts are stored" is mostly a statement about the images plus a probe, and only partly evidence that training taught the model to keep them.

## 4. Retrieval or composition?

`python -m scripts.latch_composition --out runs/latch/access/composition.json`, same features and splits as section 3.

| Reader on the trained model | Safe bay, test | Safe bay, train |
|---|---:|---:|
| history reader, label only, 3,000 updates | 50.0 (all seeds) | 50.0 |
| history reader, label only, 30,000 updates | 50.0 (all seeds) | 50.0 |
| MLP on the three correct latents | 93.9 | 99.4 |
| MLP on true one-hot facts | 100.0 | 100.0 |
| MLP on true one-hot facts + 200 noise dimensions | 48.3 | 100.0 |

Readers that must find the right moments themselves do not even fit their training data. With the right moments supplied, the composition is easy. With the right facts hidden among 200 irrelevant dimensions, 1,280 examples are enough to memorize but not to generalize. That is the expected behaviour of a sparse parity: Barak et al. (2022) show such problems need training time and data that grow steeply with the number of relevant bits.

A history reader trained jointly on the safe bay and the three component labels (`latch_composition_diag.py`) also failed: safe bay 50%, fault 50%, recorder 70–81%, left colour 55–72%. The same reader architecture recovers each fact on its own (section 3). Its single pooled vector does not serve four targets at once, so this row is a reader failure and is not evidence about the world model.

## 5. An RGB Transformer trained end to end

`python -m scripts.latch_supervised --model classifier [--aux-components | --aux-only recorder | --aux-only final_left | --recall-weight 1] --seed S --out ...`

- **Model:** the world model's encoder and Transformer sizes (2 layers, width 128, context 24), linear heads on the reveal token, 378k parameters.
- **Training:** the world model's own training stream, 3,000 updates of batch 4 at learning rate 5e-4.
- **Scoring:** 768 development episodes.
- **Base heads:** safe bay, lamp and fault side.
- **Component heads (privileged labels):** recorder colour and current left colour.
- **Recall (not privileged):** decodes the agent's own earlier frames, at 24 × 32, from the final state.

| Run | Safe choice | Four-case groups all right | Fixed-early pairs reversed | Fixed-late pairs reversed |
|---|---:|---:|---:|---:|
| label + lamp + fault, seeds 1729 / 1730 / 1731 | 50.0 / 50.0 / 50.0 | 0/192 each | 0/384 each | 0/384 each |
| + recorder and left colour heads, seeds 1729 / 1730 / 1731 | 100.0 / 100.0 / 100.0 | 192/192 each | 384/384 each | 384/384 each |
| + recorder head only, seed 1729 | 100.0 | 192/192 | 384/384 | 384/384 |
| + left colour head only, seed 1729 | 100.0 | 192/192 | 384/384 | 384/384 |
| + recall of earlier frames, seed 1729 | 50.0 | 0/192 | 0/384 | 168/384 (84 both right) |
| no fault head, + recorder head only, seed 1729 (predicted: fail) | 50.0 | 0/192 | 90/384 (45 both right) | 0/384 |
| no fault head, + recorder and left colour heads, seed 1729 (predicted: succeed) | 100.0 | 192/192 | 384/384 | 384/384 |

The last two rows test a prediction written before they ran (`PREDICTIONS.md`). The prediction counts how many relevant facts the safe-bay head must discover at once after the supervised heads have done their part: the "leap" of Abbe, Boix-Adserà and Misiakiewicz (2023). The rule is that learning fails when two or more facts remain to be found together and succeeds when at most one does. It fits all ten runs:

- **Two facts left to find, all fail:** fault head only (three seeds); recorder head only, without a fault head (one seed).
- **One fact left, all succeed:** fault + recorder, fault + left colour, recorder + left colour without a fault head (one seed each).
- **None left, all succeed:** fault + recorder + left colour (three seeds).

The ten runs are a small sample, and the rule may not transfer beyond this task.

With component heads, training accuracy jumps from chance to 100% between about updates 450 and 600. Without them, it stays at chance for all 3,000.

The label-only models are not guessing blindly. Their safe-bay answer follows the unrelated lamp: swapping only the lamp frames flips 100% of their answers (section 6). The recall objective did not help in this configuration: one seed, weight 1, a 24 × 32 target in which the signs are a few pixels.

## 6. Causal interventions on the models that solve the task

`python -m scripts.latch_interventions --checkpoints <six classifiers> --out runs/latch/interventions`.

For each of the 768 recipient episodes, the donor comes from the same layout and differs in one factor. The positions where the inputs differ are found from pixels:
- fault: the two latch frames;
- recorder: the two panel frames, with the swap also flipped so that the current arrangement is unchanged;
- lamp: the first frames.

The **sham** keeps the case but takes the fault frames from another development layout with the same schedule. Levels of intervention:
- **input:** splice the donor's frames. This equals the natural counterfactual episode, which was checked: 100% agreement.
- **stored_l0:** replace the first-block states at the evidence positions only.
- **span_l0:** replace the first-block states at every position from the evidence up to the decision.
- **final_l0:** replace only the decision position's first-block state.
- **stored_l1:** replace the evidence positions after the second block. Nothing downstream reads these.

Percentage of safe-bay answers that flip, in seeds 1729 / 1730 / 1731 of the component-supervised model:

| Factor | Expected | input | stored_l0 | span_l0 | final_l0 | stored_l1 |
|---|---|---:|---:|---:|---:|---:|
| fault | flip | 100 / 100 / 100 | 16 / 29 / 12 | 70 / 60 / 19 | 30 / 40 / 81 | 0 / 0 / 0 |
| recorder | flip | 100 / 100 / 100 | 25 / 64 / 29 | 22 / 61 / 29 | 78 / 39 / 71 | 0 / 0 / 0 |
| both | stay | 0 / 0 / 0 | 36 / 45 / 6 | 42 / 31 / 12 | 42 / 31 / 12 | 0 / 0 / 0 |
| lamp | stay (lamp flips) | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| sham | stay | 0 / 0 / 0 | 0 / 0 / 0 | 12 / 30 / 16 | 12 / 26 / 14 | 0 / 0 / 0 |

- **Input interventions do exactly what the task logic requires**, in every episode and every seed. The lamp input flips the lamp answer in 100% of episodes and the safe bay in none.
- **Editing only the stored states where the evidence arrived is not enough.** By the second block, the evidence has already been copied forward, into later positions and into the decision position itself. How it is split between the two differs by seed. For example, the fault sits mostly in later stored states in seed 1729 (70 vs 30) and mostly in the decision position in seed 1731 (19 vs 81).
- **The lamp is carried only in the later stored states** (span 100%, decision position 0%).
- **Partial state edits create states that natural inputs never produce.** The "both" edit and the sham should change nothing, yet they flip 6–45% of answers. These levels test where information flows, not what the model would do on any real input.

Rows: `latch_intervention_rows.csv`.

## 7. Three-door carousel: exact reference and recording

`afterimage/carousel_doors.py`, `python -m scripts.carousel_reference --out runs/carousel/reference --layouts 16`, `python -m scripts.carousel_replay`. Tests: `tests/test_carousel_doors.py` (7 pass).

**The task.** Doors A, B, C ride a carousel in one of two cyclic orders: A→B→C (s = +1) or A→C→B (s = −1). The camera sees the order. A latch flashes at bay f while the carousel is hidden. A photograph shows that bay j held door k at the moment of the fault. In both histories each door has probability 1/3 of being the jammed one before the photograph. After the identical photograph, the jammed door is (k + s(f − j)) mod 3. Across all combinations there are 54 elementary cases: 36 decisive (f ≠ j) and 18 easy (f = j).

**Exact truth table** (flash at bay 2):

| Order | Possible arrangements | P(jammed) before photo | Photo: bay 1 held A | Jammed |
|---|---|---|---|---|
| A→B→C | ABC, BCA, CAB | 1/3, 1/3, 1/3 | same | B |
| A→C→B | ACB, BAC, CBA | 1/3, 1/3, 1/3 | same | C |

**Bayes ceilings for each subset of evidence.** The rule is fitted on the whole distribution and scored per class:

| Evidence | Decisive | Easy | All |
|---|---:|---:|---:|
| none, order, flash, photo, order + flash, order + photo | 33.3 | 33.3 | 33.3 |
| flash + photo | 50.0 | 100.0 | 66.7 |
| order + flash + photo | 100.0 | 100.0 | 100.0 |

Only the full combination solves decisive cases. An updater that keeps only per-bay marginal beliefs (`marginal_updater`) also scores 50% on decisive and 100% on easy cases, because the two histories give it identical marginals. The enumerator and the cyclic formula agree on all 54 cases.

**Ceilings for an observer told the case class.** `ceilings_if_told_case_class` gives what an observer would score if told whether the flash bay and the photo bay coincide. The task never provides this. An earlier draft table mixed the two definitions; it was corrected before reporting.

**Rendered pairs.** 16 development layouts, 7,300,000+, held-out sign patterns. All pixel assertions passed.
- **same_history_two_photos** (192 pairs): identical inputs until the photograph, identical reveal, different answer.
- **opposite_orders_same_photo** (192 pairs): the inputs differ only before the shutter closes; the photograph and everything after are identical, yet the jammed door and the repair bay differ.

**Recorded replay.** `carousel_pair_replay.mp4` and the still `carousel_opening.png`:
- layout 7,300,000;
- flash at bay 2; photo shows bay 1 holding A; final arrangement C, A, B;
- history 1 has B jammed (repair bay 2); history 2 has C jammed (repair bay 0).

The input frames of the two runs differ only at frames 4–6. The video pauses before showing the answer.

**RGB tracker.** Reads the order, flash, photo and final arrangement from pixels at renderer-derived regions, then applies the cyclic rule. It scores 1,296/1,296 on 24 development layouts, including 144 episodes from two held-out (order, flash bay, photo bay) triples.

## 8. Carousel learners

`python -m scripts.carousel_supervised [--aux-components] --seed 1729 --updates 4000 --out ...`

- **Model:** the same RGB sequence Transformer (context 32).
- **Training stream:** layouts 7,400,000+ with the 84 training sign patterns, batch 16. Two (order, flash bay, photo bay) triples are never shown in training.
- **Scoring:** 24 development layouts (7,300,000+, held-out patterns), all 54 combinations each, 1,296 episodes.

| Learner | Repair bay, all | Decisive | Easy | Held-out triples | Opposite-order pairs both right |
|---|---:|---:|---:|---:|---:|
| RGB tracker + cyclic rule | 100.0 | 100.0 | 100.0 | 100.0 | not applicable |
| classifier, labels only | 31.9 | 33.0 | 29.9 | 31.9 | 0/432 |
| classifier + order, flash bay, photo bay and photographed-door heads | 36.0 | 36.0 | 36.1 | 35.4 | 0/432 |

Both learners are at chance, including on easy cases, where the answer is just the photographed door. The component heads show why (`scripts/carousel_head_check.py`, 6 development layouts):
- flash bay 100%;
- photo bay 100%;
- carousel order 50% (chance);
- photographed door 33% (chance).

The model learned where things happened but not which door is which. In this version, each door's colour is drawn per layout, so a door can only be recognized by matching its stripes and colour to the reference board. This is the identity-correspondence problem that also stopped the earlier door-sequence models. The carousel learner fails at perception before memory is tested.

**Fixed identities.** `--identity fixed` gives A, B and C fixed dominant colours (red, green, blue) and changes nothing else, so door identity becomes a first-order visual feature. Both runs used 6,000 updates and seed 1729.

| Learner, fixed identities | Repair bay, all | Decisive | Easy | Seen triples, decisive | Held-out triples | Opposite-order pairs both right |
|---|---:|---:|---:|---:|---:|---:|
| classifier, labels only | 31.9 | 33.0 | 29.9 | 33.2 | 31.9 | 0/432 |
| classifier + component heads | 88.9 | 83.3 | 100.0 | 100.0 | **0.0** | 288/432 |

- **The latch result repeats on a second task.** With labels only, the learner is at chance. With order, flash, photo-bay and photographed-door heads, all four components reach 100% by update 1,100. The repair bay follows: 96% training accuracy by update 1,700 and 100% by 2,300.
- **It learned a table, not the rule.** On the two (order, flash bay, photo bay) triples never shown in training, the learner is wrong in all 144 development episodes. That is not chance. `scripts/carousel_heldout_analysis.py` on 48 held-out episodes shows:
  - 41 answers are the door the cyclic rule gives for the opposite order;
  - 7 are the photographed door.
- **Why.** The rule (k + s(f − j)) mod 3 depends only on the order and the bay offset, and both held-out triples share an offset and an order with seen triples. A learner that had found the rule would generalize. This one looked up the nearest seen entry instead.

## 9. Can the decision label alone be made learnable?

`python -m scripts.latch_curriculum --schedule S [--compare K] --seed 1729 --out ...`. The safe-bay head is the only output; there are no component, lamp or fault labels. Each update renders 8 cases of one training layout. Three kinds of episodes:
- **easy_fault:** no swap, so the safe bay is just the bay opposite the fault.
- **easy_compare:** fault always on the left, so the safe bay depends only on whether the recorder's door is the one now on the left.
- **full:** all 16 cases.

`--compare 8` adds eight learned similarities between the final state and each earlier state as extra head features (an architectural prior, no labels). Predictions were written before each run (`PREDICTIONS.md`). 768 development episodes each:

| Schedule | Development safe choice | No-swap cases | Swap cases | Prediction |
|---|---:|---:|---:|---|
| full, 6,000 updates | 50.0 | 50.0 | 50.0 | fail: right |
| staged (1,500 easy_fault, 1,500 easy_compare, 3,000 full) | 50.0 | 50.0 | 50.0 | fail: right. Keeping easy_fault was predicted but did not happen. |
| easy_compare only, 3,000 updates | 49.7 | | | none made |
| mixed 0.4 / 0.3 / 0.3, 6,000 updates | 85.4 | 100.0 | 70.8 | fail: **wrong** |
| mixed, with comparisons | 85.4 | 100.0 | 70.8 | succeed: **wrong** |
| full, with comparisons | 50.0 | 49.5 | 50.3 | fail: right |

**The mixed runs found a colour-keyed shortcut.** The two mixed runs end with different weights but make the same choice on every development episode. On swap episodes they are right for every episode of a layout or wrong for all of them:
- right in all 34 layouts that include a blue-dominant door;
- wrong in all 14 layouts whose doors are red and green.

So the mixed curriculum taught a colour-specific rule for "the doors swapped", not a general comparison, and the comparison prior added nothing. A same/different comparison of two colours seen at different times was not learned from the label in any configuration tried. This matches the parity picture for the comparison itself: neither door's colour alone carries any signal about the label.

## Caveats

- One world-model checkpoint (seed 1729). The component-supervised result has three seeds. The ablations, the recall objective, the curriculum runs and the carousel learners have one each.
- The component labels are privileged. They show what signal is missing; they are not a proposed method.
- Readers and probes measure accessible information under a stated recipe. Section 3 shows how much the recipe matters.
- State-level interventions produce off-distribution states (section 6). Input interventions are the clean causal test.

## Files

- `tables.md`: every table above, regenerated from runs.
- `latch_access_summary.json`, `latch_composition_summary.json`, `latch_composition_diag.json`, `latch_random_reconcile.json`
- `latch_decision_audit.csv`
- `latch_supervised_rows.csv` and `latch_supervised_summary.json` (per-episode choices for every supervised run, with training metadata)
- `latch_interventions_summary.json` and `latch_intervention_rows.csv`
- `carousel_reference_summary.json`, `carousel_symbolic_rows.csv`, `carousel_pair_rows.csv`, `carousel_pair_replay.mp4`, `carousel_opening.png`, `carousel_pair_trace.json`
