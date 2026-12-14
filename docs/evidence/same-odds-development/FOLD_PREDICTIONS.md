# Three-fold structural generalization: predictions committed before training

Each run's manifest records the commit that contains this file. A fold holds out every case whose unordered {flash bay, photo bay} pair is the fold's pair, in both directions and both orientations, with all three photographed doors (`afterimage/carousel_folds.py`). That is 12 of 54 elementary cases per fold. Scoring uses matched opposite-order pairs on 24 development layouts (`carousel/dev`, 30,000,000+), which gives 144 held-out decisive pairs per fold. The primary measure is **both repair choices right on a held-out decisive pair**.

## A. Perfect perception (`scripts/carousel_symbolic.py`)

Learners see one-hot tokens for what an ideal perceiver reads from each visible frame and are trained on the repair bay only: an MLP, a 2-layer Transformer and a GRU. Five initialization seeds each, 3,000 updates of 64, with data order shared.

| Learner | Seen decisive pairs, both right | Held-out decisive pairs, both right |
|---|---|---|
| MLP | ≥ 90% | < 20% in every fold |
| Transformer | ≥ 90% | < 20% in every fold |
| GRU | ≥ 90% | < 20% in every fold |
| exact enumeration, cyclic rule | 100% | 100% |
| opposite-order rule, copy the photographed door, marginal updater | 0% | 0% |

The reason for the held-out prediction is that, in a one-hot encoding, a held-out pair of bays is a combination of flash and photo bays that never appeared together. Nothing in these architectures makes the bay offset f − j a shared quantity.

**Outcome that would change the claim:** any generic learner reaching ≥ 80% on held-out pairs in a fold. That would mean ordinary architectures can extend the relationship from perfect events, and the RGB failures would then be about perception or the training signal.

**Unsure:** I make no prediction about which wrong answer held-out cases get, or whether seen-case accuracy reaches 90% with the repair label alone.

## B. RGB, fixed identities (`scripts/carousel_train.py`)

Shared pool `fixed-s0` (stream 0, 24,000 episodes), batch 16, 6,000 updates, learning rate 5e-4. Pilot with initialization seed 1 on all three folds, then seeds 2–5.

| Targets | Seen decisive pairs | Held-out decisive pairs |
|---|---|---|
| decision (repair bay only) | ≤ 10% (no learning) | ≤ 10% |
| identity (repair bay + jammed identity) | ≤ 10% | ≤ 10% |
| components (+ order, flash bay, photo bay, photographed door) | ≥ 90% | < 20% in every fold |

**Outcome that would change the claim:** the components learner reaching ≥ 80% held-out pairs in any fold. The legacy holdout's 0/144 would then be an artefact of that split.

## Error analysis, defined before looking

For every held-out episode of every learner, the choice is labelled with each explanation it matches:
- **cyclic:** the true rule;
- **opposite:** the cyclic rule with the order reversed;
- **copy_photo:** repair the photographed door;
- **frequency:** the repair bay most often correct in the fold's training cases sharing the same (order, photographed door, final arrangement), computed by enumeration over training elementary cases with uniform starts;
- **nearest_seen:** the answer of the training case(s) at the smallest Hamming distance over (order, flash bay, photo bay) with the same photographed door. A tie between different answers counts as no match.

Counts are reported with all matches listed, and a choice that matches several explanations counts for each.

## C. Same perception, with and without hypothesis structure (`scripts/carousel_structured.py`)

Registered before any training of these models. Both models receive five event frames per episode, at supplied event times, and fixed crop boxes from the renderer geometry. Both use the same learned perception module: a shared crop encoder that compares every sign to the three reference slots, plus latch and bay-mark scorers. Both are trained on the repair bay only, from the same `fixed-s0` pool, with batch 16, Adam 1e-3, 3,000 updates and the same batch order.

- **structured:** exact combination over the 6 arrangements, with the unseen turn as a cyclic rotation. Hard-coded.
- **unstructured:** an MLP on the same perception features.

Pilot first: fold 0, initialization seed 1, both models. Then seeds 1–5 on all three folds if the pilot trains.

| Model | Seen decisive pairs | Held-out decisive pairs |
|---|---|---|
| structured, joint memory | ≥ 90% if perception is learned from the decision alone; I am unsure it will be | within 5 points of its seen-pair score |
| the same trained structured model, evaluated with marginal memory | 0% (decisive episodes 50%) | 0% |
| the same trained structured model, evaluated with committed memory | equal to joint (clean views) | equal to joint |
| unstructured | uncertain | < 20% |

**Most informative outcome:** the structured model is at least 80% on held-out pairs while the unstructured model is below 20%, with the same perception and the same supervision. That would isolate the hypothesis structure as what lets the relationship extend to an unseen combination.

**Outcome that would weaken it:** the structured model fails to learn perception from the decision label (seen pairs below 50%). The comparison would then need component or matching supervision, which would be disclosed.

## D. Learned transition (registered after the fold-0 structured pilot, before any learned-transition training)

The fold-0 pilot (seed 1) came in after section C was registered. Structured, joint memory: 144/144 held-out pairs. Marginal memory: 0/144. Unstructured: 0/432 pairs, including seen ones.

The next variant replaces the hard-coded rotation for the unseen turn with a free 6 × 6 transition over arrangements, initialized uniform and learned from the repair decision along with perception. Everything else matches section C.

| Model | Seen decisive pairs | Held-out decisive pairs |
|---|---|---|
| structured, learned transition | ≥ 90% | ≥ 80% in every fold; I am not confident of this |

The learned transition is inspected afterwards: its mass on the three cyclic rotations of each row, against the other three arrangements.

**Outcome that would matter:** high seen accuracy with low held-out accuracy. That would mean the transition can fit the training combinations without becoming a rotation, so the supplied rotation, not the hypothesis space alone, does the generalizing.

## E. Per-layout door colours (registered before training on the matched-identity pool)

Pool `matched-s1` (data stream 1, door colours drawn per layout). A door can be recognized only by comparing it with the reference board. Same models and budgets as sections C and D. Initialization seeds 1–3 on all three folds, structured (rotation) and unstructured.

| Model | Seen decisive pairs | Held-out decisive pairs |
|---|---|---|
| structured, rotation | ≥ 80%, uncertain. The crop matcher must compare a 5 × 19 bay sign with an 8 × 7 reference slot, so learning to match from the decision alone may fail. | within 5 points of seen |
| unstructured | < 10% | < 10% |

**Outcome that would matter:** a structured model that falls below 50% on seen pairs here while succeeding with fixed colours. Learning to match from the decision label would then be the limit, not keeping the hypotheses.

## F. A bay-equivariant generic learner (registered before training)

`scripts/carousel_symbolic.py --learners circular`: perfect-perception inputs arranged per bay and processed by circular convolutions over the bay axis, with weights shared across bays. Its output rotates with any cyclic relabeling of the bays, which is an exact symmetry of the carousel task. It has no hypothesis structure and is trained on the repair bay only, with the same budget as section A and 5 seeds × 3 folds.

**Prediction:** seen decisive pairs ≥ 90%, held-out decisive pairs ≥ 80% in every fold. Each held-out (f, j) is a cyclic rotation of a trained pair with the same displacement, so equivariance alone should carry the relationship.

**Disclosure.** This symmetry plays the same role as training-time augmentation by relabeling bays, and such augmentation would leak held-out cases. The result therefore shows which inductive bias suffices; it does not show that an ordinary network discovers the relationship. In camera images the bays sit on a line, not a cycle, so an image model does not get this symmetry for free.

## G. An action-conditioned image world model (registered before training)

`scripts/carousel_world_model.py`: the existing pixel world model (`door_world_model`, the "tagged" variant with context 32, the same family as the latch and door-sequence models). It is trained only to reconstruct and predict camera frames. The data are 2,000 batches of 4 clips, each with one repair branch, from carousel/train stream 3, excluding fold 0's held-out cases. Training is 6,000 updates, with seed 1729 inside the existing trainer.

**Decision.** For each development branch, the model conditions on what it saw up to the reveal and imagines each repair action in darkness. It picks the bay whose imagined latch is closest to a repaired render. A positive control with true outcome frames scores 108/108.

**Prediction:** at most 10% of decisive pairs both right, on seen and on held-out pairs. The latch world model never imagined a door state that depended on remembered evidence, and nothing here gives a stronger signal.

**Outcome that would matter:** at least 50% on seen pairs. That would make a pixel world model a serious contender on this task and would call for the full fold comparison.

## H. Outcome of F, and an image-level equivariant comparator (registered before training)

**Section F outcome:** the bay-equivariant symbolic learner reached 100% on seen and on held-out decisive pairs in all 5 seeds × 3 folds, as predicted. With perfect perception, built-in cyclic symmetry is enough to extend the relationship to unseen combinations. This is a serious competing explanation for the structured model's success: the structured model may succeed because its hypothesis space builds in the same symmetry, not because it keeps several hypotheses.

**Test:** `--model equivariant` uses the same learned perception as the structured and unstructured models, with per-bay features passed through circular convolutions over the bay axis. It has no hypothesis space and no filter, is trained on the repair decision only with the same budget, and runs with seeds 1–3 on all three folds (fixed identities).

**Predictions:**
- If equivariance alone suffices, held-out ≈ seen.
- I am uncertain whether this architecture can learn perception from the decision label, as the unstructured MLP could not. If it cannot, it fails on seen and held-out alike, and the comparison with the structured model then concerns learning perception rather than generalizing.

I do not commit to a direction.

## I. Separating perception learning from generalization (registered before training)

Pilot outcome for section H: the image-level equivariant head with learned perception stayed at chance during training (32% at 3,000 updates) and scored 1% of pairs, like the unstructured head.

Two follow-ups, each run with seed 1 on all three folds (fixed identities):

1. **`--perception-labels` (privileged).** The perception module is supervised directly: door identity in each bay in the carousel view and after the reveal, the photographed door, the flash bay and the photo bay. The head is trained on the repair bay. This is run for the unstructured (MLP) and equivariant heads.
   - **Prediction:** both reach ≥ 90% on seen pairs. The equivariant head reaches ≥ 80% on held-out pairs; the MLP head stays below 20%. This would match the perfect-perception symbolic results.
2. **4× budget (12,000 updates), decision only.** Unstructured and equivariant heads, fold 0, seed 1.
   - **Prediction:** both still below 10% of pairs. The failure is the training signal, not the number of updates.

If outcome 1 holds, the structured filter's advantage in the RGB setting is that it learns perception from the decision alone. Given the same learned perception, the equivariant head generalizes as well.
