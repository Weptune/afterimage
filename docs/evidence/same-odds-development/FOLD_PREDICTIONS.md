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
