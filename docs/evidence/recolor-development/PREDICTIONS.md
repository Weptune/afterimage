# Recoloring experiment: predictions committed before evaluation

Written and committed before any model ran on a recoloured episode. The evaluation command and its manifest record this file's commit.

## The setup

- **Models.** The two frozen mixed-curriculum latch models: `runs/latch/curriculum/mixed-cmp0-s1729/step-006000.pt` (no comparison prior) and `mixed-cmp8-s1729/step-006000.pt` (comparison prior).
- **Episodes.** All 16 cases of the 48 development layouts (latch/dev 7,100,000–7,100,047) under 8 transforms:
  - the 6 permutations of the RGB channels of both door colours;
  - 2 nuisance redraws of the non-dominant channels.
- **What changes.** Only the sign and recorder paint, verified per episode: every changed pixel lies inside the sign and recorder paint mask, and the actions and sensor flags are identical. The identity permutation `perm_012` is pixel-identical to the original episodes.
- **What stays fixed.** Glyphs, the red fault latch, the lamp, geometry, palette, timing, the case and the correct answer.
- **Predicted choices.** `predictions.csv.gz` (sha256 of the uncompressed file `a4287d08…231d`) lists, for every episode, the choice each hypothesis predicts.

## Hypotheses

- **identity_matcher:** always correct, unchanged by paint.
- **no_swap:** the bay opposite the fault.
- **blue_membership:** correct when there is no swap or a sign is blue-dominant, otherwise no_swap. This rule reproduces all 768 original choices of both models.
- **red_membership** and **green_membership:** the same rule keyed on red or on green.

Predicted accuracy (out of 768) and number of choices that change relative to the original episodes:

| Transform | identity matcher | no swap | blue membership | red membership | green membership |
|---|---|---|---|---|---|
| perm_012 (identity) | 768, 0 changed | 384, 0 | 656, 0 | 640, 0 | 624, 0 |
| perm_021 (green and blue swapped) | 768, 0 | 384, 0 | 624, **256** | 640, 0 | 656, 256 |
| perm_102 (red and green swapped) | 768, 0 | 384, 0 | 656, **0** | 624, 272 | 640, 272 |
| perm_120 | 768, 0 | 384, 0 | 640, **240** | 624, 272 | 656, 256 |
| perm_201 | 768, 0 | 384, 0 | 624, **256** | 656, 240 | 640, 272 |
| perm_210 (red and blue swapped) | 768, 0 | 384, 0 | 640, **240** | 656, 240 | 624, 0 |
| nuisance_0, nuisance_1 | 768, 0 | 384, 0 | 656, 0 | 640, 0 | 624, 0 |

The models start at 656/768 with both colour-membership answers identical to blue_membership. So the hypotheses make opposite predictions on specific transforms:
- **perm_102:** blue_membership predicts no change at all; the red and green rules predict 272 changed choices.
- **perm_021:** blue_membership predicts 256 changed choices, which the red rule does not.

## Decision rules (per model)

- **Supported:** blue_membership if it agrees with at least 95% of choices on every transform, and every other hypothesis agrees with less than 90% on at least one transform.
- **Rejected:** blue_membership if it agrees with less than 90% of choices on any permutation.
- **Ambiguous:** anything in between, reported as such with the per-transform agreement.

Also reported, without a decision rule: changes in confidence (mean absolute change in the probability of the right bay), and whether the identity permutation reproduces the original choices exactly (it must; otherwise the evaluation is broken).

## Registered next: other initializations (before training)

`scripts/latch_curriculum.py --schedule mixed --data-stream 0 --seed S` for S = 2, 3, 4, 5 (data stream fixed, initialization varied), plus S = 2 on data stream 1 (data varied). Each run gets 6,000 updates of 8 and no comparison prior. The same 6,144 recoloured episodes are scored after training.

Predictions:

1. At least 3 of the 5 models end with a one-channel shortcut: one of the blue, red or green membership rules agrees with at least 95% of choices on every transform, and accuracy is 80–90%.
2. Among the models with a one-channel shortcut, at least two different channels occur. The task is symmetric in colour channels, so nothing favours blue.
3. No model learns a general comparison (at least 95% accuracy on every transform).

The first two predictions fail if every shortcut model uses blue. That would point to something in the renderer or the encoder that favours blue, which would then need investigating.
