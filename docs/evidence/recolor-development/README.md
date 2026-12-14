# Does paint alone change the decision? (development, 14 December 2026)

**Question.** Two frozen latch models were trained only on the decision label with a mixed curriculum (seed 1729; one with and one without a learned-comparison prior). Both chose the bay on all 768 development episodes exactly as a simple rule says: "go opposite the fault, and account for the doors swapping only when one door sign is blue-dominant". Is that rule what the models compute, or only a description that happens to fit?

**Test.** Repaint the doors without changing anything else, and check whether the model's choice moves the way the rule predicts.
- Each layout's two door colours are transformed together. That covers all six permutations of the RGB channels, plus two redraws of the non-dominant channels.
- The recorder panel is painted from the same colours, so every clue keeps its meaning.
- Glyphs, the red fault latch, the lamp, geometry, timing, the case and the correct answer are unchanged.
- Every changed pixel was checked to lie inside the sign and recorder paint (at most 386 pixels across at most 3 frames per episode). The identity permutation is pixel-identical to the original.
- Predictions for five hypotheses were committed first, in `70b568d` (`PREDICTIONS.md`).

**Scale.** 48 layouts × 16 cases × 8 transforms = 6,144 episodes per model, from 48 independent layouts.

## Result

| Transform | Predicted changes (blue rule) | Observed changes, model without prior | Observed changes, model with prior | Agreement with blue rule (both models) |
|---|---:|---:|---:|---:|
| identity permutation | 0 | 0 | 0 | 768/768 |
| green and blue exchanged | 256 | 256 | 256 | 768/768 |
| red and green exchanged | 0 | 0 | 0 | 768/768 |
| red→green→blue rotation | 240 | 240 | 240 | 768/768 |
| red→blue→green rotation | 256 | 256 | 256 | 768/768 |
| red and blue exchanged | 240 | 240 | 240 | 768/768 |
| non-dominant channels redrawn (×2) | 0 | 0 | 0 | 768/768 each |

- **The blue rule predicts every choice.** It matches all 6,144 choices of each model. The registered decision rule (at least 95% agreement on every transform, and every alternative below 90% on some transform) is met. The red, green, identity-matching and no-swap hypotheses each agree with 65–69% of choices on at least one transform.
- **A repaint flips confident decisions.** Exchanging green and blue changes 256 of 768 decisions, and the probability of the right bay moves by 0.333 on average, so these are flips between near-certain answers, not small wobbles. Exchanging red and green, which keeps blue where it was, changes nothing.
- **The physical event never changed.** The fault, the clue's meaning and the correct answer are the same in every repainted episode.

Rows: `model_rows.csv.gz` (unrounded probabilities) and `predictions.csv.gz`, with the hashes in `manifest.json`.

## What it establishes, and what it does not

**Established.** For these two networks, whether a swap is taken into account is governed by the blue channel of the door paint, not by matching the doors' identities. That is causal at the level of inputs, measured on in-distribution repaints. Every channel value of each repainted colour still occurs in training, because training colours are channel-symmetric.

**Not established:**
- whether other initializations pick blue, another channel, or a real comparison (runs registered next);
- what inside the network implements the rule.

Both models come from one data stream and one initialization seed, and they agree on every episode, so they are not two independent replications.
