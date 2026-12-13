# Seed-1729 door-sequence pilot: plan fixed before development scoring

Written 13 December 2026, after the shortcut controls and the overfit check and before any learned model was scored on development scenes.

## Question

Can a world model that receives only camera frames, actions and the sensor flag learn, through future-frame prediction, which remembered door to update after the doors may have swapped bays and the signs may have been repainted?

## Matched variants

All four share data, order, optimizer (Adam, learning rate 5e-4, gradient clip 1.0), initialization seed 1729, batch (6 episodes × both query forks = 12 clips of 16 actions) and loss (0.5 × reconstruction L1 + prediction L1, plus the existing 0.1-weighted self-supervised confidence target for gated models). No door IDs, masks or labels are used in training.

| Variant | What changes | Parameters |
|---|---|---:|
| `tagged` | no gate; tokens carry the sensor flag (extra comparator) | 854,739 |
| `whole_frame` | `epistemic_gate_v3="enc_conf"`: one confidence suppresses every earlier token | 855,540 |
| `selective` | `epistemic_gate_v3="selective"`: per-token penalty from latent content and odometry | 860,037 |
| `spatial` | selective plus a shift-tolerant comparison of stride-4 feature maps as one more gate input | 860,886 (+849) |

Budget: 6,000 updates each, 72,000 clips, 1,152,000 transitions. This is distinct from the 3,000-update junction budget and the 600-update sign-classifier budget. It was chosen after the overfit check showed that loss fell sharply only after about 1,500–2,000 updates. No development outcome was examined beforehand.

## Readout and endpoints

The readout is not fitted. At the query frame, the predicted image is compared with two simulator renderings that differ only in the queried door's status. Only the pixels where those renderings differ are used.

- Primary: hidden-door status accuracy on **divergent** cases, where the wrong assignment predicts the other status. Score it on `partly_covered` and `repainted`, and separately on swapped cases.
- Secondary: visible correction (status changed during darkness), visible and hidden accuracy and joint accuracy per arm. Also report full-frame, door-region and sign-region L1, and the gate's suppression of the first versus second earlier view.
- Leak check: `fully_hidden` divergent cases must stay near 50%.

## Decision rules for this pilot

1. Treat a variant as having learned identity-based assignment only if its divergent swapped hidden accuracy on `repainted` and `partly_covered` is at least 65%. The bay rule scores 0% there, and chance is 50%.
2. Visible-correction floor: at least 90% on changed visible doors in every arm.
3. Bound on hidden losses: at least 90% hidden accuracy on convergent cases, where either assignment gives the same answer.
4. Practical gain: `spatial` must beat `selective` by at least 10 points on the primary endpoint. The paired scene-bootstrap interval must exclude zero.
5. Scaling: run five seeds only if rule 4 passes together with rules 1–3. Otherwise report the pilot as it stands and choose between redesigning the mechanism and closing the branch.

Comparison panel, with input assumptions kept visible: the hand-written stripe alignment and the five supervised stripe matchers use extracted sign descriptors and, for the matcher, identity labels. The world models see raw frames only.
