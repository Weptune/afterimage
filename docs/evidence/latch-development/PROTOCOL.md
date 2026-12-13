# Which door jammed? Development protocol

Written 14 December 2026, before any learned model was scored on this task. Everything under this protocol is **development** evidence. A separate confirmatory protocol will freeze code, checkpoints, splits, metrics and decision rules before reserved layouts are opened.

## Question

Can a visual world model remember an event whose owner it cannot yet know (a latch jamming at the left or right bay while the door signs are hidden), then use a later clue (which door occupied the left bay at fault time) to assign that event to the right door, and act on it after the doors may have moved?

## Task (`afterimage/latch_doors.py`)

Per base layout there are 16 cases: fault side × left occupant at fault time × swap in darkness × service lamp. The four-case table (fault side × recorder) fixes the jammed door. The swap fixes where it is at the end, and the lamp is an unrelated fact. Actions and sensor flags depend only on the layout's timing and the query (send left, send right, lamp query). They are identical across all 16 cases. Learners see RGB frames where the sensor is on, actions and the sensor flag. Door identities, fault side, swap, masks and poses stay on the scorer side.

## Splits

| Use | Layouts | Sign patterns |
|---|---|---|
| Training stream for world models | 7,000,000 + 4 × update + slot | 84 training patterns |
| Reader and leakage fits | 7,500,000 onward | training patterns |
| Development scoring | 7,100,000 onward (timings cycled) | 42 held-out patterns |
| Tuning, if needed | 7,200,000 onward | held-out patterns |
| Reserved for confirmation, untouched | 7,900,000 onward | to be fixed in the confirmatory protocol |

None overlaps cohorts A–D, the door-sequence ranges (6,1xx,xxx–6,3xx,xxx) or the ranges in `scripts/freeze_final.py`.

## Primary development measures

1. Safe-bay choice and executed cart completion per episode. Also the fraction of (layout, arrangement, lamp) groups whose **four** fault × recorder cases are all correct. Chance is 1/16 for a random policy. Any policy that ignores one of the two clues scores 0 by construction.
2. Fixed-early forks: one saved state before the recorder, continued with both clues. Report correct reversals, any reversals and both correct, with denominators. Fixed-late pairs: the same recorder with the opposite fault side.
3. Unrelated fact: lamp accuracy, and whether the lamp prediction changes between the two clue branches (it should not).
4. Belief before and after the clue over (neither, A only, B only, both), when a model or readout provides probabilities. The exact target is (0, ½, ½, 0) before the clue and one-hot after it.
5. Held-out next-frame prediction error for world models.

Resampling unit: the layout, with all of its 16 cases and both fork branches kept together. Training seeds are reported separately from layout variability.

## Development decision rules

- A shortcut audit must pass first. Early-only, late-only and final-frame-only readers stay within 5 points of 50% on held-out layouts, and the fork and complement pixel assertions hold.
- A learned model "solves" the development task if its safe-bay accuracy is at least 90% and the all-four rate is at least 75% of groups, with lamp accuracy at least 90% and lamp change under the fork at most 5%.
- If a plain full-history Transformer world model meets the solve criterion, the next experiment is the generalization test (third object, held-out compositions), not a new architecture.
- If it fails, the next rung is chosen by its failure pattern. It could be at chance on everything, ignore one clue (reversing on one family only), or fail to retain (lamp or event lost). The options are a context-limited baseline, a model that carries two weighted assignments, and a supplied visual-event diagnostic.
