# Follow-up check: does a larger sign keep door identity inside a prediction-trained encoder?

Written 13 December 2026, before any large-sign model was trained or scored.

## Why

In the seed-1729 pilot every world model followed the bay rule. The diagnostics placed the failure upstream of the gate. Signs covered about 3% of the frame and were not rendered by the decoder (sign-region L1 0.30). Training also lowered a fixed probe's identity accuracy below that of a random encoder (61–70% vs 89% on stable colors).

## Change

Only the sign geometry changes (`--sign-profile large` in `afterimage/door_sequences.py`). Half-width goes from 0.24 to 0.45 and the height span from 0.30–0.45 to 0.05–0.45 wall units. A frontal sign is about 34 × 13 pixels (about 14% of the frame) instead of about 19 × 5. Stripes are about 4 pixels wide. The door status stays visible below the sign. Everything else is the same as the pilot: scenes, seeds, timing, cases, query forks, model code, optimizer and readouts. The controls are rerun on the large profile first.

## Check and decision rule

Train only `selective` (the existing per-token gate) for 3,000 updates on a large-sign training stream (seed 1729, the same stream construction). Then apply the pilot's probe at the same budget (logistic on |code(glimpse) − code(view)|; fit on 108 development scenes, test on 108) to its encoder and to a random-init encoder.

- **Continue** to a full four-variant retrain (6,000 updates each, the same decision rules as `PILOT_PLAN.md`) only if both hold: (a) on stable signs, the trained encoder's identity probe is at least the random encoder's; (b) on repainted signs it is at least 60%.
- **Otherwise**, stop. Report that, even with a sign large enough to resolve, future-frame prediction does not retain identity in this encoder family.

This 3,000-update check is a retention test, not a pilot result. Its development accuracies are reported but not compared with the 6,000-update pilot.

## Check result and amendment (added before scoring the 6,000-update models)

The check passed. On stable signs, the trained 3,000-update `selective` encoder's probe reached 99.2% (random encoder: 93.4%). On repainted signs it reached 68.3%, and on partly covered signs 55.6% (random encoder: 60.7% and 57.1%). The four-variant retrain was started.

The same 3,000-update model, and an 8-scene look at the 4,000-update `selective` checkpoint, had not yet learned to carry memory through darkness. Visible accuracy was 61–79% and hidden convergent accuracy was 50%, whereas the standard-sign models reached about 90% on cases without a swap by 2,000 updates. Amendment, written before any 6,000-update large-sign model was scored: if `selective` at 6,000 updates fails either the visible-correction floor or the convergent hidden floor of `PILOT_PLAN.md`, the large-sign comparison at that budget is reported as **undertrained**, not as a test of assignment. All four variants then continue on the same stream, cycled a second time, to 12,000 updates with identical settings, and the `PILOT_PLAN.md` rules apply at 12,000.

**Applied.** `selective` at 6,000 large-sign updates scored 91.8% visible (91.7% on changed doors) but only 52.3% hidden on convergent cases, which fails the convergent floor. The large-sign comparison at 6,000 updates is therefore undertrained. Every variant continues to 12,000 updates on the same stream, cycled in order. The 6,000-update checkpoints were saved without optimizer state, so each continuation restarts its Adam moments at update 6,000, identically for every variant. To bound compute, the extended comparison keeps the three variants the decision rules use (`whole_frame`, `selective`, `spatial`) and drops the extra `tagged` comparator.
