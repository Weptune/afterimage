# Draft confirmatory protocol: four-door parity (NOT locked; owner authorization required)

Status: draft prepared on development fixtures only. No reserved seed (four-door range
190,000,000-190,999,999) has been generated, rendered or scored. Locking and opening the cohort
require the owner's explicit, separate authorization.

## Smallest primary claim worth locking

On fresh layouts, for held-out combinations of flashing bay and photographed bays, a 24-arrangement
filter whose perception is learned from the repair decision alone answers both members of
opposite-parity matched pairs correctly, while the same trained weights with their pre-photograph
memory projected onto single-door and pairwise tables do not.

The second half is a theorem (exactly 0 pairs for any deterministic readout); it is included as an
implementation check, not as an empirical endpoint. The empirical endpoint is the first half, compared
with the strongest matched comparator that shares the filter's perception, inputs, data and budget.

## Design

- Data unit: a layout (one appearance draw and timing) is the independent cluster. Each layout
  contributes, per fold, the held-out (fault bay, ordered photo pair) combinations: 4 ordered
  combinations x 2 opposite-parity kinds (random, one-exchange) = 8 decisive pairs.
- Cohort: 64 fresh layouts from the sealed range, timings balanced (16 per timing).
- Models: the six fold-specific filters and comparators frozen at the development commit, five
  initializations each (seeds 1-5), weights hashed in the lock manifest. No retraining after the lock.
- Primary endpoint: pair success on held-out decisive pairs, pooled over folds and initializations,
  for the filter. Secondary: the same for the comparator; the paired difference (filter minus
  comparator) with all rows of a layout resampled together.
- Success criterion (filter): lower bound of the 95% layout-cluster bootstrap interval above 0.90.
- Comparison criterion: paired difference lower bound above 0.50.
- Implementation checks (must hold exactly, else the run is invalid, not failed): pairwise-table
  readout 0 decisive pairs; parity-number readout identical choices to the full filter; pixel audit
  of every pair passes; same-parity control pairs have identical correct answers.

## Power reasoning (from development rows)

Development: filter 100% of held-out pairs in every run so far; comparators below 2%. With 64 layouts
x 8 held pairs x 6 folds x 5 initializations, even a true filter rate of 0.95 gives a bootstrap lower
bound well above 0.90 (dry run below). The binding uncertainty is not sampling but whether the
development result survives fresh appearances and timings.

## Failures and handling

- A run that does not fit its training data, or a pixel-audit failure, is reported, not replaced.
- Any deviation from this document is logged before outcomes are opened.
- If the filter fails on the cohort, the paper reports the failure as the confirmatory result.

## Dry run on development fixtures

`scripts/protocol_dry_run.py` (to be written with the lock) simulates the full scoring pipeline on the
development set with the development checkpoints, producing the exact tables the confirmatory run
would produce, so that the scorer is frozen before the cohort exists.
