# Reality Ledger (minimal, v0.1)

> Historical development results from commit `205c793`. Reproduce the affected probe fits after the recontact-turn correction. See [the protocol](dream_contamination_protocol.md).

Code: `afterimage/ledger.py`; integration: `Agent.ledger` in `afterimage/contamination.py`; tests: `tests/test_ledger.py`.

**What it is.** An append-only log of typed records (`observation`, `imagination`) plus provenance-linked beliefs. A belief's status is derived from what supports it: `observed` (a real frame covers the queried view), `inferred` (a real frame only partly covers it), `dreamed` (only imagination supports it), `unknown` (nothing does). Observation records can only be created from sensor frames; nothing is ever edited; `retract` appends a superseding `unknown` belief. The ledger sees only the agent's own actions (turn counts, whether it moved), never simulator truth.

**Update rule.** observed: use the model readout. inferred: `w_partial·readout + (1−w_partial)·base_rate`. dreamed: `w_dreamed·readout + (1−w_dreamed)·base_rate`; unknown: the prior. The two weights are fitted per trained model by closed-form least squares on a separate calibration cohort (seeds 900000+) and clipped to [0, 1]; they are never fitted on assay worlds. The first version used fixed weights (0.5 and 0), which is what failed below.

**Not built yet.** A learned source gate, local correction with preservation of unrelated facts, and conflict resolution. A separate development evaluator compares active looks.

## Development results (cohort 800000+, 100 worlds, blind 12, five seeds)
Gain = Brier(standard readout) − Brier(ledger belief); positive means the ledger is better.

| Recontact | Ledger status | Gain, own dream | Gain, false-swap dream |
|---|---|---|---|
| direct | observed | 0.000 (identical by construction) | 0.000 |
| partial | inferred | **−0.057**, worse in 5/5 seeds | −0.055, worse in 5/5 |
| indirect | dreamed | +0.008, not distinguishable from 0 | +0.010, 0/5 |
| none | dreamed | +0.067 (3/5 seeds above 0) | +0.094 (5/5 above 0) |

Reading: the ledger helps when no real evidence exists, because it stops reporting a confident dreamed readout, and it never harms direct views. The fixed 0.5 shrinkage on partial views is a design error: the model's readout from a 15° offset is already informative (probe AUC about 0.98), so shrinking it hurts. A calibrated weight fitted on the calibration split (not on these assay worlds) is the fix to try next.
Caveats: development data only; "dreamed" gain compares against a poorly calibrated readout and a trivial prior, so a risk-coverage comparison is still needed; no selective repair or collateral-loss metric exists yet; the status rule is hand-written, not learned.

## Calibrated version (cohort 1000000+, 100 worlds, blind 12, five seeds, weights fitted on cohort 900000+)
Fitted weights: partial 0.92 to 1.00 (the partial view is almost fully trusted), dreamed 0.00 to 0.43 (the dream readout earns a small, seed-dependent weight).

| Recontact | Mean Brier gain, own dream | Mean Brier gain, false-swap | Risk-coverage AURC standard → ledger |
|---|---|---|---|
| direct | 0.000 | 0.000 | 0.023 → 0.023 |
| partial | -0.000 | -0.000 | 0.042 → 0.041 |
| indirect | +0.020 (2/5 seeds above 0) | +0.021 (4/5) | 0.443 → 0.401 |
| none | +0.091 (4/5; seed range 0.001 to 0.286) | +0.094 (4/5) | 0.473 → 0.380 |

Reading: with calibrated weights the partial-view harm disappears (confirming the fixed 0.5 was the cause), there is no harm on directly observed views, and under unresolved ambiguity (no or indirect evidence) the ledger improves proper score and the risk-coverage curve. Caveats: development cohorts only; one model family; one binary fact; the seed with the largest gain (1731, 0.286) is one whose standard readout was badly overconfident, so the mean is driven by it; weights are fitted per model, so a new model needs its own calibration; selective repair and collateral-loss metrics are still not implemented.
