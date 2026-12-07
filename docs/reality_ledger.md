# Reality Ledger (minimal, v0.1)

Code: `afterimage/ledger.py`; integration: `Agent.ledger` in `afterimage/contamination.py`; tests: `tests/test_ledger.py`.

**What it is.** An append-only log of typed records (`observation`, `imagination`) plus provenance-linked beliefs. A belief's status is derived from what supports it: `observed` (a real frame covers the queried view), `inferred` (a real frame only partly covers it), `dreamed` (only imagination supports it), `unknown` (nothing does). Observation records can only be created from sensor frames; nothing is ever edited; `retract` appends a superseding `unknown` belief. The ledger sees only the agent's own actions (turn counts, whether it moved), never simulator truth.

**Update rule (fixed, not learned).** observed: use the model readout. inferred: `0.5·readout + 0.5·base_rate`. dreamed or unknown: report the prior (`base_rate`) instead of the decoder readout, because a crisp dreamed readout is not evidence.

**Not built yet.** A learned source-tag gate, a calibrated shrinkage weight, selective local correction of a retracted fact while holding others, conflict resolution between observations, and the active reality-check policy.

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
