# One-glance reality check (Stage 4, development pilot)

> Historical development results from commit `205c793`. Reproduce the affected probe fits after the recontact-turn correction. See [the protocol](dream_contamination_protocol.md).

Code: `afterimage/reality_check.py`, `scripts/reality_check.py`, `scripts/analyze_reality_check.py`; tests: `tests/test_reality_check.py`; evidence: `docs/evidence/dream-contamination-v1-reality-check/`.

**Task.** After a 12-step blind dream the agent holds ledger beliefs about four wall-ahead facts at headings −6, −2, +2, +6 turn steps (30 to 90° apart, so one real frame covers one fact). It may take a budget of 1 or 2 real looks (turning is free, frames are the budget). Policies see only ledger beliefs: **random**, **fixed** (always the first remaining heading), **uncertainty** (highest-entropy belief). The **oracle** reads simulator truth and is a ceiling only. A learned policy and an information-gain policy are not implemented.

**Setup.** Cohort 1100000+ (100 worlds), five layer-norm seeds, own dream and donor-swap dream, ledger weights fitted on calibration worlds. Gain is the reduction in summed Brier over the four facts; collateral flips are previously correct, unlooked facts that become wrong. On average 1.7 of 4 facts are wrong before any look.

| Condition | random | fixed | uncertainty | oracle (ceiling) |
|---|---|---|---|---|
| own dream, budget 1: Brier gain / facts corrected / collateral | 0.126 / 0.42 / 0.15 | 0.149 / 0.48 / 0.20 | 0.166 / 0.47 / 0.12 | 0.204 / 0.81 / 0.22 |
| own dream, budget 2 | 0.165 / 0.48 / 0.11 | 0.157 / 0.49 / 0.15 | 0.141 / 0.46 / 0.05 | 0.170 / 0.56 / 0.10 |
| swap dream, budget 1 | 0.132 / 0.46 / 0.12 | 0.152 / 0.51 / 0.17 | 0.165 / 0.47 / 0.08 | 0.214 / 0.85 / 0.19 |
| swap dream, budget 2 | 0.175 / 0.51 / 0.08 | 0.162 / 0.52 / 0.14 | 0.153 / 0.49 / 0.04 | 0.185 / 0.59 / 0.09 |

Paired differences in Brier gain (mean of five seed means; "CI>0" is seeds whose world-level 95% interval excludes zero):
- budget 1, uncertainty − random: +0.041 own (all five seed means positive, CI>0 in 1/5), +0.033 swap (1/5). Uncertainty − fixed: +0.017 own, +0.013 swap (0/5).
- budget 2, uncertainty − random: −0.024 own, −0.022 swap (0/5). Uncertainty is no better than random or fixed.
- oracle − uncertainty: +0.038 and +0.049 at budget 1, so uncertainty closes about half of the random-to-oracle gap there.

**Reading.** With one look, entropy-guided choice is modestly better than random on average and has the lowest collateral flips of the non-oracle policies at both budgets, but the advantage is not statistically reliable per seed and is small next to a fixed route. With two looks it gives no advantage. Most of the benefit is that any real look corrects some false facts. The preregistered gate for Stage 4 (gains persist under equal budgets) is **not met**; per the plan this is reported as a negative or weak result and the learned policy stays future work.

**Caveats.** One toy fact type; facts spaced so each look covers exactly one fact; the oracle's correction count is much larger than any non-oracle policy's (0.81 vs 0.47) because looks are chosen by readout entropy, which is only weakly related to which dreamed fact is wrong; world is the unit but the cohort is the same 100 worlds across seeds; noisy odometry, dropped frames and changed turn sizes are not tested; development data, not preregistered.
