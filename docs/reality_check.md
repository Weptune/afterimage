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

## Replacement five-seed benchmark (cohort 1850000+, 8 December 2026)

Verified across all five replacement CUDA-AMP models (`runs/replication-20261208/s{1729..1733}`), 100 fresh shared worlds (`1850000..1850099`), both dream types (`own`, `swap`), budgets `1` and `2`, and five policies including `raw_uncertainty` (entropy of the unshrunk model readout, removing the `w_dreamed = 0` tie degeneracy). All 10,000 rows verified for exact world coverage, uniqueness, checkpoint hashes, and exact `real_observations_used == budget` (`scripts/benchmark_reality_check.py`, `docs/evidence/dream-replication-20261208/reality-check-dev12.json`).

| Condition | random (Brier / fixed / collat / sel/look) | fixed | uncertainty | raw_uncertainty | oracle (ceiling) |
|---|---|---|---|---|---|
| own, budget 1 | +0.146 / 0.320 / 0.092 / +0.228 | +0.135 / 0.336 / 0.074 / +0.262 | +0.136 / 0.358 / 0.080 / +0.278 | +0.137 / 0.360 / 0.104 / +0.256 | +0.192 / 0.754 / 0.156 / +0.598 |
| own, budget 2 | +0.126 / 0.344 / 0.070 / +0.137 | +0.168 / 0.422 / 0.036 / +0.193 | +0.140 / 0.416 / 0.052 / +0.182 | +0.138 / 0.364 / 0.072 / +0.146 | +0.167 / 0.440 / 0.042 / +0.199 |
| swap, budget 1 | +0.132 / 0.342 / 0.078 / +0.264 | +0.123 / 0.366 / 0.060 / +0.306 | +0.128 / 0.404 / 0.064 / +0.340 | +0.125 / 0.412 / 0.080 / +0.332 | +0.197 / 0.792 / 0.124 / +0.668 |
| swap, budget 2 | +0.129 / 0.392 / 0.058 / +0.167 | +0.166 / 0.462 / 0.038 / +0.212 | +0.137 / 0.458 / 0.056 / +0.201 | +0.146 / 0.412 / 0.050 / +0.181 | +0.171 / 0.492 / 0.044 / +0.224 |

**Paired verdict (H3 cleanly negative):**
- **Budget 1:** `uncertainty − random` Brier gain `−0.0101` (`own`) / `−0.0046` (`swap`), `0/5` positive; `uncertainty − fixed` `+0.0007` / `+0.0047` (`0/5`). `raw_uncertainty − random` `−0.0094` / `−0.0078` (`0/5`); `raw_uncertainty − fixed` `+0.0015` / `+0.0015` (`0/5`) with **adverse collateral-flip increases** (`+0.030` / `+0.020`, `1/5` seeds CI > 0). Oracle beat `uncertainty` on selective repair per look by `+0.320` (`own`) and `+0.328` (`swap`) in `5/5` seeds.
- **Budget 2 (inconclusive vs random, adverse vs fixed):** `fixed` outperformed both `uncertainty` (`dBrier = −0.0274` own / `−0.0286` swap, `0/5` positive; collateral flips `+0.016` / `+0.018`, `1/5` adverse) and `raw_uncertainty` (`dBrier = −0.0297` own [`1/5` CI < 0] / `−0.0203` swap; selective repair/look `−0.047` own [`2/5` seeds significantly worse] / `−0.031` swap; collateral flips `+0.036` / `+0.012`, `1/5` adverse).
