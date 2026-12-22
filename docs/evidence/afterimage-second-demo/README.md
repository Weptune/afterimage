# Choosing the next recording did not help. Better fitting did.

[Stopping rule, committed first](PROTOCOL.md) · [Summary](summary.json) · [Estimator comparison](estimator.json) · [Archived panel attempts](archived.json) · [Fresh panel attempts](fresh.json)

**Verdict: stop.** A second recording chosen for its expected value did no better than a random one. All three conditions of the rule failed. Development evidence on ten known MuJoCo models, 22 December 2026, CPU only, no learned model.

## Planned result

| Arm | Archived panel, noise-free | Fresh hidden physics, 5 mm noise |
|---|---:|---:|
| File physics, no recording | 80/180 (44.4%) | 319/720 (44.3%) |
| One recording | 136/180 (75.6%) | 497/720 (69.0%) |
| Plus a random second, average of four draws | 141.75/180 (78.8%) | 520/720 (72.2%) |
| **Plus a chosen second** (primary) | 130/180 (72.2%) | 522/720 (72.5%) |
| Plus the most informative second (secondary) | 137/180 (76.1%) | 510/720 (70.8%) |
| True physics | 150/180 (83.3%) | 565/720 (78.5%) |

| Condition | Needed | Observed | Met |
|---|---|---|---|
| Fresh panel, chosen minus random | At least +3 points | +0.28 | No |
| Its 95% interval | Above zero | −2.19 to +2.40 | No |
| Archived panel, chosen minus random | At least 0 | −6.53 (−11.11 to −2.22) | No |

A random second recording gave +3.19 points over one on the fresh panel (1.28 to 5.56). It gave the same +3.19 on the archived panel, where the interval includes zero (−1.25 to 9.17).

## Unplanned result: the fit was the larger problem

The earlier study blamed missing information for much of the gap between its best estimator and true physics. That was mostly wrong on this benchmark. In contact-heavy development worlds the estimator was stuck far from the recording while the true physics matched it. The new fit matches the opening of a recording first, then extends it, and adjusts every link mass, gravity and friction.

| Same single recording, same searches | Archived thorough estimator | New fit | Difference in points (95% interval) |
|---|---:|---:|---:|
| Archived panel | 106/180 | 136/180 | +16.67 (7.22 to 26.11) |
| Fresh panel | 393/720 | 497/720 | +14.44 (7.22 to 22.08) |

The new fit gained 134 fresh attempts and lost 30. It costs more time: a median of 0.20 s against 0.08 s, and 29.7 s against 1.2 s in the slowest fresh world. The new times were taken with two fits running at once. This comparison was added after the planned result was known. The fit itself was frozen before either test panel ran.

## Limits

- The ten model files are known from earlier work, and the fit was developed on other hidden draws of the same files. Unfamiliar machines are untested.
- Hidden changes are limited to mass, gravity and friction, which the new fit can represent. Unknown mechanisms such as a hidden tether are not covered.
- The menu held 32 fixed random motor sequences. A purpose-built sequence, or a case where the first recording cannot reveal the effect at all, could still reward choosing.
- Intervals resample ten models, so they are rough. Seeds and random draws are repeats, not new worlds.
- The ant remained hard to fit.

## Checks

The machine reproduced the archived counts for file physics, the thorough estimator and true physics, and 718 of 720 individual outcomes including the quick estimator. A separately written goal checker replayed all 6,359 submitted plans with no disagreements. The code hashes in the protocol still match.

## Reproduce

Run the two commands in the [protocol](PROTOCOL.md) from `sandbox/mujoco_native`, then `python second_demo_report.py` and `python second_demo_estimator.py`. It took about 85 minutes on two CPU cores.
