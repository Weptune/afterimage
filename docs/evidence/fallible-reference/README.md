# Can an agent learn when its reference sensor deserves another test?

[Paper, pp. 45–48 and 57](../../../paper/main.pdf) · [Sequence of planned tests and follow-ups](../../FALLIBLE_REFERENCE_PLAN.md) · [Scores, bootstrap intervals and timing rules](summary.json)

Development experiments only. No reserved cohorts. Correct repairs pay one unit. Every inspection costs 0.03 or 0.10, including checks of a door already ruled out. All repeated tests allow at most four paid questions per episode. The primary simulations draw a fresh target uniformly every episode. They withhold the physical answer, device mode and repair result from the evaluated agent. The privileged comparison knows the device mode. Each condition uses 256 streams of 96 episodes, with matched random draws across policies. Repeated episodes within a stream share a controller memory.

## Evidence chain

1. **More plausible targets.** Keep 32 bays, repeat the recorded sign at 1, 2, 4, 8 or 16 bays and keep an unrelated duplicate. Replay the three frozen RGB networks from [visual scale](../visual-scale/README.md) on 4,096 new sign arrays per size. Table 23 uses both potential replies weighted by the true agreement rate. With 16 candidates, one perfect query achieves 12.36% near the 12.5% population limit. A 10% truthful sensor yields 1.24%. The visual part ends here.
2. **Learning agreement from plausible doors.** Five estimators learned to predict whether the next answer matches the repair outcome from summary counts. The controller that only values this episode declines to start. With a forced first check every fourth episode when otherwise stopping, four candidates yield 79.61% and 80.40% accuracy for the ordinary and reversed sensors in the last 32 episodes. With two, switching the target and complementing the honesty of each report preserves *every* adaptive candidate-only history. The paired mean stays exactly 50%. This requires equal prior weights, symmetric replies and no feedback.
3. **Testing a door whose answer is known.** A separate controller learns when to test a known non-target and how to interpret the device. The test is paid, can itself be wrong and uses the same instrument. We supply the candidate set, the control action and ordinary, inverted and stop routines. Separate finite-memory tables for each size and fee are optimized using the full three-mode training simulator. Only the agent's paid replies guide it at test time. These results do not establish that a pixel agent invented the test.
4. **Surprise and failure.** A switch from 90% to 10% truthful at episode 49 drops two-target accuracy to 16.8%, recovering to 90.2% at episode 53. Replacing the control replies with matched random bits leaves the paired mean at 50%. The constant-no device passes every control. In a fresh four-target test the learned agent earns 0.147 against 0.25 for guessing. A separate planner given two additional constant-output fault modes improves from 0.152 to 0.231 by also remembering the first paid candidate reply. Both planning horizons stop immediately at 16 targets. The learned policy earns 0.124 on the ordinary sensor and −0.056 on the constant-no sensor on these same draws.
5. **Timing.** Exchange only the learned control schedule between adjacent independent streams on the changing device. Retain the recipient's sensor, actions after the test and target generation rules. Recompute all candidate choices. Control counts match at every episode across streams. Total candidate spending may change and is charged. The 95% intervals below resample 128 intact pairs 5,000 times. At two targets and fee 0.03 the original policy solves 78.35% versus 75.89% after exchange, buying 2.58 versus 2.42 total readings. A fixed majority rule also benefits from the original timing. These intervals condition on one trained table per configuration.

| Targets | Fee | Net, own timing | Net, exchanged | Difference [95% interval] | Difference with majority vote |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | .03 | .706 | .686 | .020 [.014, .025] | .018 |
| 4 | .03 | .512 | .495 | .017 [.012, .022] | .017 |
| 8 | .03 | .245 | .230 | .016 [.011, .021] | .015 |
| 16 | .03 | .082 | .078 | .004 [.001, .007] | .004 |
| 2 | .10 | .605 | .587 | .018 [.011, .025] | .018 |
| 4 | .10 | .356 | .339 | .016 [.010, .023] | .027 |
| 8 | .10 | .127 | .127 | 0 [0, 0] | 0 |
| 16 | .10 | .063 | .063 | 0 [0, 0] | 0 |

The last two policies never investigate. The intervention can lead the learned interpretation table to rarely visited histories. The majority control uses a common rule over the last three paid control replies, stopping on ties. The observed differences support a benefit for adaptive timing within this simulation.

## Reproduce

From the project root, use Python with NumPy for the first command. Tests also require PyTorch. Figures use Matplotlib and the manuscript uses Tectonic.

```sh
python -m scripts.check_fallible
python -m unittest tests.test_fallible
python paper/make_fallible.py
python paper/build.py
```

The checker recomputes summary.json from the archive, verifies the physical meaning of purchased replies, enforces budget and receipt order, tests the two-target coupling and checks the exchanged schedules. To regenerate the experiments, run the following from a separate checkout to preserve the original evidence. The initial visual draws used CUDA. CPU generation uses a different random stream. Device differences can change individual rows. For the horizon calculation set OPENBLAS_NUM_THREADS and MKL_NUM_THREADS to 1 to limit thread overhead.

```sh
python -m scripts.fallible_learning
python -m scripts.fallible_streams
python -m scripts.trust_policy
python -m scripts.trust_evaluate
python -m scripts.stuck_reference
python -m scripts.inspection_horizon
python -m scripts.trust_rates
python -m scripts.trust_timing
python -m scripts.check_fallible --write
python -m scripts.check_fallible
```

## Reading the files

- **visual.npz** holds the target, plausible mask, choice and conditional guesses. For each size, summary.visual lists purchase rate then accuracies without a query and at agreement 1, .9, .5, .1.
- **examples.npz**, **agreement-1.pt** through **agreement-5.pt** and **estimates.npz** hold the training examples, weights, grids and losses. Calibration integrates over the binomial count of first yes replies at fixed history lengths. Each pair is mean prediction and mean squared error, in .9, .5, .1 order.
- **policy.npz** contains control decisions, repair strategies, expected rewards and learning curves. The first four tables are sizes 2, 4, 8, 16 at .03 and the next four repeat at .10. History index is the binary string of replies prefixed by a sentinel one, minus one. Age starts at 12. In summary.next_diagnostic the keys omit the sentinel. For a nonempty history the value is the first delay before another test. The empty history starts at age 12.
- **kK-cC.npz** denotes size K and cost C cents. Axes are policy, device, stream, episode and optionally purchase slot. Candidate policies are never, optimist, known, prior, five greedy and five scheduled estimators. Device order is ordinary, random, reversed, switch, stuck no, stuck yes. For stuck modes the known comparator stops.
- **outside-** adds changing Markov modes last. Policies are never, optimist, known, once, every fourth, always, learned, sham. The three ordinary device modes start equally likely and change to a different uniformly selected mode with probability 1/32 each episode.
- **observer-** holds the learned controller and two supplied five-mode planners with control-only and combined evidence. Modes are ordinary, random, reversed, stuck no, stuck yes, ordinary to reversed, ordinary to stuck no, stuck no to ordinary. **long-** stores the 24-episode approximation on these same draws. It reuses truth, coin and labels from observer.
- **rates-** sweeps .1 through .9 on new matched streams. **timing-** stores learned interpretation with own and exchanged timing, then majority with own and exchanged timing. The source is the changing device in outside.
- Receipts use 0 for no purchase, 1 + 2 × zero-based candidate + reply for ordinary checks and 33/34 for control no/yes. Strategy codes 0, 1, 2 mean ordinary, stop and inverted. Early and late accuracy use the first 16 and last 32 episodes. Unless stated otherwise, results include all episodes.
