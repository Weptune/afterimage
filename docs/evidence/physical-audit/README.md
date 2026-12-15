# When every lamp can lie, try moving a door

[Manuscript pages 52–55 and 66](../../../paper/main.pdf) · [Plans and changes](../../PHYSICAL_AUDIT_PLAN.md) · [Reconstructed metrics](summary.json) · [Earlier lamp experiment](../visual-diagnostic/README.md)

Development simulations. The three frozen visual fits give identical orders, lamp decisions and recommendations on all 2,048 new layouts. They count as one downstream policy. We pair each lamp world with its indistinguishable opposite. Neither the true repair nor the current regime is supplied during evaluation. If a comparison is bought, the simulator returns the panel image after a push. A movement detector compares registered pixels. The intervention is a discrete slide and reset with no lighting or camera noise.

## When is a push worth buying?

A jammed door stays still. A free door slides with probability .8. The first planner learns the likelihood of image change by physical choice and the chance that the sign of the lamp recommendation changes from one board to the next. We use repair outcomes and uniform pushes during calibration only. The planner and action menu are designed. Lamp checks cost .03 each, a push costs .24 in the main comparison, deferring earns .70, and repairs pay 1 or 0. Pushed, correct, wrong and deferred fractions use all boards.

- Each evaluation block has 256 streams of 192 boards. With a 1/64 chance of changing the lamp regime, the basic 64-board planner solves 95.15% with 20.03% pushes. The one-board planner always defers. The 8-board and 64-board planners have very similar net reward. See Table 27 for controls.
- Exchanging complete command schedules across adjacent streams preserves the push count and choice of rank at each step across streams. The recipient reads its own results. Net reward falls from .806 to .770. The paired gain is .0352 [.0308, .0397] with 5,000 bootstrap resamples of whole pairs. Every physical purchase is paid. Identical-image episodes remain paired until a push reveals movement.
- With the motor always disabled but incorrectly assumed to work, the first planner earns .314. If the display reports what the lamps predict, every physical observation and decision is identical to the consistently healthy lamp case. Independent evidence is an assumption with a testable consequence here.

![The first push on paired boards](../../../paper/figures/physical_twins.png)

## A door that cannot be the target

The session planner is explicitly allowed to consider a dead motor or a fresh independent lamp regime on every board. Neither possibility was in the basic model. After four still images it tries a door the vision system excluded. Ten new calibration fits reproduce the fifth choice of an excluded door. Removing the six excluded doors during planning delays the first decision to stop testing until after six or seven pushes. The time saved is small.

We changed only movement on board 5, with a working motor and correct lamp interpretation thereafter. If still, the estimated probability of a permanently dead motor reaches 91.62% and the session planner defers for all 187 subsequent boards, even though the motor has recovered. If the panel slides, it assigns zero probability to permanent failure and solves 99.87% of subsequent boards. The strong effect depends on the assumption that the motor state cannot change.

![Five attempts on successive boards](../../../paper/figures/physical_fifth.png)

## Changing motor health

A further planner permits failure and recovery. The fixed stress stops the motor on board 65, reverses lamp reliability on 97 and restores the motor on 129. The earlier session planner errs on 99.22% of boards 97–128. The restart planner defers on 100% of them. After the motor returns it defers on 14.99% and is wrong on .40%. These evaluations reuse the layout pool with new streams. Means below include all costs.

| Net reward, final streams | Basic | Session | Session, candidates only | Restart | Restart, candidates only |
| --- | ---: | ---: | ---: | ---: | ---: |
| Working motor, switching lamps | .809 | .807 | .804 | .792 | .799 |
| Permanent motor failure | .340 | .690 | .688 | .664 | .657 |
| Fixed outage and hidden reversal | .665 | .677 | .669 | .782 | .787 |
| Independently switching actuator and lamps | .744 | .738 | .736 | .746 | .753 |
| Display follows lamps | .367 | .367 | .369 | .360 | .370 |

On the fixed outage, the restart planner improves over the session planner by .105 [.103, .108]. Under randomly changing motor health the difference is .0085 [−.0023, .0202]. Forbidding excluded pushes sometimes improves the approximate planner, including on this cycling test. We make no claim of optimal search. These are exploratory results conditional on fitted models, action costs, state assumptions and the layout pool.

![Correct, deferred and wrong repairs during the outage](../../../paper/figures/physical_outage.png)

## Reproduction

From the repository root with NumPy and assertions enabled, run the first command to reconstruct the archive without Torch. The tests and full regeneration use PyTorch. The figures require Matplotlib and the paper uses Tectonic.

```sh
python -m scripts.check_physical_audit
python -m unittest tests.test_physical_audit
python paper/make_physical.py
python paper/build.py
```

For regeneration use a separate checkout to preserve the archive. Set OPENBLAS_NUM_THREADS and MKL_NUM_THREADS to 1 to limit overhead. Keep the prior visual-diagnostic evidence including the three frozen colour-preserving networks.

```sh
python -m scripts.physical_boards
python -m scripts.physical_policy
python -m scripts.physical_monitor
python -m scripts.physical_reset
python -m scripts.check_physical_audit --write
python -m scripts.check_physical_audit
```

## Archive guide

- **boards.npz** holds the 2,048 starting images, every latent case and the frozen lamp actions. Exclusive OR of a case index with 28 gives the opposite target and identical light. **vision-1/2/3** store the visual forecasts and orders. **fit** contains calibration receipts, motion likelihoods and estimated switch probability.
- **streams** contains the draw shared by all four prices. **price-3/12/24/40** store primary actions ordered by condition, policy, stream, board, field. Mode and policy names are defined in scripts/physical_policy.py. A drive draw below 8 moves a free door, below 4 on the weaker motor. A stalled motor overrides this. The echo control displays what would happen if the lamp recommendation were correct.
- Five action fields record command, pushed door, movement, chosen repair and number of lamp reads. Door indices are zero-based. 255 means absent or deferred. Command 0 defers, 1 uses a physical test without lamps, 2 uses lamps alone and 3–10 add a push of rank 0–7 after the lamps. Rank 0 is the recommendation, rank 1 the alternative, and the other six are excluded doors.
- **monitor-14742** and **monitor-14822** compare basic and session models on original and fresh streams. **silent** records ten calibration refits and the corresponding plans on still images. **reset** uses stream seed 14992 and a second draw 14993 for cycling motor availability. It contains the five models in the table order and the two fifth-push branches. The monitor and reset conditions start with normal, inverted, abrupt reversal, switching, independent, weak, stuck and echo. The ninth is the fixed outage. Reset adds the cycling condition.
- **summary.json** includes per-price results, paired intervals, episode time courses and all-board, final 64 and hidden-reversal slices of the monitor comparisons. Conditional accuracy is null when every decision is deferred. Prior values are recorded before the current board.
