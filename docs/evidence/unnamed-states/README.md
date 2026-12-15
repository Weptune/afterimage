# Can the cart learn when its own experiment fails?

[Paper, pages 56–60 and 72](../../../paper/main.pdf) · [Plan and follow-ups](../../UNNAMED_STATES_PLAN.md) · [All scores](summary.json) · [Preceding study](../physical-audit/README.md)

Development experiments, 15 December 2026. Reuse the 2,048 evaluation layouts of the previous physical study and its frozen visual ranking. The three previous vision fits induced the same ordering and count as one downstream system. These runs do not provide a new replication of vision. No reserved cohort was evaluated.

## Three distinct kinds of evidence

1. **First encounter.** Before seeing a malfunction, a supplied change detector using working calibration can flag an unexpected sequence of still images. On an outage starting at board 65, the rule that tests the door most likely to move raised alarms in 256/256 streams by board 91. Its healthy false alarm count was 4/256 over the whole session. Testing the likely jam missed all outages. Every fifth board used one paid push. No elapsed time, mechanism label or outcome feedback told the detector when a failure began. Its mixture does assume changes are possible.
2. **Learning a persistent pattern.** On experience that includes breakdown and recovery, three independent fits from random pushes selected three hidden states. The least mobile state tracked motor availability with 96.75% agreement in the first fit, counting every board in 256 fresh streams. Sensitivity was 93.65% and false positives 1.71%. We identified that state for evaluation after fitting. The working-only, within-stream shuffle and pooled shuffle controls selected two, five and one states respectively. Within-stream shuffling preserves differences between streams. The learner sees only rank and image change. The earlier visual system uses supervision and the repair planner uses working-only outcome calibration.
3. **Choosing an experiment.** After four still images, both fits chose to flash a previously dark lamp. Both predicted the next flash correctly 482/512 times across matched stalled motor and stale camera pairs. Repeating the latest bit did equally well. Both models would also flash from their initial prior. The stronger test below allows all three checks to depend on what the cart has seen so far.

## Does adaptation matter?

The four equally weighted conditions are working with the first or second candidate jammed, stopped motor and stale diagnostic camera. The condition stays fixed. Each active free push succeeds independently with probability .8, a visible light with .95. A stale frame hides both. Each model chooses the action maximizing one-step information about its learned state. Neither model receives the four test conditions or their probabilities. The first fit kept six states and the second kept four. There is no unique identification of physical causes.

We enumerate all eight answer paths for all 729 fixed triples and each fitted policy. After three answers the score is the expected squared error predicting an image change on a uniformly chosen fourth command, including irreducible outcome noise. Lower is better. An independent replay draws the whole sequence from the adaptive policy's marginal action distribution and uses fresh answers. It matches expected fees. Lamp reading costs common to all plans are omitted here. The last two rows use the true stationary test law and exact inference.

| Procedure | First fit | Second fit | Mean diagnostic fees |
| --- | ---: | ---: | ---: |
| Three flashes | .18127 | .16808 | .090 |
| Independent replay | .12095 | .11588 | .397 |
| Best fixed triple with fitted predictor | .09586 | .09282 | .720 |
| Adaptive fitted predictor | .08781 | .08612 | .397 |
| Best fixed triple with exact law | .09054 | .09054 | — |
| Optimal adaptive policy with exact law | .07881 | .07881 | — |

The adaptive gain is conditional on this small mixture and scoring rule. With only the motor and camera twins, the best informed fixed and adaptive risks both equal .002645. Shared power loss and stale frames are observationally identical. On shared power loss alone the first learned fit scores .000293 versus .000271 for its best fixed triple. The agent did not invent the flash or push primitive. We supplied the action menu, rank, registered pixel comparison, candidate model family, information objective and evaluation. We added the freely chosen sequence test after observing the initial lamp preference.

## Real cost of caution

The fixed outage lasts through boards 65–128. Lamps reverse at 97 and stay reversed. Each command costs .24 per push and .03 per lamp. Deferral earns .70, correct repair 1 and wrong repair 0. In the gate cohort (seed 17672), adding a designed pause and retest rule improves mean reward from .662 to .737 for the fixed outage but reduces it from .853 to .802 with working equipment and stable lamps. It skips 43.59% of boards after restart.

A separate matched comparison (seed 17527) transfers learned states to repair actions using the working calibration anchors. Outage reward rises from .672 for working-only training to .761 on mixed experience with three states. The paired difference is .0892 [.0866, .0918] with 5,000 bootstrap resamples of streams conditional on the fit. The supplied restart model scores .780. The first three-state model avoids wrong repairs on the outage challenge, defers on 49.07% of all boards and skips 35.14% after recovery. On healthy equipment with changing lamps it scores .778 against .805 for working-only training. A two-state model forced on mixed data and both shuffled controls always defer. The displayed echo can hide a reversed lamp interpretation indefinitely.

## Reproduce from the repository root

The scorer needs only NumPy, local scripts and the archived files. It checks predictions, working rates, first alarms, action receipts, costs, held-out likelihoods, model selection, light and motion outcomes, paired contrasts, all action branches and both exact limits. The training and evaluation scripts use NumPy. Use one BLAS thread for the small matrix products. Figures require Matplotlib. Building the single paper requires Tectonic.

```sh
python -m scripts.check_unnamed
python -m unittest tests.test_unnamed
```

To regenerate the experiment in a separate checkout use the existing [visual data](../visual-diagnostic/) and [physical calibration](../physical-audit/). The following overwrites the development files here. Check the regenerated results against the saved summary before replacing it. The scorer writes a new summary only when invoked with --write.

```sh
python -m scripts.unnamed_fit
python -m scripts.unnamed_repeat
python -m scripts.first_encounter
python -m scripts.unnamed_policy
python -m scripts.unnamed_gate
python -m scripts.unnamed_light
python -m scripts.unnamed_sequence
python -m scripts.check_unnamed
python paper/make_unnamed.py
python paper/build.py
```

## File map

- observations, repeat-1, repeat-2 and pooled contain training and validation logs. Codes equal twice the zero-based action plus a change bit. The first 256 streams train, the last 128 validate. Each has 192 boards. audit-only contains hidden variables for retrospective checks. uniform-test contains fresh random actions.
- fit-* contains the fitted initial distributions, transition matrices, movement rates, training curves for each start, validation losses per stream and selected size. Seeds 17000–17002 vary experience, keeping initialization schemes fixed.
- encounter records all audit predictions and first alarms. A first alarm of 193 denotes no alarm within the session. gate contains the pause histories and action receipts for four response rules.
- streams and decisions-* use the [earlier five-field receipt format](../physical-audit/README.md). The last three conditions are a fixed outage, random failure and restart, and the frozen after-frame twin. The earlier analysis scripts' names for these slots do not apply.
- light-data-* contains both training menus and diagnostic truth for checks. Only the mixed or push codes enter learning. light-test stores the matched images by board index, true response bits and predicted probabilities for each fifth action. Its rows are motor failure, stale frame, four forced slips and loss of power. The selected lamp is the first unqueried door in rank order.
- sequence-* records command paths in lexicographic order of fixed triples followed by the adaptive tree, then lexicographic response bits, condition probabilities, forecasts and expected losses. The fifth condition is shared power loss and is excluded from the four-condition mean. summary.json uses zero-based rank indices. Paper figures use one-based ranks.
