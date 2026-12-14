# Predictions written before running (14 December 2026)

Times are the container clock (UTC+05:30). Each prediction section was saved before the log files of the runs it predicts were created. Run start times come from those files' creation times. The clock times in earlier drafts of this file were estimates and are replaced here.

## Which supervised facts make the latch label learnable?

The safe bay is fault XOR [recorder colour == current left colour]. Read this as a function of three facts, each learned by its own head or not. The "leap" of Abbe, Boix-Adserà and Misiakiewicz (2023) counts how many new relevant variables gradient descent must pick up at once. With no first-order correlation to exploit, that cost grows steeply with the leap.

Facts already learned through their own heads, and the leap that remains for the safe-bay head:

| Heads besides safe bay and lamp | Remaining leap | Prediction at 3,000 updates | Status |
|---|---:|---|---|
| none (not run; equals the fault-head run with the fault head removed) | 3 | fail | |
| fault | 2 (recorder, left colour) | fail | observed: 50% in 3 seeds |
| fault + recorder | 1 (left colour) | succeed | observed: 100% in 1 seed |
| fault + left colour | 1 (recorder) | succeed | observed: 100% in 1 seed |
| fault + recorder + left colour | 0 | succeed | observed: 100% in 3 seeds |
| recorder only (no fault head) | 2 (fault, left colour) | **fail** | confirmed: 50.0%, 0/192 groups |
| recorder + left colour (no fault head) | 1 (fault) | **succeed** | confirmed: 100.0%, 192/192 groups, 384/384 + 384/384 reversals |

The two new runs are the test. Recorder-only predicts a failure; recorder + left colour predicts a success. They differ from the observed runs only in which heads are present. A failure counts as below 60% safe choice on the 768 development episodes; a success counts as above 95%.

The rows marked "observed" were seen before this table was written, so they motivate the explanation rather than test it.

## Outcome (no-fault runs started 03:52 and 04:00)

Both predictions held (one seed each). Without a fault head, supervising the recorder colour alone left the label unlearnable (50.0%). Supervising both colours made it learnable (100%). The fault fact never received its own head in that run.

## Curriculum with the decision label only (written before the runs started at 04:12)

`scripts/latch_curriculum.py`, seed 1729, 6,000 updates of 8 episodes, safe-bay head only (no component, lamp or fault labels).

- **easy_fault** (no swap): the label depends on the fault side alone, a leap of 1. Prediction: learned (training accuracy above 95% within the 1,500-update stage).
- **easy_compare** (fault always left): the label is whether the recorder's door is the one now on the left. That is a same/different comparison of two colours seen at different times, which has no first-order correlation with either colour: a leap of 2. Prediction under the leap rule: not learned within 1,500 updates (training accuracy below 60%).
- **full schedule** (control): leap 3. Prediction: not learned (development safe choice below 60%).
- **staged schedule** (easy_fault, then easy_compare, then full): if easy_compare is not learned, the full stage still has a leap of 2 left. Prediction: development safe choice below 60%, with the easy_fault subset of development cases above 95%.

A success of the staged schedule would contradict the leap rule as stated here. It would mean the Transformer's attention gives same/different comparisons a shortcut that the rule does not count.

### Outcome

- **easy_fault:** learned (training accuracy 100% over the last 300 updates of the stage). As predicted.
- **easy_compare:** not learned (50%). As predicted.
- **full control:** development 50.0%. As predicted.
- **staged:** development 50.0%. As predicted.
- **Wrong part of the prediction:** I expected the staged model to keep the easy_fault cases above 95%. It did not. After the comparison stage it answered "right" for every development episode, so the easy_fault cases are also at 50%. The fault skill it had learned was lost.

## A comparison primitive plus a mixed curriculum (written before the runs started at 04:55)

`--compare 8` adds eight learned comparisons to the safe-bay head: the cosine similarity between projections of the final state and of each earlier visible state, with its maximum and mean over time. This is an architectural prior and uses no extra labels. With it, "is the door now on the left the one the recorder showed?" can become a single feature. Without the easy_compare episodes, that feature still has no first-order correlation with the full label, because it only matters jointly with the fault side.

The mixed schedule draws every batch from easy_fault, easy_compare or full with probabilities 0.4, 0.3, 0.3. Predictions (seed 1729, 6,000 updates, development layouts):

| Run | Prediction | Reason |
|---|---|---|
| mixed, comparisons | **succeed** (> 95%) | easy_fault teaches the fault side (leap 1). easy_compare teaches the comparison feature (leap 1 given the prior). Full then needs only the XOR of two learned features. |
| mixed, no comparisons | **fail** (< 60%) | the comparison remains a leap of 2, as in the staged run |
| full only, comparisons | **fail** (< 60%) | no episodes give first-order signal to the comparison or the fault |

### Interim observation, comparison runs (before they finished)

With no comparison prior, the mixed schedule is learning the easy_compare episodes: 82% training accuracy by update 2,100, and 77% on full episodes by update 3,300. That contradicts my prediction for this row. Under the mixed distribution, the label is correlated with the fault side (−0.4) and with "recorder door = door now on the left" (+0.3), but not with either door alone (0.0). The comparison itself therefore still needs two colour variables at once. One explanation is that same/different is easier for this Transformer than the leap count suggests, and that the staged run failed because of the state the first stage left it in. A test: easy_compare episodes only, from scratch, 3,000 updates. That run comes next. I make no prediction for it.

### Outcome of the comparison-prior runs

| Run | Prediction | Development safe choice | Verdict |
|---|---|---:|---|
| mixed, comparisons | succeed (> 95%) | 85.4% | wrong |
| mixed, no comparisons | fail (< 60%) | 85.4% | wrong |
| full only, comparisons | fail (< 60%) | 50.0% | right |
| easy_compare only, from scratch (no prediction) | none | 49.7% | not applicable |

The two mixed runs end with different weights but make the same choices on every development episode:
- They are right on all 384 no-swap episodes.
- On swap episodes, they are right in every episode of a layout or wrong in every episode of it.
- The 14 layouts they get wrong are exactly those whose two doors are red-dominant and green-dominant: 14 of 14 such layouts are wrong, and 34 of 34 layouts with a blue-dominant door are right.

So the mixture taught a colour-specific shortcut for "swapped", not a general same/different comparison. The comparison prior was not used. Comparisons alone, without easy episodes, are not learned from scratch in 3,000 updates.

The leap rule predicted the label-only, staged and full-schedule failures. It did not predict that a mixture of easy and full episodes would produce a partial, colour-keyed solution. The rule counted variables, but the network found a cheaper feature that is right for two of the three colour pairs.
