# Can an agent design a test from pictures?

[Manuscript pages 49–51 and 65](../../../paper/main.pdf) · [Sequence of development decisions](../../VISUAL_DIAGNOSTIC_PLAN.md) · [Visual predictions](summary.json) · [Joint outcome results](joint-summary.json)

## What changed

The [previous task](../fallible-reference/README.md) supplied the candidates, a control action and three interpretation routines. Here the agent sees a 36 × 36 RGB board. It can illuminate any unlit door or choose a repair, up to four purchases priced at .03 each. Door positions and the red and green lamp templates are supplied. The learning targets are the repair index and hidden lamp colours. There is no fault label, useful-action label, membership mask, demonstration or test-time feedback. The final method uses additional full-outcome examples, a designed sorting procedure and a supplied search. This is a development experiment in a small fixed renderer.

The record matches two signs. One matching door needs repair. A fair switch reverses all answers. Of six nonmatches, two each have blue, orange or purple frames. With probability .4 a uniformly chosen colour also flips both of its nonmatches. Matching doors have independent trim and are exempt from this second fault. Each board resets the experiment. The two layout sets use the same held-out glyph library and independent layout seeds 9301 and 9755.

## Results and diagnostic controls

- Each layout has 16 cases within the training law and 16 stress cases. The results weight no local fault by .6 and each single-group fault by .4/3. The layout is the sampling unit. All three fits in a family share test layouts.
- The first three visual fits solve 92.25%, 90.10% and 89.14% with a budget of four. They begin with nonmatching doors 88.28% of the time on average. Restricting them to just the two matching doors gives 50%. Four random positions give 80.98%. In matched pairs where they obtained two different control colours before the final step, changing the second control to disagree led to testing the third colour in 883 of 1,755 eligible comparisons pooled over models, versus zero on agreement.
- Comparing pairs of doors gives 87.88% on average. Also retaining coarse image bands gives 86.98%. In the first such run the agent buys two controls from the same group on every board. The frozen models can still predict that those readings will be identical. Changing one imagined lamp from red to green changes predicted green probability at its partner by over .999 on average, against about .48 for other nonmatching groups.
- We order doors by predicted repair probability, resolving ties using the absolute predicted dependence on each previously placed door, most recent first. Both keys are rounded to the nearest half. Position breaks remaining ties. On 8,192 additional training boards, record the frequencies of the full eight-lamp pattern and target in this order. Search this single distribution after each paid observation. The order control removes the dependence term, preserving the training data, initial forecast and search.
- On the fresh 256 layouts, the order control gets 92.12%. With dependence, each of the three fits solves all 4,096 in-family cases. Gain 7.88 percentage points [7.56, 8.22] from 5,000 paired resamples of complete layouts after averaging fits. On the original layouts shuffling trim among nonmatches leaves physical faults unchanged and drops performance from 100% to 91.88%. The ordering advantage disappears. Interestingly, repainting improves the direct coarse-colour models by 4.83 points because they can accidentally buy independent evidence.
- On fresh layouts each fit stops after three inspections in all 1,024 all-clear histories. Inducing a fault in the second control's colour produces a third-colour inspection in all 1,024 matched branches. The agent then repairs correctly. Replaying a schedule from an independent case on the same board yields 90.22%, preserving the full distribution of inspection counts. Inspecting one match and all three groups always also solves every in-family case. It costs .120 against .098 for adaptive checking.
- With two or three local groups flipped each model gets all 4,096 fresh stress cases wrong and assigns probability one to the incorrect repair. Pair each case with its target exchanged, main switch reversed and all local group statuses complemented. All eight lamp states and every possible observed image remain identical. The agent cannot detect this shift without new information or prior assumptions.

![The pixel board and a learned dependence matrix](../../../paper/figures/diagnostic_map.png)
![Two outcomes of the same first checks](../../../paper/figures/diagnostic_trace.png)

## Reproduction

Run from the project root with NumPy for both scoring commands, PyTorch for tests and regeneration, Matplotlib for figures and Tectonic for the paper. Use ordinary Python with assertions enabled.

```sh
python -m scripts.check_visual_diagnostic
python -m scripts.check_diagnostic_joint
python -m unittest tests.test_visual_diagnostic
python paper/make_diagnostic.py
python paper/build.py
```

The first scorer recovers visual matches, checks purchase order, shared prefixes, crossed schedules and opposite targets. The second reconstructs the empirical frequencies, validates the learned test orders and replays every final schedule with an independent recursive planner using counts of compatible training examples.

For a full regeneration use a separate checkout to protect the reference evidence. The original training used PyTorch 2.6 on an RTX 3050. Training draws are matched by seed within device. Different devices and floating-point kernels may change the resulting policies. CPU search can take several minutes. Limiting OpenBLAS and MKL to one thread avoids oversubscription.

```sh
python -m scripts.visual_diagnostic
python -m scripts.visual_diagnostic --pair
python -m scripts.visual_diagnostic --skip
python -m scripts.diagnostic_search
python -m scripts.check_visual_diagnostic --write
python -m scripts.diagnostic_joint
python -m scripts.check_diagnostic_joint --write
```

## Archive

- **boards.npz**, **fresh.npz** and **paint.npz** contain the starting images and layout information. The painted version uses the original physical responses. The case axes cross target, switch and mask in that order. Masks 0, 1, 2, 4 are within the training law, followed by 7, 6, 5, 3. Exclusive OR with 28 maps each case index to its indistinguishable opposite.
- **model-** and **loss-** files store nine fits and their learning curves. Unprefixed numbers indicate pooled models, pair indicates pairwise comparisons and skip adds coarse RGB differences.
- **run-** and **paint-skip-** archives have query, guess and confidence arrays by policy, layout and case, plus the step axis for queries. Indices 0–4 are inspection budgets. Rows 5 and 6 in direct runs use four random queries and both matching doors. Door identifiers are zero-based, 8 is stop. The replay array crosses the schedule donor and recipient indices within layout. No responses from the donor are supplied.
- **joint-training.npz** stores the additional training boards and outcomes. **fit-** records their learned order and frequency table. **effects-** stores the frozen predictions on the evaluation layouts. **joint-** runs use a final 1 for dependence ordering and 0 for the position control. Rows 5 and 6 here use the first four positions and the top two initial ranks. These rows are separate controls from the direct runs.
- Aggregate arrays contain the mean and bootstrap endpoints by accuracy, net reward, advantage over independent schedules, and net gain over the two-inspection budget. Linked order gains use paired differences. All intervals condition on the fitted models.
