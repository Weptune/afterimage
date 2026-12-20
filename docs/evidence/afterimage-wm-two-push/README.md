# Afterimage · Two pushes on layout 08

**The model can solve all four situations in imagined mode, but it does not keep the solution reliably.** With both pushes in every optimizer update, the model solved the shared three-shot task at 6 of 21 snapshots. It solved the 11-shot task at 3 of 21. No other run reached four on either shared menu at a logged snapshot. The last joint imagined checkpoint solved three of four on the 11-shot menu and three of four robustly on new aims.

[Open the interactive shot comparison](shots.html) · [All measurements](summary.json) · [Setup](setup.json) · [Eight training histories](histories.zip)

In the viewer select **Imagined → Both together → 11 shots → update 75**. At A, changing only the planned first push moves the pick from −77.1 to +15.0 mm. At B it moves from +5.4 to +115.3 mm. All four exit. Compare update 100 to see where the decision breaks. The viewer defaults to the final update and plays back recorded predictions. Only midpoint and final weights were saved. No inference or physics runs in the viewer.

![Shared three-shot decisions by exposure](two_push.png)

## What counted as learning

We used the [single-pair](../afterimage-wm-gradient-audit/README.md) layout and first push. The second push acts on the same two starting positions A and B. Independent fits see either a starting image and planned commands (imagined) or the sequence through frame 6 with the first push executed (observed). All scores below concern the same four training situations.

| First push | A winning aim | B winning aim | Two aims used in local training |
|---|---:|---:|---|
| 1 | −82.44 mm | +15.03 mm | −82.44 and +15.03 mm |
| 2 | +15.03 mm | +90.40 mm | +15.03 and +90.40 mm |

On the **shared three-shot menu** the winners are unique. A policy ignoring either the push or the starting position can score at most 2/4. Separate two-shot menus leak the identity of the push. Always preferring lower offsets at A and higher ones at B can score 4/4 there. The alternating observed model sustained four correct binary choices for 101 consecutive evaluations and never solved the shared menu at the recorded checks.

Each training example here is one matched set of two positions and two shots. Each comparison rewards a shot scoring higher in the position where it works. The loss never directly compares shots within the same position or the same shot across pushes. Every update was checked on the two restricted menus. All 11 actions were also scored every 10 examples, including the three common actions and the remaining eight as separate subsets. These eight appeared during parent training. Success on them tests transfer within this fit only. Tied winners must all succeed.

## Did training the second push erase the first?

Each pair below gives successes out of two for **push 1 / push 2** on the common menu. All runs started at 1 / 1. Midpoint is the switch for sequential training. The last columns give final results on the wider menus.

| Training order | Mode | Midpoint | End | 11 shots | 8 remaining | New aims with jitter |
|---|---|---|---|---:|---:|---:|
| 1 then 2 | Imagined | 2 / 0 | 0 / 2 | 2/4 | 2/4 | 6/12 |
| 1 then 2 | Observed | 2 / 0 | 0 / 2 | 2/4 | 2/4 | 6/12 |
| 2 then 1 | Imagined | 0 / 1 | 1 / 0 | 1/4 | 2/4 | 3/12 |
| 2 then 1 | Observed | 0 / 2 | 2 / 0 | 2/4 | 2/4 | 6/12 |
| Alternating | Imagined | 0 / 1 | 0 / 1 | 3/4 | 3/4 | 3/12 |
| Alternating | Observed | 1 / 1 | 1 / 1 | 2/4 | 2/4 | 6/12 |
| Joint | Imagined | 2 / 1 | 0 / 2 | 3/4 | 3/4 | 9/12 |
| Joint | Observed | 2 / 0 | 1 / 1 | 2/4 | 2/4 | 5/12 |

Both 1-then-2 runs went from 2 / 0 at update 100 to 0 / 2 at 110 and ended at 0 / 2. The first miss on push 1's restricted menu came after two further updates imagined and seven observed. The reverse observed fit lost push 2 and acquired push 1. The reverse imagined model had solved push 2 at updates 60 through 90 but was already missing one at 100. We count three clear cases of forgetting among the four sequential runs. The before/after measurements establish behavioral loss, without identifying a unique mechanism or ruling out ordinary instability with continued training.

### Evidence for a useful push-dependent decision

Joint imagined scored 4/4 on the shared menu at updates **20, 25, 30, 35, 75 and 80**. It got 4/4 on all 11 at **35, 75 and 80**. At 75 it also got 4/4 after removing the three local training actions. These were observations during fitting. We did not choose the best step for final scoring. The 21 snapshots include initialization and are highly correlated.

The grid uses 25 nominal aims and three perturbations per aim (−5, 0, +5 mm), sharing endpoints for 51 distinct offsets. Each differs from the 11 original shots. We maximize mean sigmoid score with the existing planner tie-break, then look up actual exits from the saved simulator replay. The 12 outcomes are four decisions with three perturbations each.

| Situation | Fully successful nominal aims at 10 mm spacing | Final joint imagined pick | Exits |
|---|---|---:|---:|
| 1 · A | −110 through −60 mm | +90 mm | 0/3 |
| 1 · B | −20 through +50 mm | +50 mm | 3/3 |
| 2 · A | −30 through +30 mm | +10 mm | 3/3 |
| 2 · B | +60 through +120 mm | +110 mm | 3/3 |

Even an oracle told A or B but forced to use the same aim across pushes can obtain at most **7/12** on this grid. An oracle knowing only which push can obtain 6/12. To reproduce these bounds, sum the simulator successes at each nominal aim over the hidden factor and three perturbations, maximize over aim separately for each visible value, and sum the two maxima. With both factors available the optimum is 12/12. The joint imagined score of 9/12 demonstrates a useful response to both factors here. It does not establish generalization or a statistically reliable improvement.

### What failed at the end

All four supervised rankings were correct at the final joint imagined update. The shared +15 mm shot correctly switched its preferred position, favoring B by 11.10 logit units on push 1 and A by 10.96 on push 2. Even the four restricted action decisions were correct.

Yet the +90 mm shot only appeared in local training for push 2. On push 1 it fails at both positions. At A it scored **7.63** against **3.83** for the correct −82 mm shot. At B it scored **7.45** against **6.83** for the correct +15 mm shot. Both failures are compatible with excellent supervised rankings. On the 11-shot menu a different successful aim at B rescued that decision. This is a concrete gap between the loss and the planner.

In joint observed mode the final grid picks were −40 and +20 mm for A and B regardless of push. For the +15 mm shot, changing only the push changed private memory at the cut by RMS 0.00033 at A and 0.00062 at B. Changing the starting position at fixed push yielded about 0.403. Predicted terminal features changed by RMS 0.000026 and 0.153 under a push change, versus actual changes of 0.411 and 0.456. The exit logit changed by only 0.000007 and 0.014. The final imagined run's corresponding logit changes were 10.94 and 11.12. Distances alone cannot tell us which path carried the information or whether it was physically accurate.

## Decision for the demo

Keep the architecture for one more controlled test. In imagined mode, train both pushes together on the complete three-shot menu for all four situations. Compare the current ranking objective with the same objective plus a within-situation loss that ranks each winning shot above both failures. Keep all inputs, shots and optimizer settings identical between arms. For a genuinely untouched aim test, reserve the 25-aim grid for scoring. Use the observed path as a separate check.

Save weights at each evaluation. A proposed local success criterion is 4/4 on both common and 11-shot menus for the final five evaluations and four robustly successful grid choices at the end. Repeat from independent runs, then try the eight layouts and unseen scenes. If control of the three shots succeeds but unseen aims fail, expand coverage of nearby actions. If observed mode alone fails, test how the push enters memory. Rent compute for replicated scale comparisons once the small model can keep the decision or once a controlled size increase demonstrably improves it. This experiment varied no model sizes.

## Controls and reproduction

All eight fits start from independent copies of the same [ranked epoch 40 model](../afterimage-wm-gate-b16-eight-ranked/README.md). They retain its architecture, frozen visual features, FP32 rollout, home reference, ranking-only loss, seed 1729, AdamW trunk/head rates 0.0001 and 0.00003, zero decay and global clipping at 1. Optimizer state starts fresh per fit and persists through switches. Sequential and alternating schedules use 200 updates. Joint accumulates the mean gradient of both losses before clipping, for 100 updates. This matches examples per push, while changing batch construction and optimizer step count together.

One layout, one configured seed and one run per condition limit the conclusion. Initial scores matched. The forward trajectories diverged numerically from the earlier isolated fit after one update despite the same starting logits. At update 100 the observed fit scored 1/2 on push 1's full 11 shots versus 2/2 previously. Both scored 2/2 on the restricted pair. Training is sensitive to small differences.

Use the local B1.6 features, simulator replay, ranked checkpoint and isolated fit metadata. Use a fresh output folder. The scorer checks all 16 weight hashes and matches their 11-shot forecasts to the training logs. The figure's horizontal axis counts matched sets, so joint update 75 appears at 150. The [local weights and logs](../../../runs/gate-b16-two-push) remain separate from the parent checkpoint.

```powershell
$out = 'runs/gate-b16-two-push-reproduction'
.\.venv\Scripts\python.exe -B -m afterimage_wm.two_push --out $out
.\.venv\Scripts\python.exe -B -m afterimage_wm.joint_two_push --out $out
.\.venv\Scripts\python.exe -B -m afterimage_wm.score_two_push --out $out
.\.venv\Scripts\python.exe -B -m afterimage_wm.plot_two_push --out $out
.\.venv\Scripts\python.exe -B -m afterimage_wm.view_two_push --out $out
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -p 'test_gate*.py'
```
