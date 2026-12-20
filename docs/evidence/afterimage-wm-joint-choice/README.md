# Afterimage · Joint shot supervision on layout 08

**The added choice loss failed the stability test.** It addressed a missing training comparison, but none of its three fits ever solved the full 11-shot menu at a logged evaluation. One ranking-only imagined fit solved all four situations on both unseen aim menus at update 100. Its repeat and neighboring checkpoints did worse.

[Compare shots interactively](compare.html) · [Measurements](summary.json) · [Run specification](setup.json) · [New simulator outcomes](fresh.json) · [All six histories](histories.zip)

![Stability over the final five evaluations](stability.png)

## Fixed final results

The first two score columns count situations where the chosen shot exits. The transfer columns count successful executions at three offsets per recommendation. The numbers in parentheses count situations with three successes out of three.

| Input and run | Training objective | 3 shots | 11 shots | Standard grid | Fresh menu |
|---|---|---:|---:|---:|---:|
| Imagined 1 | Ranking | 4/4 | 2/4 | 9/12 (3/4) | 6/12 (2/4) |
| Imagined 1 | Ranking + choice | 2/4 | 2/4 | 6/12 (2/4) | 6/12 (2/4) |
| Imagined 2 | Ranking | 3/4 | 4/4 | 12/12 (4/4) | 12/12 (4/4) |
| Imagined 2 | Ranking + choice | 1/4 | 2/4 | 8/12 (2/4) | 4/12 (0/4) |
| Observed | Ranking | 2/4 | 2/4 | 6/12 (2/4) | 6/12 (2/4) |
| Observed | Ranking + choice | 2/4 | 2/4 | 7/12 (2/4) | 6/12 (2/4) |

The [previous experiment](../afterimage-wm-two-push/README.md) proposed a pass if both exact menus were solved at updates 80, 85, 90, 95 and 100 and all four grid recommendations were robust at 100. **Zero of six passed.** The fresh menu was an additional check at 100 only. No best-step selection was used.

## What changed

The two positions A and B and two first pushes define four situations. The exact same three follow-up shots were evaluated during training for each, ordered −82.44, +15.03 and +90.40 mm. The simulator winners were left, center, center and right in push-major order. The [previous ranking-only joint run](../afterimage-wm-two-push/README.md) evaluated two shots per push during training. Both arms here use three to match the forward pass.

- **Ranking** compares the same shot across positions when its label flips. Four comparisons per update. The all-failure column for each push contributes zero.
- **Choice** compares the successful action with each of the two failures within the same situation. Eight comparisons per update. This includes the formerly unpenalized +90.40 mm shot after push 1 and −82.44 mm shot after push 2.
- Each term averages softplus of the losing logit minus the winning logit. The new arm adds the terms at weight 1 each before global clipping. A regression test reproduces the previous +90.40 mm failure and checks that the new loss penalizes it. We also tested gradient direction for every winner and loser.

The original model, parent weights, frozen features, FP32 rollout, home reference, 100 joint AdamW updates, 0.0001 trunk and 0.00003 head rates, zero weight decay and clip norm 1 were unchanged. Imagined mode sees the starting image and proposed actions. Observed mode sees real history through frame 6. Neither receives future simulator states. The model was reloaded and optimizer reset for each fit. Seed 1729 was reused. The two imagined runs are repeated executions of the same setup with matching initial predictions. They measure sensitivity to execution variation, without sampling new initializations or layouts.

## Stability and transfer

On the training forward pass the choice fits got all four correct at only 1 and 6 of 100 post-update evaluations in imagined mode and zero in observed mode. The imagined controls did so at 27 and 34 updates. With the full menu evaluated every five updates, the controls solved 4/4 at update 55 in run 1 and 55, 70, 85 and 100 in run 2. The all-correct 11-shot results also occurred when restricted to the other eight shots. These eight were withheld only from this local fit and appeared in parent training.

For transfer we used two shared sets of 25 nominal aims. The standard grid uses −120 through +120 mm at 10 mm intervals. Each candidate is evaluated at −5, 0 and +5 mm about its center, giving 51 distinct commands. The fresh menu shifts each nominal aim independently by up to 4 mm using seed 81371, keeps all commands in bounds, and requires every execution to be at least 0.25 mm from the earlier commands and other fresh executions. It adds 75 distinct commands. All 11 original shots and all 51 existing offsets were replayed and checked against the saved simulator labels for each situation before using the new labels.

The planner chooses the highest average sigmoid score across the three executions, with ties broken by distance to center then lower offset. Only after selection do the simulator exits score the choice. Both menus admit 12/12. For either menu, even a hindsight oracle ignoring the first push can score at most 7/12. Ignoring the starting position limits it to 6/12. The trials are correlated within four situations. The two menus probe nearby commands on one familiar layout.

### The successful replay

The [final ranking-only imagined run 2 checkpoint](../../../runs/gate-b16-joint-choice/control_imagined_2/step_100.pt) has SHA-256 `43b95d65f000a223cab61f541dcb21a49c84027dfc6a30a89210f41247ee37a3`. It is highlighted after reviewing the results. Its four decisions on each unseen menu succeeded under every tested perturbation.

| Position | First push | Grid aim | Fresh aim |
|---|---|---:|---:|
| A | 1 | −90 mm | −78.07 mm |
| A | 2 | +10 mm | +6.51 mm |
| B | 1 | +10 mm | +6.51 mm |
| B | 2 | +110 mm | +111.80 mm |

At step 95 this run had just one robust grid decision. At step 100 it still failed one three-shot decision. With only the training shots it picked +15.03 mm for push 2 at B. Adding other candidates allowed +115.28 mm to win and exit. The observed fits selected identical aims across pushes for each position on both transfer menus.

**Decision.** Preserve the checkpoint as a working replay on this scene. Keep ranking-only as the control. The equal-weight choice term hurt these imagined runs. To isolate instability, compare a reduced learning rate against the current rate from the same parent, with the same matched three-shot inputs and fixed scoring window. Diagnose the observed path separately. This experiment gives no estimate of the effect of model size and no evidence of transfer to unseen layouts.

## Verification and reproduction

The scorer recomputed both losses from saved logits, checked all 126 checkpoint hashes, and reloaded updates 50, 80, 85, 90, 95 and 100 for all six runs. It verified the original 11-shot forecasts before scoring the grid at those updates. Only the final weights were scored on the fresh menu. The interactive page compares recorded final decisions. The full regression suite passed 37 tests. Local [run files](../../../runs/gate-b16-joint-choice) are separate from the earlier fits.

Use the same project environment, B1.6 files, parent model and prior two-push setup. Choose an unused output directory. The replay and scoring commands never update weights.

```powershell
$out = 'runs/gate-b16-joint-choice-reproduction'
.\.venv\Scripts\python.exe -B -m afterimage_wm.fit_joint_choice --out $out
.\.venv\Scripts\python.exe -B -m afterimage_wm.joint_choice_replay --out $out
.\.venv\Scripts\python.exe -B -m afterimage_wm.score_joint_choice --out $out
.\.venv\Scripts\python.exe -B -m afterimage_wm.plot_joint_choice --out $out
.\.venv\Scripts\python.exe -B -m afterimage_wm.view_joint_choice --out $out
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -p 'test_gate*.py'
```
