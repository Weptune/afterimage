# Which remembered door should a world model update?

Development evidence, 13 December 2026. Nothing here is locked. The locked junction study remains the paper's confirmatory result.

## The task in one paragraph

The camera sees door A in one bay, turns 90°, and sees door B in the other bay. Then vision goes dark. While it is dark, the doors may exchange bays, the door that will be seen next may open or shut, and both signs may be repainted and shifted. One frame of the second bay follows, and then vision goes dark again. The camera either turns back to the first bay (hidden query) or turns halfway and returns (visible query). The target is the clean future frame at the end of the query. To predict the hidden bay, the model must decide which door it glimpsed, and only the sign can tell it that. It must also recall the other door's earlier state. The learner receives RGB frames only where the sensor is on, plus actions and the sensor flag. Door IDs, masks, statuses and poses stay on the scorer side.

![Sign-swap pair](pair_sign_swap.png)

In this pair, history, actions, camera pose and the seen status are pixel-identical. Only 30 sign pixels in the glimpse differ. That flips which door is hidden and changes 495 target pixels. In the [history-flip pair](pair_history_flip.png), every input from darkness onward is identical. Only A's earlier status changes (450 door pixels in the first view), and that flips the hidden answer.

## Design

`afterimage/door_sequences.py` renders a consistent 12 × 12 raycast room with two perpendicular bays (E/N or E/S, either order). It uses world-space sign billboards painted exactly like `painted_route.paint`. Clips have 16 actions, equal to the context window. Timing varies by scene: 0–2 visible waits, 1–3 dark frames before the glimpse, and 0–2 forward steps in the dark, which change the sign's scale at return. Every scene crosses 4 earlier status pairs × swap × visible change × 4 appearance arms, giving 64 episodes with two query forks each. The arms are stable, repainted (the same new color and shift for both signs), partly covered (repainted, with 32% of the glimpsed sign hidden) and fully hidden (the glimpsed sign entirely covered: an ambiguity and leak control). Answers are balanced. The seen status is independent of which door returned. Actions are identical across all 64 cases of a scene.

A case is **divergent** when the wrong assignment predicts the other hidden status (A and B had different earlier states). On convergent cases, either assignment gives the same status. Only the sign pixels in the target differ.

## Units and seed ranges

| Use | Scenes | Stripe patterns |
|---|---|---|
| Training stream | 6,100,000 + 6 × update + slot (36,000 scenes for 6,000 updates) | 84 training patterns |
| Development scoring | 6,200,000–6,200,215 (216 scenes, balanced over 18 timing cells × 4 layouts × 3) | 42 held-out patterns |
| Reserved, untouched | 6,300,000 onward, for a later locked evaluation | — |

The resampling unit is a scene. Development scoring has 13,824 episodes and 27,648 query clips.

## Controls (before training)

All intended pixel equalities were asserted for 6,912 history-flip pairs and 6,912 sign-swap pairs (3,456 divergent), and every assertion passed. `control_summary.json` holds the full table, and `control_rows.csv.gz` and `pair_rows.csv.gz` hold every row.

| Partly covered arm | Visible | Hidden | Hidden, divergent | …and swapped | Joint, divergent |
|---|---:|---:|---:|---:|---:|
| Last frame only | 100% | 50.0% | 50.0% | 50.0% | 50.0% |
| History only | 50.0% | 75.0% | 50.0% | 0.0% | 25.0% |
| Bay rule (assume no swap) | 100% | 75.0% | 50.0% | 0.0% | 50.0% |
| Mean color | 100% | 75.3% | 50.7% | 49.5% | 50.7% |
| Stripe alignment (descriptor) | 100% | 98.3% | 96.5% | 97.2% | 96.5% |
| Supervised stripe matcher, 5 fits | 100% | 98.4% | 96.8% | 98.0% | 96.8% |
| Ideal-observer oracle | 100% | 99.5% | 99.1% | 99.5% | 99.1% |

The oracle decodes both earlier stripe patterns from pixels. It reads the glimpsed stripes at the dead-reckoned pose and tests every allowed phase shift. It abstains, scored 0.5 when divergent, on the 1.85% of partly covered cases where both patterns fit, and on every fully hidden case. On divergent pairs, last-frame rules fail every history-flip pair. History, bay and color rules fail every repainted sign-swap pair. With the sign fully hidden, every method, including the oracle, is at 50% on divergent cases. This shows no leak through timing, actions, layout or brightness.

## Seed-1729 pilot

The plan and decision rules were written before scoring, in [PILOT_PLAN.md](PILOT_PLAN.md). Four variants share data, order, initialization seed, optimizer, loss and budget: 6,000 updates × 12 clips = 1,152,000 transitions. Training was on CPU, one thread each, in Anthropic's cloud workspace (torch 2.6.0+cpu, Python 3.13).

| Variant | Parameters | Wall time | Transitions/s | Checkpoint SHA-256 |
|---|---:|---:|---:|---|
| tagged (no gate) | 854,739 | 46.8 min | 410 | `15c47d5a9cb855be91c981bbf103a584486f686c571c638b9ad2a52ac255cd19` |
| whole_frame | 855,540 | 40.6 min | 472 | `f71134544c59999571dd00198363cb04222181e248227605164bfb4017c6fd01` |
| selective | 860,037 | 42.9 min | 447 | `430812953a709b309a706d751370dd5641828e569237ef0da496c6ed2043605d` |
| spatial (+849) | 860,886 | 59.6 min | 322 | `f6a8660ec288caf7d3da774138f518c526ead0c746c44ff8ac5e3cd943b2a3e7` |

Two runs shared two cores at a time, so wall times are not clean speed comparisons. Reported peak RSS (about 5.4 GiB) counts memory-mapped training frames. Final training prediction L1 was 0.018–0.019 for every variant. On the owner machine, the final checkpoints and training histories are in `runs/door-seq-pilot/s1729-<variant>/` (step-006000.pt, training.json), and the overfit checkpoint is in `runs/door-seq-pilot/overfit2-selective/`. `runs/` is not tracked by Git, so verify these files by the hashes above.

Overfit check: `selective` was trained for 2,400 updates on the first 8 stream batches. On those same 96 clips it read 97.9% visible and 89.6% hidden. Targets, action indices and the readout work. This number says nothing about generalization.

### The three memory-preserving variants favored the earlier bay

Development scenes, all arms pooled (13,824 episodes per model). The full per-arm table is in [pilot_table.md](pilot_table.md).

| | Visible | Visible, changed | Hidden, convergent | Hidden, divergent | …no swap | …swapped |
|---|---:|---:|---:|---:|---:|---:|
| tagged | 100% | 100% | 99.5% | 50.0% | 89.9% | 10.1% |
| whole_frame | 100% | 100% | 50.0% | 50.0% | 50.0% | 50.0% |
| selective | 100% | 100% | 99.5% | 50.0% | 84.3% | 15.6% |
| spatial | 100% | 100% | 97.1% | 50.1% | 88.3% | 11.8% |

The numbers are the same in every arm, including the stable arm, where color alone identifies the door. Every model corrects the visible door perfectly. The three models that keep memory recall the hidden door's state almost perfectly when the assignment does not matter. When it does matter, they behave as if the doors never move: they are right without a swap and wrong after one. Spatial minus selective on the primary endpoint was +0.23 points [+0.06, +0.46] on partly covered signs and +0.14 [0.00, +0.35] on repainted signs (paired scene bootstrap). It is far below the 10-point bar. The whole-frame gate suppresses all earlier tokens at the glimpse, with weight 1.00 on both views. It then predicts an averaged hidden bay that reads at chance.

Against the decision rules: visible-correction floor, passed by all four. Hidden-loss bound, passed by tagged, selective and spatial; failed by whole_frame. Identity learning (divergent swapped at least 65%), failed by all four. Practical gain for spatial, failed. **Five-seed scaling is not justified.**

![Predicted hidden-bay frames](pilot_predictions_pair.png)

For the sign-swap pair above, the three memory models produce the same predicted frame for both episodes. They render the hidden bay as A was earlier (open), so they are right on a and wrong on b. The predicted sign is a gray blob, with no color and no stripes.

### Where the failure sits

- **The decoder does not render signs.** Sign-region L1 at the hidden query is 0.30 for every variant, against 0.04 in the door region. Signs cover about 3% of the frame, so pixel loss gives them little weight.
- **Training removes identity from the pooled code.** A logistic probe used the same budget for every encoder (|code(glimpse) − code(view)| for both views; fit on 108 scenes, test on 108). On stable signs, a randomly initialized encoder of the same architecture let the probe recover the returned door 89.1% of the time. The trained encoders reached 61–70%. On repainted signs, every encoder was at 49–54% ([probe_summary.json](probe_summary.json)).
- **The spatial comparison carries color identity, but the gate ignores it.** Without any fitting, its stride-4 map similarity ranks the correct earlier view first in 87.4% of stable cases (random-init maps: 93.1%), and 51–52% for repainted stripes. The learned gate suppressed the second view more than the first (0.176 versus 0.054) whether A or B returned: a heading rule.

The negative result therefore points upstream of the gate. The pixel objective rewards door identity on informative pairs, but the small sign contributes relatively little to whole-frame error. Even a correct comparison signal is not used, because the bay rule already earns 75% of hidden answers.

## Next decision

Do not scale this pilot. The cheapest informative next step is a development change that makes the identity cue matter to pixel prediction, checked by the probe before any further training. Examples: a larger or nearer sign on the query view, or a query that shows the hidden door's sign at a scale where stripes are resolvable. Run the encoder probe on a short training run first. Only train the four variants again if trained encoders keep identity at least as well as random ones. If that fails as well, the defensible paper claim is the negative one: prediction-trained memory gates in this family select by heading, and explicit sign alignment remains necessary. An auxiliary correspondence target would be a separate, labeled experiment.

## Reproduce

From the repository root, with the CPU environment. `$py` is the Python interpreter.

```powershell
& $py -m unittest tests.test_door_sequences
& $py -m scripts.door_sequence_controls --out runs/door-seq-controls --matchers runs/painted-route-repeat/checkpoints
& $py -m scripts.door_sequence_strips --out runs/door-seq-strips
& $py -m scripts.door_sequence_pilot data --out runs/door-seq-pilot/data --updates 6000
& $py -m scripts.door_sequence_pilot train --data runs/door-seq-pilot/data --out runs/door-seq-pilot/s1729-selective --variant selective --updates 6000 --threads 1
#   repeat train for tagged, whole_frame and spatial
& $py -m scripts.door_sequence_pilot evaluate --data runs/door-seq-pilot/data --checkpoint runs/door-seq-pilot/s1729-selective/step-006000.pt --out runs/door-seq-pilot/eval-selective.json
& $py -m scripts.report_door_sequence_pilot --runs runs/door-seq-pilot --controls docs/evidence/door-sequence-development --out docs/evidence/door-sequence-development
& $py -m scripts.door_sequence_probe --data runs/door-seq-pilot/data --runs runs/door-seq-pilot --out docs/evidence/door-sequence-development/probe_summary.json
& $py -m scripts.door_sequence_overfit --checkpoint runs/door-seq-pilot/overfit2-selective/step-002400.pt --batches 8
```

The data step writes about 16 GB: an 11 GB training stream and a 5 GB development set. `data.json` records SHA-256 digests of the action and visibility arrays (train actions `93ce10c6…5a25`, train visibility `53c6f4dd…cc3d`, development actions `e6046897…f9e1`). The stripe matchers are the five checkpoints from `runs/painted-route-repeat/checkpoints`. They reproduce the published painted-route summary exactly. On the owner's Python 3.10 / NumPy 1.26 environment, the door-sequence tests pass, and the controls for the first 24 development scenes reproduce `control_rows.csv.gz` byte for byte.

`eval_rows-<variant>.csv.gz` holds one row per development episode and query fork. It records the read status, correctness, the assignment readout, L1 errors in the full frame, door region and sign region, and the gate's confidence and its suppression of the first and second earlier views.

## Follow-up: signs large enough to resolve

The plan, decision rule and amendment were written before scoring, in [SIGN_SALIENCE_PLAN.md](SIGN_SALIENCE_PLAN.md). Only the sign geometry changed (`--sign-profile large`). A frontal sign became about 34 × 13 pixels, roughly 14% of the frame, with stripes about 4 pixels wide. The door stays visible below the sign. Scenes, cases, actions, timing and the visibility schedule are the same as in the pilot; the action and visibility digests are unchanged. Rows, tables and figures are in [`large-sign/`](large-sign/).

**Controls.** Every pixel assertion passed again (6,912 + 6,912 pairs). The sign-swap glimpse now differs in about 143 pixels instead of 30. On partly covered signs where the two assignments give different answers: last frame, history-only, bay and color rules all scored 50% (0% after swaps for the history and bay rules). Stripe alignment scored 95.8%, the supervised matcher 96.9% and the oracle 99.9%. Fully hidden signs left every method at 50%.

**Retention check, which passed.** After 3,000 updates, the `selective` encoder kept identity on stable signs at 99.2%; a random encoder scored 93.4%. On repainted signs it scored 68.3%. Under the rule written in advance, this justified retraining.

**Matched retrain.** At 6,000 updates, `selective` failed the convergent hidden floor (52.3%). Under the amendment, every variant was therefore continued to 12,000 updates on the same stream. `tagged` was dropped to bound compute. Disclosure: `whole_frame` started after checkpoints began saving optimizer state, so its continuation kept its Adam moments. `selective` and `spatial` restarted theirs at update 6,000. The primary contrast, spatial against selective, received identical treatment.

| 12,000 updates | Parameters | Wall time (both halves) | Checkpoint SHA-256 |
|---|---:|---:|---|
| whole_frame | 855,540 | 139 min | `b8c31817ce5cf359ea86bb2e292c8536f1066ff830c00fe24c39b20bff621321` |
| selective | 860,037 | 146 min | `9c64dbe9b370638cd3a7f00b6da4057966664cf34b20bcf3b498a3446228efc1` |
| spatial | 860,886 | 209 min | `0d7397778de9542091e5ef23eb2298b2f5b8009ea94143e780a832b03e095963` |

Development scenes, all arms pooled:

| | Visible | Hidden, convergent | Hidden, divergent | …no swap | …swapped |
|---|---:|---:|---:|---:|---:|
| whole_frame | 100% | 50.0% | 50.0% | 50.0% | 50.0% |
| selective | 100% | 64.0% | 49.9% | 63.1% | 36.7% |
| spatial | 100% | 50.1% | 50.0% | 49.9% | 50.2% |

On partly covered signs, spatial minus selective on the primary endpoint was +0.06 points [−0.23, +0.35]. On repainted signs it was +0.46 [+0.03, +0.93]. All three variants fail the convergent floor and the identity rule, so none passes this follow-up.

**What changed and what did not.** The encoders now carry identity. With the same probe budget as in the pilot, the trained 12,000-update encoders recovered the returned door on 97–99% of stable cases, 75–79% of repainted cases and 66–69% of partly covered cases. Before the change they scored 61–70% and about 50%. Without any fitting, the spatial map comparison now ranks the correct earlier view first in 99.5% of stable cases and 66.7% of repainted cases. The gate still ignores that signal: it suppressed the two earlier views almost equally (0.358 vs 0.352), whichever door returned. Meanwhile the models now render the repainted sign color in the hidden bay, but they lose the door state there: the door region is predicted as an average of open and shut ([figure](large-sign/pilot_predictions_pair-large.png)).

**Interpretation.** At 64 × 48 with this architecture and budget, future-frame prediction did not learn identity-based memory assignment in either geometry. With small signs, stable identity was weakly accessible from the pooled code, and the memory-preserving models favored the earlier bay. With large signs, identity is represented and even ranked correctly by the comparison, but the gate is not trained to use it. Hidden-door status accuracy also fell on convergent cases. A trade-off with sign reconstruction is plausible, but the loss allocation was not independently manipulated. The supported claim is a negative one, specific to the conditions tested here. It is not a general impossibility result. Explicit sign alignment (95.8–99.1%) remains far ahead of every prediction-trained model on the same scenes.

**Next decision.** Close this branch as it stands for the paper. One option remains, clearly labeled as a separate experiment: add an auxiliary correspondence target, a supervised "which earlier view matches" signal into the gate. That would test whether the bottleneck is the training signal rather than the representation. It counts as privileged supervision and must be reported that way.

Reproduce the follow-up:

```powershell
& $py -m scripts.door_sequence_controls --out runs/door-seq-large/controls --sign-profile large
& $py -m scripts.door_sequence_pilot data --out runs/door-seq-large/data --updates 6000 --sign-profile large
& $py -m scripts.door_sequence_pilot train --data runs/door-seq-large/data --out runs/door-seq-large/s1729-selective --variant selective --updates 6000 --threads 1
& $py -m scripts.door_sequence_pilot train --data runs/door-seq-large/data --out runs/door-seq-large/s1729-selective-12k --variant selective --updates 12000 --cycle --resume runs/door-seq-large/s1729-selective/step-006000.pt --threads 1
#   the same for whole_frame and spatial; evaluate and report as above with --sign-profile large --tag=-large --step 12000
& $py -m scripts.door_sequence_probe --data runs/door-seq-large/data --runs runs/door-seq-large --out large-probe.json --checkpoint selective=runs/door-seq-large/s1729-selective-12k/step-012000.pt
```

## Paired prediction check for the manuscript

Run from the repository root: `python -m scripts.score_door_sign_pairs --out runs/sign_pair_readouts.csv` (create the output parent if needed). The script joins hidden-query predictions to both episode IDs in each divergent sign-swap pair. The [archived counts](sign_pair_readouts.csv) distinguish changing the binary answer, getting both members right, and having a tie or abstention on either member. Pairs share scenes. This is a post hoc description of the existing seed, not additional independent training runs.

For the 864 partly covered large-sign pairs the spatial model changed its hidden answer on 32 pairs and solved both members of 16. The selective model changed on 33 and solved both on 16. Alignment changed on 792 and solved both on 792. None of these three methods had an unresolved pair in this condition.
