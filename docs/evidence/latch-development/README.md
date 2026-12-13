# Which door jammed? First milestone (development evidence)

14 December 2026. Branch `claude/door-sequence-pilot`, building on `16cea02`. Everything here follows [PROTOCOL.md](PROTOCOL.md) and is development evidence; nothing here is confirmatory.

## Starting state, verified

- The checkout contains `16cea02`. Reconstructing C/D from the archived rows printed `CONFIRMED: reproduced both cohort summaries and the full locked verdict.` (raw-row ZIP `922b183a…0db0`). `scripts/score_door_sign_pairs.py` reproduced `sign_pair_readouts.csv` exactly. The A/B verdict remains `UNREPLICATED_OR_INCONCLUSIVE`.
- Available weights: the five locked round-3 selective checkpoints, the five stripe matchers, the seed-1729 door-sequence checkpoints (standard and large signs), and the new latch model below. Compute: two CPU cores in the cloud workspace. The owner's RTX 3050 was not used.

## The episode

The camera faces two bays whose door signs are hidden behind gray shutters. One latch lamp flashes red: the left or the right latch jammed. Vision goes dark, and the doors may exchange bays. A fault recorder on the pillar then lights. It shows a left-bay arrow beside the sign of the door that occupied the **left bay when the fault happened**. The shutters open and show where A and B are now. The camera turns one step toward a bay, which sends a cart. An intact door opens and the cart passes. A jammed door stays shut, its latch turns red and the cart stops. A service lamp seen only at the start is an unrelated fact, checked by an occasional query in darkness.

| Earlier fault | Recorder: left bay held | Jammed | Safe |
|---|---|---|---|
| Left | A | A | B |
| Left | B | B | A |
| Right | A | B | A |
| Right | B | A | B |

Watch [latch_replay.mp4](latch_replay.mp4) (21 s). It pauses after the shutters open so a viewer can choose. Then it shows the saved-state fork. The [contact sheet](latch_contact_sheet.png) shows all four cases from one layout with the same final arrangement and lamp. The camera panel is exactly the model's input. The map, letters and fault marker are annotations. Selection rule: the first development layout (7,100,000), arrangement B-left, lamp on; the video case is fault left, recorder A.

## Controls (96 held-out layouts, 1,536 episodes)

- The renderer's outcome frames and executed cart routes agree with independently derived truth in every case. Routes through the safe bay completed 100% of the time, and routes through the jammed bay 0%.
- **Fork invariances (768 fixed-early and 768 fixed-late pairs, all assertions passed).** With the early event fixed, the inputs before the recorder are pixel-identical. The two clues differ only inside the recorder panel, and the lamp target is identical. With the clue fixed, two fault sides differ only at the latch lamps in the two event frames. Actions and sensor flags are identical across all 16 cases of a layout.
- **Symbolic ceilings (unit test).** Fault side alone, recorder alone, swap alone, lamp alone and the final arrangement alone each give exactly 50% on both safe door and safe bay.
- **Exact solver:** 100%. **Cheap RGB tracker:** 100%. It reads the red latch side, the recorder swatch and the final sign colours at geometry-defined pixel regions.
- **Held-out readers** ([readers.json](readers.json)), each a two-layer MLP on standardized pixels, trained on 256 layouts from 7,500,000 and tested on the 96 development layouts:

| Reader input | Train | Held out |
|---|---:|---:|
| Early frames only (event, after event) | 50.0% | 50.0% |
| Late frames only (recorder, reveal) | 50.0% | 50.0% |
| Final frame only | 50.0% | 50.0% |
| Event + recorder + reveal frames (positive control) | 100% | 100% |

Single-clue readers cannot even fit their training data, because identical inputs carry both labels. The positive control shows that the frames contain the answer and that a small supervised reader finds it. It is given aligned key frames, which is privileged timing.

## Old-model correspondence rescue (door-sequence pilot, standard signs)

[`scripts/door_correspondence_rescue.py`](../../../scripts/door_correspondence_rescue.py) overrides only the gate row of the return token, s(r, ·). It leaves the weights, inputs, glimpse image and downstream computation unchanged. Data: 44 development scenes (every fifth), 2,816 episodes. "Retained" means the model, run on the same clip with the glimpse withheld, still predicted both earlier door statuses. That held for 1,328 (selective) and 1,168 (spatial) episodes. Hidden-status accuracy:

| selective, all episodes | swapped, divergent (704) | not swapped, divergent (704) | convergent (1,408) |
|---|---:|---:|---:|
| native | 16.3% | 83.4% | 99.4% |
| correct correspondence (hard) | **59.9%** | 70.0% | 64.8% |
| wrong correspondence (hard) | 30.7% | 39.5% | 64.7% |
| hard bay rule | 30.7% | 70.0% | 70.0% |
| correct, native magnitudes | 35.4% | 86.6% | 93.1% |
| wrong, native magnitudes | 13.4% | 64.9% | 93.3% |

The spatial model behaves the same way. Swapped divergent cases: native 13.4%, hard correct 55.1%, hard wrong 29.0%. On retained episodes, the selective model's native swapped accuracy is 0% (0/216), against 68.1% under the hard correct override. The intervention did what it was meant to. Attention from the hidden query to the returned door's earlier views fell to 0.000, and attention to the other door's views rose from 0.09 to 0.27.

**Reading.** Correct routing causally helps: it adds 29 points over a wrong routing of the same strength. The native gate was routing by bay. But the downstream path cannot use a perfectly routed memory well. Hard blocking itself costs about 30 points on cases where routing does not matter. In-range reassignment helps less (+22 points), with little collateral damage. The old failure is therefore a routing failure on top of a downstream path trained to render remembered doors where they were seen. The other three checkpoints (whole-frame and the large-sign models) were still running when this milestone was written. They are not reported.

## First learned model on the latch task: plain full-history Transformer world model

`tagged` Transformer world model, the same encoder, decoder and losses as the door pilot. Its context of 24 tokens covers the whole 22-step clip. Seed 1729, 6,000 updates × 12 clips (1,584,000 transitions), CPU, 76 min, 855,763 parameters, checkpoint SHA-256 `9ad407cc…1532`. Training stream: layouts 7,000,000–7,023,999.

| Development, 48 layouts, 768 episodes | Result |
|---|---:|
| Safe-bay choice / executed cart completion | 50.0% / 50.0% |
| Groups with all four cases right | 0 / 192 |
| Fixed-early forks: reversed / both right | 0 / 0 of 384 |
| Fixed-late pairs: reversed / both right | 0 / 0 of 384 |
| Lamp query correct; lamp changed by the clue | 50.0%; 0 of 384 |
| Always chose the left bay | 100% |

It never reverses because it never sees the task. Held-out next-frame L1 is low (0.014) because it predicts the static room well. After the shutters open, its predicted next frame was closer to closed shutters than to the visible signs in 100% of cases: it does not carry the signs even one step. Outcome-region L1 is 0.091. In the replay its predicted cart outcomes are identical for both clues. Saved-state mechanics are verified. The cloned state is untouched by either branch, and a fresh batch-of-three run matches the fork to within 2 grey levels.

## What this justifies next

The task is solvable from the pixels: the tracker, the exact solver and a supervised reader all score 100%. A plain full-history pixel world model fails before memory is even tested. Its next-frame objective is satisfied by the static room, and it never represents the small cues. The next experiment separates perception from assignment on the same stream, with matched compute:

1. **Supplied visual events.** Feed the same Transformer the tracker's event tokens (fault side at the event, recorder identity at the clue, sign identities at the reveal) alongside RGB. Ask whether it then retains the fault and assigns it, and whether a context-limited version (8 tokens) loses the early event as predicted.
2. **An RGB decision objective.** Train the same backbone with the same frames and a supervised safe-bay or outcome target (labeled as a supervised sequence comparator). Pair it with a world model whose loss gives the cue pixels a fixed weight (privileged mask, labeled).
3. **The two-assignment model.** Carry the event with both possible owners weighted ½ and ½, and let the recorder reweight them. Run it first with exact marginalization on supplied events, then from RGB. Test it with the plain Transformer on the third-object generalization only after one of these clears the solve criterion.

## Reproduce

```bash
python -m scripts.latch_controls --out runs/latch/controls --dev-layouts 96 --reader-train 384
python -m scripts.latch_readers --out runs/latch/readers.json --train-layouts 256
python -m scripts.latch_data --out runs/latch/data --updates 6000
python -m scripts.door_sequence_pilot train --data runs/latch/data --out runs/latch/s1729-tagged-c24 --variant tagged --context 24 --updates 6000 --threads 1
python -m scripts.latch_forks --checkpoint runs/latch/s1729-tagged-c24/step-006000.pt --out runs/latch/forks-tagged-c24.json --layouts 48
python -m scripts.latch_prediction_error --checkpoint runs/latch/s1729-tagged-c24/step-006000.pt --out prediction_error.json
python -m scripts.latch_replay --out runs/latch/replay --checkpoint runs/latch/s1729-tagged-c24/step-006000.pt
python -m scripts.door_correspondence_rescue --data runs/door-seq-pilot/data --checkpoint runs/door-seq-pilot/s1729-selective/step-006000.pt --out rescue.json --scenes 44 --stride 5
python -m unittest tests.test_latch_doors
```

The latch training stream is 15 GB and is not archived; it regenerates deterministically (action and visibility digests are in `runs/latch/data/data.json`). The rescue needs the door-sequence development set from `scripts.door_sequence_pilot data`.
