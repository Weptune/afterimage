# Afterimage | Independent review of the latch pilot

14 December 2026 · local research commit `f4c5db2` · exploratory analysis only

## What changed after checking the weights

The original predictor and its image-based decision rule chose the left bay on all 768 episodes. The inputs needed to solve the task remain readable inside the trained model at decision time. A supervised reader given the relevant token positions and a hand-written matching rule recovered the safe bay on 768/768 episodes. The paper should describe a gap between recoverable information and behavior. Perception loss, learned identity binding, and the cause of the choice bias each require additional evidence.

The seven latch tests passed. I verified the checkpoint SHA-256 against local training metadata, checked every archived control and decision row, reran the first development layout through the actual fork scorer (16/16 matching cart and lamp choices, maximum restart pixel gap 1 on this machine), and ran the fresh readouts below. I used the archived aggregate results for the earlier gate intervention and the earlier key-frame readers. I did not repeat the 6,000-update training run or the full rescue sweep.

## Reproduction

From the repository root, with these files in `runs/latch/` and the existing model at `runs/latch/s1729-tagged-c24/step-006000.pt`, run the following in PowerShell.

~~~powershell
& .\.venv-cpu\Scripts\python.exe -m unittest tests.test_latch_doors -v
& .\.venv-cpu\Scripts\python.exe -m runs.latch.independent_audit
& .\.venv-cpu\Scripts\python.exe -m runs.latch.independent_probe
~~~

Checkpoint SHA-256 is `9ad407ccf741590490728a0d1acd143baa38a9d7c8e11aedb04d560c4a271532`. The probes fit on 96 layouts starting at 7,500,000 with training glyphs and evaluate on the original 48 latch development layouts starting at 7,100,000 with held-out glyphs. They reuse the reader-fit range. Both sets enumerate all 16 cases per layout. The test set is a previously examined development set. No new reserved data were used. Files live under the Git-ignored runs directory.

The script composes the visible prefix from two renders per layout using the known isolated changes and checks equality against direct simulation for every case in three layouts. It runs the frozen model up to and including conditioning on the reveal, before either cart action. It checks that the original fault and recorder tokens are still present byte for byte. A standardized ridge classifier with a penalty of 1 reads each target separately. The decision summary concatenates the current 128 memory and 48 latent features. The aligned input concatenates the fault token, recorder token and reveal latent (48 features each). The aligned reader knows the correct timestamps. Access to those timestamps and to component labels is privileged. The rule chooses the matching bay if the fault was on the right and the other bay if the fault was on the left.

| Measurement, 768 development episodes | Trained checkpoint | One random network |
|---|---:|---:|
| Fault side from its token at decision | 100% | 90.6% |
| Recorder dominant color from its token | 100% | 90.9% |
| Final left sign dominant color from reveal latent | 100% | 89.3% |
| Those three readers plus hand rule | 100% | 81.3% |
| Same rule from aligned visual encoder outputs | 99.5% | 100% |
| Fault from current summary before recorder | 85.9% | 88.0% |
| Fault from current summary at decision | 71.5% | 79.9% |
| Recorder color from current summary at decision | 70.4% | 95.8% |
| Lamp from current summary at decision | 99.9% | 100% |
| Safe bay directly from current summary, linear | 50.3% | 48.8% |

The two-door status and side tasks have a 50% balanced reference. The color classifier chooses among three channels. The trained model's original lamp decoder predicted off on every trial. Good lamp decoding from current features alongside poor lamp images shows why reconstructed pictures are an incomplete test of information content. Good results on random features show how much the probe and fixed geometry contribute. The random network is a single independent initialization. These comparisons cannot establish a population-level training advantage.

A nonlinear probe with 128 ReLU units, 1,500 Adam updates, batch 128 and initialization seeds 0, 1, 2 tried predicting safe bay directly. Held-out accuracy from the trained model's aligned tokens was 77.9%, 69.0%, 64.5%. Training accuracy was 78.4%, 71.2%, 63.3%. On the current summary the same probes achieved 50.0%, 50.1%, 50.1%, with training accuracy at 50%. The random network's aligned probes achieved 50% each. These are three probe fits on one model. An underfit probe cannot establish a ceiling on accessible information.

## What the original scores mean

- The geometry is fixed. “Layout” indexes sign appearance, wall palette and timing. The 96 control variants give 1,536 episodes. The 48 variants used for the learned model give 768 episodes, 192 four-case groups and 384 pairs per intervention. The sign rendering diagnostic used 16 variants. The fork restart comparison runs only on the first layout for the second branch. Saved-state immutability is checked more broadly.
- Both predictions scored closer to an intact door for all 768 episodes. The left bay had a minimum advantage of 0.625 on the scorer's pixel-distance scale. The largest paired change in relative advantage from either clue intervention was 0.0236. The recorder changed at least one margin on 245/384 pairs, and the fault side did so on 183/384. Neither manipulation changed the chosen side. The original world model produces images. A separate comparison against simulated outcomes selects the action. Run float predictions, mirrored layouts, true-frame positive controls and calibrated versus uncalibrated scoring to localize the bias.
- The controls CSV copies the true safe bay into the solver field. Its 100% agreement is automatic. The independent checker derives the route from fault side and swap and confirms all rows. The tracker genuinely reads the colors with renderer-provided regions. The initial CNN failed even on aligned frames. The later standardized MLP with all three frames has 7,078,658 parameters versus 855,763 in the world model. It had labels and known timing. Its perfect score establishes visual solvability under those conditions.
- A selected cart follows a scripted path through the simulator. Completion exactly equals choosing the safe bay. The replay first shows the correct route and then compares model branches. The four-case sheet's fourth camera panel shows the correct route even where the model failed. Label that panel explicitly as the reference and add the selected route beside it. Display simulated consequences after commitment in a separate panel from the sensor stream.

## A/B is unobservable as currently named

The model sees randomly assigned colored patterns. Letters A and B are annotations. Reversing the assignment of colors and shapes to A/B and complementing the initial occupant preserved every input and target image in 16/16 cases on the first layout. It reversed the internal jammed-door name each time. The actor can infer “the door whose color matches this sample” or “the other door” and eventually choose a bay. It cannot infer an arbitrary A/B label from those observations.

Give the camera an initial ordered view of the two signs away from the bays, followed by an unobserved random placement. Call the first sign A and the second B. Before the recorder, require chance on named identity and successful fault-side recall. After the recorder but before revealing the current bays, query the jammed sign by showing the two reference images in randomized order. Require chance on current bay at this point. Reveal both bays and finally test the choice. Vary reference order and bay order independently. Run the rename test again. A valid target must either change the observation or transform with the reference ordering.

The fixed guarantee of one jam makes the pre-clue distribution constant. A fixed output can score perfectly there while remembering nothing. Vary clue reliability, include missing clues, and compare with an always-ambiguous baseline. For three doors, a left-only identity clue leaves two possibilities on a non-left fault and there may be two safe choices. Specify an additional partial clue and a unique downstream decision, for example routing the repair cart to the jammed door. Score any residual uncertainty against an enumerated reference.

## Earlier intervention

From the rounded rescue summary, weighting swapped divergent, unswapped divergent and convergent episodes by 704, 704 and 1,408 gives these approximate hidden-answer results. This is post hoc aggregation over the development mix.

| Model | Native | Correct hard override | Wrong hard override | Correct reassignment of existing strengths |
|---|---:|---:|---:|---:|
| Selective | 74.6% | 64.9% | 49.9% | 77.1% |
| Spatial | 74.2% | 62.7% | 49.9% | 67.9% |

Correct versus wrong hard routing helps on swapped divergent episodes in both models. The selective model improves from 30.7% to 59.9% in that comparison. Its native 16.3% also rises under the wrong override, so the full 43.6-point native-to-correct change combines multiple effects. The groups contain different numbers of tokens when there are extra initial waits. A hard 0/1 intervention can change total suppression. Compare equal-sized token groups and match total penalty. Keep no-glimpse performance as a separate diagnostic. The no-glimpse query measures a different trajectory from the state just before the glimpse. The experiment includes all four visibility conditions, including hidden signs. Raw paired rescue rows are needed for layout intervals.

## Recommended next comparison

Freeze this baseline and evaluate on shared scenes. Start with a learned reader of the entire frozen token sequence, with no event indices, trained on the final decision and lamp labels. Compare current summary, tagged positions, learned timing, the hand rule and random features. Use the same supervised data across readouts. Check one-factor interventions on cached fault and recorder tokens against an unrelated lamp swap and a sham. Then compare the same backbone trained with ordinary image prediction, a weighted image loss, and a decision auxiliary objective. Distinguish privilege in masks, timing, labels and crop inputs. A short attention window may still carry older evidence through recurrent latent updates. Use an input-prefix ablation as the guaranteed missing-evidence control. Replicate with multiple world-model seeds before changing the main scientific claim.
