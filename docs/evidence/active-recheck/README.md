# When should an agent check its sensor?

[Paper, pages 34–39](../../../paper/main.pdf) · [Successive development plans](../../ACTIVE_RECHECK_PLAN.md) · [Earlier sealed cabinet and physical sensor](../active-calibration/README.md)

All results here are exploratory. A wiring is a choice of four compatible moves for each of six buttons. The earlier inspection models stay frozen. The same 4,096 possible wirings, 30 ordered button pairs and centred source reader are used throughout. A score of one requires the entire wiring, and each extra observation costs 0.10. The first six readings are supplied. The reference instrument is reliable by construction. These are several different controllers and experiments.

## How to check or regenerate

From the repository root in the CPU environment, run the first command to check the archived decisions using NumPy. It does not retrain the models. Run the second for the new unit tests, including replay of two saved networks with PyTorch.

```sh
python -m scripts.check_recheck
python -m unittest tests.test_active_recheck
```

The independent scorer groups full images by equality, checks the 30 possible partitions and selected responses, recounts training-run scores from evaluation traces, checks paid reports against the actual tables and reconstructs the paired recovery windows. For sparse learning it also decodes the healthy comparison worlds, checks the action computed from saved probabilities and scores each policy. Verification of the saved records does not establish the physical realism of the simulator.

To regenerate the data and paper in order, use the existing [calibration archive](../active-calibration/) and run the following in a separate checkout if preserving the archived files. Regeneration rewrites results. The original run used Python 3.10, NumPy 1.26 and PyTorch 2.6 CPU. The last two commands require Matplotlib and Tectonic respectively.

```sh
python -m scripts.recheck_sensor
python -m scripts.active_recheck
python -m scripts.recheck_learn
python -m scripts.recheck_drift
python -m scripts.recheck_monitor
python -m scripts.recheck_hybrid
python -m scripts.recheck_return
python -m scripts.recheck_sparse
python -m scripts.check_recheck
python paper/make_recheck.py
python paper/build.py
```

The source ZIP is for compiling the article. The arrays, weights and training scripts live in this repository. Source numbers in prose are 1–4. Array indices are 0–3. Column order is in [scores.json](scores.json). A query of −1 means stop and has no receipt. World IDs identify simulator tables and are used in scoring. The test-time models do not receive those IDs.

## 1. An ambiguous image and one extra question

[frames.npz](frames.npz) holds the initial and centred training frames, evaluation bank, learned masks and five readers' outputs. [sensor.json](sensor.json) records layouts and the learned maps. Training pairs use active/train stream 5 and RNG 4900. The 64 active/dev configurations at offsets 23000–23063 use RNG 4901. Each has a known permutation of input source names for each of the six readings and independent binary camera poses. The initial angle is centred or +10 degrees. The extra instrument uses the unpermuted names. The 64 × 4,096 cases reuse the same templates. All readers agree. A blank detector could find the ambiguous positions too.

[Mixed](mixed.npz), [unchanged source names](identity.npz) and [fully centred](clean.npz) traces include allowed source masks, initial guess, candidate count, partitions, chosen action, purchase, report and revised guess. A fixed ordering resolves ties. With m equally likely candidates and k possible answers, a test buys (k−1)/m expected improvement. This can be too small when uncertainty is very high. [All scores](scores.json) include results by candidate count.

| Policy on mixed views | Entire wiring correct | Extra tests |
|---|---:|---:|
| Point reader alone | 5.95% | 0 |
| Keep first compatible wiring | 44.84% | 0 |
| Repeat with same clipped view | 44.84% | 0.818 |
| Uniform random episodes and questions, matched expected budget | 61.67% | 0.818 |
| Random test on planner's purchases | 65.38% | 0.818 |
| Best direct repeat on planner's purchases | 71.92% | 0.818 |
| Strongest fixed question on planner's purchases | 86.14% | 0.818 |
| Active planner | 90.52% | 0.818 |
| Always buy the most informative question | 90.56% | 1 |
| Always buy the next three diagnostic questions | 99.49% | 3 |

The planner buys 214,528 times, including 121,344 different questions. It targets 143,548 of 144,603 initial mistakes and fixes 119,756. A correct first guess must survive the reliable answer under the fixed tie break. The 4.38 point advantage over the best fixed question has a paired 95% percentile interval of 3.29–5.57 points across 5,000 bootstrap draws of 64 configurations, reselecting the fixed question per draw. The original seventh question attains the best fixed score. All 78,016 cases with two ambiguous fields are solved, compared with 50% by a direct repeat. Figure 17 uses configuration zero and table IDs 64, 96, 1562 and 1594. The selection rule is in [make_recheck.py](../../../paper/make_recheck.py).

## 2. Learning a test from simulated outcomes

[training.npz](training.npz) stores 64 sampled outcomes per ambiguity pattern per action, with RNG 4914. Each of the six fields is represented by zero if certain, otherwise the exclusive-or of the two possible source indices. One-hot encoding gives 24 inputs. Two SiLU layers of width 96 predict 31 action outcomes using squared loss, Adam at 0.003 and 1,800 batches of 192. The model sees simulated rewards for every alternative, a privileged training signal. The 135 two-field patterns are excluded from fitting in the held condition. All runs use the same five initialization seeds 1–5. The supplied final update is unchanged.

| Sampling | Train on two | Exact | Exact on two | Mean tests | Net |
|---|---|---:|---:|---:|---:|
| Uniform patterns | No | 90.31% | 99.20% | 0.999 | 0.803 |
| Uniform patterns | Yes | 90.41% | 99.51% | 0.999 | 0.804 |
| Balanced | No | 90.25% | 99.08% | 0.821 | 0.820 |
| Balanced | Yes | 90.29% | 99.10% | 0.822 | 0.821 |

All uniform runs bought on every certain case. Balanced training samples half of each batch uniformly by allowed ambiguity count then uniformly within count. It stopped on all certain cases. [Uniform scores](learned.json), [traces](learned.npz), [balanced scores](balanced-learned.json), [traces](balanced-learned.npz) and the matching .pt files include every run.

## 3. A convincing false number

In [drift.json](drift.json) half of true threes show two with no visible marker. A frozen clean assumption never queries. The extra [128-pair audit](audit.npz) uses active/train stream 6, RNG 4912. The first discrepancy occurs at pair eight. Seventeen of 53 apparent twos hide a three. On [new configurations](drift.npz) using active/dev offsets 23100–23163 and RNG 4913, the empirical posterior planner reaches 85.81%, compared with 46.08% passive, 65.69% direct and 79.86% fixed. It buys 0.939 checks per case and unnecessarily checks 82.20% of healthy cases. The audit is supplied training access.

## 4. Monitoring a changing device

[Streams](streams.npz) and [scores](streams.json) use RNG 4915 and the verified centred templates. There are 64 streams for each of 12 ordered substitutions. Each episode draws a new uniform wiring. After 32 clean episodes there are 96 under the test condition. A likelihood ratio averaged over 128 possible onsets and 12 one-way changes triggers at 100. The controller checks the suspected excess label up to eight times and then fits an empirical correction. It finds contradictions in 708 streams compared with 529 using a random field on the same audit episodes. Overall exact recovery after a one-way change rises from 45.05% to 68.95%, or 78.80% late. It corrects 18,455 answers and spoils 833. Only three of 768 healthy streams trigger.

Exchanging two labels preserves the distribution exactly under uniform independent wirings. There were three alarms and only two confirmed discrepancies. A scheduled random field every 16 episodes found 760 swaps. In [fresh streams](hybrid.npz) with RNG 4917 the [three triggers](hybrid.json) share the same follow-up. After a contradiction of b with a, check an apparent a. A b identifies a swap under the two supplied mechanisms. Otherwise collect eight checks of b before fitting a one-way correction. Last-32 recovery on one-way changes was 76.65%, 60.42%, 78.07% for monitor, periodic and combined triggers respectively. On swaps it was 1.95%, 95.36%, 95.49%. Including discovery time, the combined swap result was 66.15%. After a fixed-time repair, the same system kept the correction and fell to 13.27%.

## 5. Checking a correction

[New paired streams](return.npz) use RNG 4919. The hidden swap starts at zero-based index 16–39 and ends at 80–96, both uniform, with a persistent control on the same wirings. Once a swap is confirmed, every fourth episode after diagnosis we verify an affected field if present. A trusted contradiction retires the swap immediately. Persistent and restored branches have identical prefixes. A random field can miss the evidence on the same schedule and continue paying longer.

[Results](return.json) in the first 32 restored episodes are 9.18% frozen, 83.39% random, 95.71% targeted and 100% checking every affected episode. Targeted minus random is 12.32 points with a paired 95% interval of 11.02–13.63 from 5,000 resamples of streams. Targeted retires all 710 established corrections and scores 95.36% there. It drops none in the persistent condition. Full-stream targeted accuracy after including the initial fault and detection delay is 80.18%, with 0.109 tests per episode. The persistent control gets no accuracy benefit from continued checks.

## 6. Learning to check a plausible number

[Training examples](sparse-train.npz) contain the four counts, one randomly sampled display label and its trusted comparison for each of 65,536 histories of 16 episodes. Half use one-way substitution for the entire history, half are healthy. RNG 4921. Shared features are the proposed symbol's count and sorted other counts, centred at 24 and scaled by 6. Two SiLU layers of widths 32 and 16 predict a disagreement logit by binary cross entropy. Adam at 0.003, 1,200 updates of 256, seeds 1–5. The network has no fault type or direction input. Label symmetry is built in. This is transfer across renamed instances of the same failure.

[Test histories](sparse.npz) use RNG 4922, 4,096 per held-out direction a to a+1 modulo four. Each has a paired healthy uniform run and a healthy run where the wiring is chosen to reproduce the faulty display exactly. The final action replaces at most one field. The 0.10 threshold prices a disagreement. It need not maximize the chance of recovering the entire table. [All five results](sparse.json) and sparse-1.pt through sparse-5.pt are included.

| Faulty histories | Buy | Disagreement found | Exact | Net |
|---|---:|---:|---:|---:|
| Stop | 0% | 0% | 44.76% | .448 |
| Random field when the model buys | 88.01% | 11.54% | 50.78% | .420 |
| Most common available label when the model buys | 88.01% | 26.70% | 61.00% | .522 |
| Learned | 88.01% | 26.70% | 61.00% | .522 |
| Always check the most common available label | 100% | 28.49% | 62.24% | .522 |
| Shuffle earlier 15 episodes across histories | 73.24% | 7.51% | 49.40% | .421 |

The gain over random on the same purchases ranges from 10.05 to 10.41 points across five initializations on shared histories. The simple frequency comparison matches the learned choice. Across all six fields the mean predicted error rate is 11.19% against 12.50% actual on faulty histories and 1.31% against zero on healthy uniform histories. Mean Brier score on the equal mixture is 0.04588. Healthy uniform checks occur in 9.31% of histories. The healthy matched worlds receive exactly the same scores and purchases as their faulty counterparts, wasting 88.01 checks per 100 histories. In Figure 19 the first correcting example for seed 1 is history index 3. The second field shows 2. It should be 1 in the faulty world and 2 in its healthy counterpart.

## 7. Model width and the value of additional evidence

See page 39 and [the plan](../../ACTIVE_RECHECK_PLAN.md). Reproduce the new scores without retraining using the first command. The second command retrains all 30 models and overwrites the scale results using sparse-train.npz and sparse.npz. We used PyTorch 2.6.0+cu124 on an RTX 3050 Laptop GPU. Small numerical differences are possible across devices.

```sh
python -m scripts.check_recheck_scale
python -m scripts.recheck_scale
python -m unittest tests.test_recheck_scale
```

[Configuration](scale-config.json) · [Per-field predictions](scale-scores.npz) · [Per-run and paired results](scale.json). The archive stores predictions rather than additional weight files. Rows in each score array are the 16,384 faulty histories in sparse.npz followed by the paired healthy uniform histories. Each column corresponds to one final field. The timing and price rules are unchanged. All runs used the same features and sparse comparisons. Within each seed the same 1,200 minibatches were generated after consuming the original small model initialization. This matches data and updates. It does not equalize computation or tune the optimizer separately for each width.

| Hidden widths | Adam rate | Exact on faulty | Forced check | Checks on faulty | Checks on healthy | Mixed Brier |
|---|---:|---:|---:|---:|---:|---:|
| 32, 16 | .003 | 61.00% | 62.24% | 88.01% | 9.31% | .04588 |
| 256, 128 | .003 | 61.02% | 62.24% | 88.25% | 9.06% | .04589 |
| 1024, 512 | .003 | 61.13% | 62.24% | 88.99% | 10.35% | .04600 |
| 32, 16 | .0003 | 60.51% | 62.24% | 84.06% | 20.82% | .04761 |
| 256, 128 | .0003 | 60.99% | 62.24% | 87.75% | 9.71% | .04594 |
| 1024, 512 | .0003 | 61.02% | 62.24% | 88.24% | 9.50% | .04589 |

At .003, largest minus smallest exact recovery averaged +0.135 percentage points. The individual seed differences ranged from −0.250 to +0.513 points. At .0003 the mean difference was +0.513 points. Paired 95% percentile intervals over histories are [+0.092, +0.183] and [+0.367, +0.662] points respectively. The 5,000 draws resample paired histories after averaging over the five trained seeds. These intervals condition on those seeds and do not estimate variation across new training runs. Purchasing changed with width and step size. This does not establish equivalence for other architectures, training budgets, raw images or memory tasks.

A stronger agent told which label is substituted can do no better on average than 64.339% with one direct check. Out of each eight equally likely label and coin combinations, three display the excess label. Two of those are genuine. If m of the six fields show that label, after k reliable direct checks the maximum probability of recovering the whole table is (2/3) raised to max(m−k, 0). Each field is independent, and m follows a binomial with six trials and probability 3/8. The scorer checks the formula against all 262,144 elementary outcomes. The upper bound is an expectation under this population and does not cover more powerful compound tests.

## Limits

The histories reuse synthetic templates. The trusted device never fails, populations are designed, costs are chosen and success requires an exact small table. The learned policies do not recover a general sensor model from pixels alone. The sequential detector, swap logic and retirement rule are designed. Checks after restoration stop permanently on confirmation. A subsequent relapse, an unreliable reference and delayed or costly access remain open.
