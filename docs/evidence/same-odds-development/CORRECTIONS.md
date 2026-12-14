# Corrections to the same-odds development record (14 December 2026)

An independent audit of commits `9ef0a73`, `a24bef4` and `da325ec` raised eight issues. Each was checked here against the code, the checkpoints and the archived rows. The README and `PREDICTIONS.md` keep their original text, with pointers to this file where a statement was wrong. Commands and outputs are under `docs/evidence/same-odds-development/audit/`.

## 1. What each model was trained to predict

Every checkpoint below was opened and its output heads listed (`audit/target_matrix.json`). "Label" means a training target; nothing in this table is an input at inference. All models receive only RGB frames, actions and the sensor flag as inputs.

| Run (seeds) | Training targets | Batch, updates | Data |
|---|---|---|---|
| latch classifier "label + lamp + fault" (1729, 1730, 1731) | safe bay, lamp, fault side | 4 × 3,000 | world-model training stream |
| + recorder and left colour (1729, 1730, 1731) | safe bay, lamp, fault side, recorder colour, current left colour | 4 × 3,000 | same |
| + recorder only (1729) | safe bay, lamp, fault side, recorder colour | 4 × 3,000 | same |
| + left colour only (1729) | safe bay, lamp, fault side, current left colour | 4 × 3,000 | same |
| no fault head + recorder (1729) | safe bay, lamp, recorder colour | 4 × 3,000 | same |
| no fault head + both colours (1729) | safe bay, lamp, recorder colour, current left colour | 4 × 3,000 | same |
| + frame recall (1729) | safe bay, lamp, fault side, own earlier frames (24 × 32) | 4 × 3,000 | same |
| curricula: full, staged, mixed, easy_compare, with or without comparisons (1729) | safe bay only | 8 × 6,000 (easy_compare 3,000) | rendered on the fly, one layout per update |
| carousel "labels only" (1729; matched and fixed identities) | repair bay, jammed identity | 16 × 4,000 / 6,000 | rendered on the fly |
| carousel + components (1729; matched and fixed identities) | repair bay, jammed identity, order, flash bay, photo bay, photographed door | 16 × 4,000 / 6,000 | same |

Corrections to earlier wording:

- The latch classifiers called "label only" or "label + lamp + fault" in places were never decision-only. They always had lamp and fault heads.
- The three-seed jump from 50% to 100% added **both** colour heads. Each single-colour ablation is one seed.
- Removing the fault head still left the lamp head.
- Only the curriculum runs were trained on the decision label alone, and they used a different batch size, budget and data construction. So there is no matched decision-only comparison yet for the 3-seed latch result.
- The carousel "labels only" models had two decision-level targets, repair bay and jammed identity.

## 2. The latch decision audit: both doors were imagined intact

In `latch_decision_audit.csv` every float margin, left and right, is negative on all 768 episodes: left −8.64 to −5.09, right −7.66 to −2.71. Under the scorer's sign convention (positive means the prediction looks jammed), the model imagines **both** doors opening. It prefers left because the left image is closer to an intact door. The earlier sentence "the model's own predictions say left opens, right is blocked" is wrong.

The "mirrored" and "swapped" variants transform the predictions and the references together, or undo a sign change, so they are consistency checks on the scorer, not tests of a mirrored world. A real reflection test, with mirrored inputs and mirrored actions fed to the model, has not been run yet.

## 3. Probe replication: larger differences than reported

Comparing all 70 numeric values of `independent_probe.json` with the original: 53 are identical and 17 differ. The largest absolute difference is 4.6 points: a training accuracy of the aligned decision MLP, 63.3 vs 67.9. The largest test difference is 2.2 points, the aligned test score 64.5 vs 66.7. The README's "eight near-chance values differ in the third decimal" was wrong.

Platform: x86_64 CPU, Python 3.13.18, torch 2.6.0+cpu, numpy 2.5.3. The original platform is the owner's Windows machine. The component readouts and the hand rule, the values the conclusions rest on, are identical.

## 4. The review's random network was not the one I tested

`independent_probe.py` sets torch seed 1729 and then builds two models, the trained one first. Its random comparator is the **second** construction. My reconciliation built the first construction and labelled it "review's random network (seed 1729)". The weight hashes differ (first `0863e07d60890a53`, second `9034806e228c9790`).

Rerun with the correct construction (`scripts/latch_random_reconcile.py`, `audit/random_reconcile_v2.json`; the random weights are saved beside it):

| Network (state hash) | Fault, ridge | Fault, MLP | Recorder, ridge | Recorder, MLP | Left colour, ridge | Left colour, MLP |
|---|---:|---:|---:|---:|---:|---:|
| review's random, second construction (`9034806e`) | 90.6 | 73.4 | 90.9 | 63.3 | 89.3 | 86.6 |
| seed 1729, first construction (`0863e07d`; previously mislabelled) | 100.0 | 100.0 | 97.4 | 81.2 | 96.0 | 89.7 |
| random 0 (`c89f96dd`) | 95.8 | 69.8 | 60.9 | 36.7 | 73.0 | 51.3 |
| random 1 (`cf8ced5a`) | 79.7 | 56.2 | 78.6 | 51.0 | 51.7 | 41.1 |
| random 2 (`178993de`) | 95.8 | 72.9 | 85.2 | 55.2 | 75.8 | 65.1 |
| trained (`f7251a3e`) | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 93.8 |

The second construction reproduces the review's figures (fault 90.6%, recorder 90.9% by ridge). The conclusion is unchanged, and the evidence is now firmer. Random encoders expose much of each fact to a linear probe, by an amount that depends on the initialization. A ridge probe recovers more than the MLP recipe, and training makes all three facts fully available.

## 5. The broad "sham" interventions were not shams

In `scripts/latch_interventions.py`, the sham donor is another layout. At the `span_l0` and `final_l0` levels it replaces every state from the fault onward, or the decision state itself, with that layout's states. Those states carry the other layout's sign and recorder colours, so the edit changes the evidence the decision depends on. The 12–30% flips are therefore expected and say nothing about off-distribution sensitivity. At the evidence positions alone (`stored_l0`), the sham flips 0%.

The flip percentages at the stored levels must not be read as shares of where information is stored. The README's "fault sits mostly in later states for seed 1729 (70 vs 30)" overstates what was measured. Matched shams (same layout, same answer, different content), identity patches and norm-matched controls are still to do.

## 6. The learned carousel "opposite-order pairs" were not matched

`scripts/carousel_supervised.py` drew a separate final arrangement for every case. Replaying its generator over the 24 development layouts gives 432 decisive "pairs":
- only 93 share the final arrangement;
- 339 do not;
- in 140 the correct repair bay is the same for both members.

The historical "288/432 both right" counted jammed identities on that loose pairing, so it does not show that two matched repair actions were right. The symbolic reference and its pixel audit always used correct pairs.

All learned and reference scoring now uses `afterimage/carousel_pairs.py`. Its opposite pairs share the layout, timing, starting anchor, flash bay, photograph and final arrangement, so only the carousel-view frames differ (pixel-audited). Historical checkpoints rescored on these pairs (`audit/matched_historical/`, scored from rows by `scripts/carousel_score.py`):

| Checkpoint | Decisive pairs, both repairs right | Seen pairs (legacy split) | Held-out episodes (legacy split) | Easy cases | Answer kept under a nuisance change |
|---|---:|---:|---:|---:|---:|
| fixed identities + components | 288/432 | 288/288 | 0/144 | 432/432 | 432/432 |
| fixed identities, decision targets only | 0/432 | 0/288 | 52/144 | 136/432 | 432/432 |
| per-layout identities + components | 0/432 | 0/288 | 50/144 | 149/432 | 425/432 |
| per-layout identities, decision targets only | 0/432 | 0/288 | 52/144 | 136/432 | 432/432 |

The legacy holdout removes single (order, flash, photo bay) triples, so every opposite pair has at most one held-out member. This is why the pair endpoint can only be read on the seen pairs for these checkpoints.

Of the 144 held-out errors of the fixed-identity component model, recovered from its original rows, 121 are the opposite-order answer and 23 are the photographed door. The earlier figure of 41 + 7 covered only 48 of the 144.

## 7. Seed allocation would have collided

The curriculum used layout seed `7,000,000 + 100,000 × (seed − 1729) + step`. Seed 1730 would have trained on the latch development layouts, seed 1731 on the tuning layouts, and seed 1738 on the reserved range. Only seed 1729 was run, and its layouts (7,000,001–7,006,000) stayed in the training range. The carousel stream for seed 1729 used 7,400,016–7,496,015, inside its training range. Any other seed or a longer budget would have collided.

`afterimage/splits.py` now separates data streams from model seeds, confines each namespace and refuses reserved ranges (`tests/test_splits.py`). New experiments use only new ranges (carousel 20M–30.2M, latch 40M–50.2M).

## 8. What the prediction timestamps can and cannot show

The run-start times in `PREDICTIONS.md` come from log-file creation times. They show when runs started, not when the prediction text was written. That text was written in the same session before each launch, but this cannot be independently verified. From now on, predictions are committed to git before launch, and each run manifest records that commit.

## 9. Interpretation

The leap-complexity results describe learning on independent Boolean or Gaussian inputs. The latch inputs are RGB sequences in which:
- the two door colours are drawn without replacement;
- the safe bay combines a binary fault side with a three-valued colour equality;
- the curricula deliberately skew which factors vary.

The counting rule is a source of predictions, not an established mechanism. It missed both mixed-curriculum outcomes. Conditional target probabilities for the actual factor distribution are derived in `audit/conditional_structure.md`.

## 10. Image and video re-encoding in transfer

The PNG and MP4 files committed to the owner's machine differ byte-wise from the ones generated in the cloud workspace. The file transfer re-encodes them. The PNG pixels and the decoded MP4 frames were checked and are identical.

## 11. The "colour" component labels were dominant-channel labels

In both `scripts/latch_supervised.py` and the new curriculum heads, the recorder-colour and current-left-colour targets are the **dominant RGB channel** of the door's paint (red, green or blue). The two doors of a layout always have different dominant channels. A model supervised this way can decide "same or different" by comparing two 3-way channel predictions; it never has to match glyphs or exact colours.

So the 50% → 100% result shows that supervising channel identity makes the label learnable. It does not show identity matching. This is the same channel feature that the unsupervised mixed-curriculum models used for blue alone (see `docs/evidence/recolor-development/`).
