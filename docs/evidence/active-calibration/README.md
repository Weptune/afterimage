# Which wiring checks are worth running?

Development evidence for Section 13 of [Afterimage](../../../paper/main.pdf). The prediction record is [ACTIVE_CALIBRATION_PLAN.md](../../ACTIVE_CALIBRATION_PLAN.md). The first search was specified at bde027e. The visual test was added at 024ed6f after the schedule search. Later readers were specified at bf114db and eaa94f1 after inspecting earlier development failures.

## Task and scope

The five frozen inspection planners each learned six rounded operators. For every operator we recover the four permutations that give the same wheel observations on all 24 input boards. All five planners imply exactly the same groups. We take their Cartesian product once. The resulting 4,096 tables are hypothetical physical systems compatible with the same inspection law. Only one is the original simulator, row 1728 (zero based). The buttons are opaque, the group of each button is known and the mapping is stable. The actual swap semantics would trivialize identification if supplied.

Each independent test resets the route to the identity, runs buttons i then j, and observes the source at bay 1 before the hidden wheel moves. A fresh physical display blanks the other fields. Changing the command changes which fact the agent observes. No observation of a single isolated command is allowed. The planning algorithm is designed, the visual readers are supervised, and the pretrained repair heads are unchanged.

## Exact design and checks

- [family.npz](family.npz) holds all tables and all 30 possible outcomes. [design.json](design.json) records command indices, simulator answers, random-set counts, distance histogram, legal follow-ups and aggregate outcomes. Array indices are zero based. Figure 16 uses one-based numbering.
- For each candidate six-set the fast scorer counts rows agreeing with row zero. In binary slot labels each of the four possible operators differs from the first by an XOR translation. The response differences are linear over the twelve bits that index a table. The scorer verifies each single-bit change on every table before using this shortcut. Thus each nonempty response class has the same size. Exactly 135,488/593,775 sets separate all tables. Guessing a table within an ambiguous class is a different metric.
- To tolerate one lie, any two answer strings must differ in at least three places. Each button must occur at least three times since two tables may differ on that button alone. A length-nine search therefore need only consider schedules with three appearances per button. The first nested solution here used the 250th candidate. The independent checker directly tests all 36 two-column deletions, all seven single-column deletions from the seven-reading prefix and uniqueness at six.
- The first six reported values pick a unique candidate. XOR its answers from the transcript. The remaining nonzero seventh value has three possibilities. We enumerate all follow-ups that can guarantee a finish in at most two more tests, independently for each alarm. The same eighth test isolates three of seven candidates for each alarm, the most possible with four answers. Changing the next question after the alarm yielded no further saving for this prefix. Only the stopping time adapts. A control that reads all six queries twice then repeats a disagreement takes 12 or 13 readings.
- [stress.json](stress.json) stores results for every mask of up to two XOR substitutions on the scheduled nine answers. Each mask covers every table. The stopping rule is evaluated on prefixes only. All 110,592 scheduled one-error cases succeed, with 8.22 queries on average (8.57 conditional on corruption of the first seven). With two scheduled errors, early stopping accepts a wrong table in 1,179,648 of 1,327,104 cases, while always reading nine rejects 700,416 and misidentifies 626,688. Unread errors count as scheduled. A correct early answer can simply avoid an error. No claim of robustness to arbitrary camera miscalibration follows.

## Sensor evidence

The 64 by 48 route renderer displays the first source with one to four ticks, leaving all other fields blank. All readers use the same 220 labelled training images from active/train stream 4. The original, sweep and fresh layouts use active/dev offsets 20000–20012, 21000–21099 and 22000–22127. The layout IDs are separate. The four tick templates recur, as do wall palettes. These repeated measurements are neither independent maps nor tests of new glyphs.

| Files | Contents |
| --- | --- |
| frames.npz, sensor.json, reader-1.pt through reader-5.pt | Training images, first 13 angles, labels, predictions, positional reader weights. Nominal evaluation repeats four training images. |
| visual.json, visual_rows.npz | Six readers including nearest template. Each angle and one varying-angle control. Raw scheduled reports and decoded table plus cost per method and row. |
| new_frames.npz, counting.json, local-1.pt through local-5.pt | 96 fractional angles and four clipping tests. Per-angle results and learned adjacent-contrast readers. |
| fresh.npz, patches.json | 128 new angles, supervised three-column weights, source predictions for all readers across blocks and recovery summaries. Four labels per angle suffice to reconstruct all 4,096 rows. |

The initial positional network uses four horizontal bands, a 96-unit hidden layer, cross entropy and Adam at 0.004. The adjacent model sums a shared 16-unit network on RGB differences in the centre row, with squared count error and Adam at 0.004. The final model thresholds all three channels above 220, pads the row with two dark pixels at each end, and counts the seven nonempty binary triplets. It fits seven coefficients without intercept by squared error and Adam at 0.01. All use 400 full-batch updates and five seeds. The hand rule counts a contiguous bright run of length at least three twice. Both final readers achieve 512/512 on the fresh images and 524,288/524,288 full tables per reader. They also succeed with six clean readings, so error correction is not responsible for this result. At +10 degrees two inputs are identical. The camera cannot identify all four sources there from a single reading.

## Reproduce from the repository root

The first command checks the archived experiments using NumPy without training. The next four rebuild the evidence and overwrite the corresponding local result files. Run those in a separate checkout to preserve the tracked versions.

```sh
python -m scripts.check_calibration
python -m scripts.wiring_sensor
python -m scripts.active_calibration
python -m scripts.wiring_count
python -m scripts.wiring_patches
python -m unittest tests.test_active_calibration
python paper/make_calibration.py
python paper/build.py
```

The checker uses direct permutation composition, tuple-based Hamming neighbourhoods and an independent bit-pattern calculation. The tests verify saved networks against the fresh RGB arrays. No historical locked data or reserved test layouts are needed.
