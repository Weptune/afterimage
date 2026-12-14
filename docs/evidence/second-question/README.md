# Afterimage | Asking a second question

Development results, 14 December 2026. Starting revision 036cd1f on codex/memory-action. Predictions and follow-ups in docs/SECOND_QUESTION_PLAN.md (8010335, 40d18f2, 297342f, da16c52). Keep all reserved ranges sealed.

## The finding

The existing rounded inspection model retained which bays were opposite. It discarded enough physical information that a decoder allowed to inspect its entire rounded matrix and the requested bay could answer only 26.7–33.3% of source questions, even if fitted on the exact same questions. The unrounded state admitted a perfect in-sample lookup, which establishes neither robust decoding nor generalization.

All 24 permutations were compared on their support of four simultaneous photographs across all 24 incoming boards and all eight wheel orientations. There are six groups of four equally useful moves. One additional observed source at bay 1 on the identity board per symbol uniquely selects a move within its group. The mechanism requires the correct learned group, the known task symmetry and six extra physical labels. For the negative control, every supplied label was shifted by one slot modulo four. Even this wrong calibration leaves the original camera task optimal.

## Claim index

- physical.json stores every seed by sequence length, literal decoding and best lookup counts, anchor labels and the calibrated and intentionally incorrect moves. Two distinct exchanges give 24 starts × 30 ordered exchange pairs × four destinations = 2,880. Literal rounded scores 384–768, best possible rounded 768–960, best full-state lookup 2,880, calibrated 2,880. Counting correct rows of the stored board is different from predicting the cable event label.
- calibration_replay.json scores the original heads at price 0.10 with three sets of operators on all 5,760 symbolic matched pairs. The original and both calibrated variants achieve 0.90. Source models and tensors are in docs/evidence/memory-action/active.
- visual/results.json records supervised baseline and constant-route control, nominal and ±3 degrees. The parser fits all 120 nominal route templates, six exchanges, 12 ordered offers and four faults across five wall palettes. No new board templates are claimed in the nominal condition. Sensor timing, event syntax, reference crops and a fixed sign matcher from the second fold-0 visual model are supplied. The supervised parser seed is shared across all five planner seeds.
- visual/alignment.json includes the nominal route reader trained by direct propagation through a frozen outcome network. Seeds 1, 2, 5 solved 720/720 complete pairs. Seeds 3, 4 solved zero. It also contains the offer-only registration study. A fixed active renderer issue formerly ignored layout.yaw. The nominal camera is unchanged.
- visual/mixture.json records the follow-up version. It fits probabilities over all 24 candidate boards using the jammed identity and both photographic outcomes in training. It chooses one board before acting. The image is selected by its simulated route, but the route is never an output target. The frozen planner was trained on exact route tokens. Exchange, offer and fault recognition use auxiliary labels. All five runs solved 720/720 complete pairs at yaw zero. The nominal hard code used 4–10 different boards and recovered 117–349 of 1,440 actual initial boards. Even unrestricted lookup from the chosen board recovered only 265–630, while every opposite pairing was correct. See paper/figures/board_collision.json for the example.
- visual/mixed.json uses fresh layouts at active/dev offset 14000. Twelve signed rotations (magnitudes 0.75, 1.25, 2.25, 2.75, 3.75, 5.5 degrees) assigned without replacement across 720 pairs with 60 at each angle. Visual registration tests all integer translations up to six columns. The agent uses image residuals before querying. The known angle is used only by the renderer and reporting. Mean complete pairs across five seeds were 69.8, 564.4, 644.4 of 720 for raw, single and multi, respectively. No new training. The result is limited to a static camera offset and a narrow simulator.
- visual/wheel.json and ten compressed arrays cross each pair with all eight hidden wheels, holding the chosen camera fixed. Each row contains the history index, wheel, action, cart destination, success and informative-camera flag. The nominal result was perfect. Four-event mixed-angle success was 25,744/28,800, or 89.4% over repeated conditions. visual/cart_replay.json records executing seed 1's original purchases and sending the cart through the simulator. The mixed replay produced 1,346 successful single repairs and 651 pairs with both repairs correct. Of those, 641 pairs also used both informative cameras. These metrics have different requirements.
- Each mode, seed and camera condition retains a gzip CSV with cases, action, individual readings and scores. Contexts, layouts and seeds are reused across conditions. Treat comparisons as paired. A pair is complete only when both purchases are informative and both carts correct. Net is success minus 0.10 for a purchase, including mistakes.

## Reproduction from repository root

Use the compatible CPU Python environment (here Python 3.10, PyTorch 2.6 CPU, NumPy and Matplotlib). The first command needs only NumPy and the standard library. It checks hashes, paired IDs, action, repair and reward columns across all 125 prediction files and the all-wheel results. It recomputes physical accuracy from the existing archived movement matrices. It does not train. The second command tests the simulator and new model interface. See docs/evidence/memory-action/README.md for previous tests.

    python -m scripts.check_second_question
    python -m unittest tests.test_second_question
    python paper/make_second_question.py
    tectonic paper/main.tex

The new visual and routing weights are in this folder or the preceding memory-action folder. The following commands regenerate the camera caches and refit the readers. Use a fresh checkout since these replace result files. Use stream 3 of active/train. Nominal and ±3 degree frames share development layouts 130010000–130010719. The additional single-angle views use offset 12000. The final mixed test uses offset 14000. Neither these nor the original test identities are an approved final test.

    python -m scripts.second_question
    python -m scripts.visual_worlds
    python -c "from scripts.visual_worlds import make; make(1.5,12000); make(-4.25,12000)"
    python -m scripts.visual_inspection
    python -m scripts.route_outcomes
    python -m scripts.register_inspection
    python -m scripts.board_mixture
    python -m scripts.alignment_test
    python -m scripts.replay_visual
    python -m scripts.wheel_check
    python -m scripts.check_second_question

A separate reproduction of the seed-one cart and all-wheel checks only needs the nominal and mixed caches. Regenerate with the following command and then run the two checks above.

    python -c "from scripts.visual_worlds import make; make(0); make('mixed',14000)"
